"""Files whose matrices are floating point numbers of 16 bits. A CPU has no product with such a matrix, so a DEQUANTIZE stands in front of each. The
tool reads the matrix behind it, joins what it joins elsewhere too, and puts a DEQUANTIZE in front of every matrix of the new graph.
Small random files, and the released runtime. No download; about a minute.

    python -m unittest tests.test_half_matrices        or        python tests/test_half_matrices.py"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import check_file, old_graph, pack, rewrite  # noqa: E402

PLAIN = tiny_file._Graph.matrix


def matrix(graph, name):
    """The tiny decoder's matrix as it would be in 16 bits, and the DEQUANTIZE behind it."""
    codes, scales = graph.model.weights[name]
    numbers = (codes * scales).astype("<f2")
    return graph.add(OP.DEQUANTIZE, [graph.tensor(numbers.shape, TYPE.FLOAT16, name, numbers.tobytes())], numbers.shape)


def stored(path):
    """{type: number of matrices that a DEQUANTIZE of `decode` reads}, straight from the file."""
    model = rewrite.read(path).model
    with mock.patch.object(old_graph, "read_directly", lambda operators: operators):
        graph = old_graph.Model(model.source, model.base, model.sections).signature("decode").graph
    return rewrite.Counter(o.inputs[0].type for o in graph.operators if o.kind == "DEQUANTIZE"), sum(o.kind == "FULLY_CONNECTED" for o in graph.operators)


class HalfMatrices(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))
        with mock.patch.object(tiny_file._Graph, "matrix", matrix):
            tiny_file.write_tiny_file(self.old, vectors=True)

    def fast(self, *arguments):
        if arguments[0] in ("file", "test"):
            arguments = (*arguments, "--no-gpu")
        done = subprocess.run([sys.executable, "-B", HERE.parent / "fast.py", *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return done.returncode, done.stdout

    def test_taken(self):
        plan = rewrite.Rewrite(self.old)
        self.assertEqual({m.bits for name, m in plan.old.matrices.items() if m.shape[0] > 1}, {16})
        self.assertEqual((plan.before["FULLY_CONNECTED"], plan.after["FULLY_CONNECTED"]), (15, 9))
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        self.assertEqual((stored(self.old), stored(self.new)), (({"FLOAT16": 15}, 15), ({"FLOAT16": 9}, 9)))
        again = rewrite.Rewrite(self.new)
        self.assertEqual((again.old.config, again.before), (plan.old.config, again.after))

    def test_engine(self):
        """The whole command: its test compares the 15 matrices one by one, and the scores that the released runtime gives with both files."""
        code, text = self.fast("file", self.old, self.new, "--threads", "2")
        self.assertEqual(code, 0, text)
        self.assertIn("all 16 matrices of the old file are in the new one", text)  # with the table of the tokens

    def test_another_number(self):
        plan = rewrite.Rewrite(self.old)
        plan.write(self.new)
        written, matrix = bytearray(self.new.read_bytes()), bytes(plan.old.matrices["1.o"].codes(0, 48))
        self.assertEqual(written.count(matrix), 1)
        written[written.find(matrix) + 7] ^= 1  # the upper half of the fourth number
        self.new.write_bytes(written)
        code, text = self.fast("test", self.old, self.new)
        self.assertEqual(code, 1, text)
        self.assertIn("layer 1, the matrix behind the attention: 1 of 48 rows have other numbers", text)

    def test_place(self):
        """A GPU does not find the numbers of another section behind a DEQUANTIZE, so they lie in the section of the graph: behind it, because there is no
        room for a large model inside. No section of weights is left, and nothing speaks of one."""
        plan = rewrite.Rewrite(self.old)
        plan.write(self.new)
        file = check_file.File(self.new)
        decoder = file.decoder
        self.assertEqual((decoder.model.externalBuffers or [], decoder.model.externalBufferGroups or []), ([], []))
        self.assertNotIn(check_file.KIND.TFLiteWeights, [kind for kind, name, *_ in file.sections if name == decoder.model_type])
        halves = {t.buffer for g in decoder.model.subgraphs for t in g.tensors if t.type == TYPE.FLOAT16}
        places = sorted((b.offset, b.size) for b in (decoder.model.buffers[i] for i in halves))
        self.assertEqual(len(places), 9)
        self.assertTrue(all(offset % pack.ALIGN == 0 for offset, _ in places))
        self.assertTrue(all(a + size <= b for (a, size), (b, _) in zip(places, places[1:])))

    def test_among_others(self):
        """The matrix that gives the scores has 8 bits, all others 16: each kind lies where it has to."""
        with mock.patch.object(tiny_file._Graph, "matrix", lambda graph, name: PLAIN(graph, name) if name == "head" else matrix(graph, name)):
            self.old.unlink()
            tiny_file.write_tiny_file(self.old, vectors=True)
        code, text = self.fast("file", self.old, self.new, "--threads", "2")
        self.assertEqual(code, 0, text)
        self.assertIn("all 16 matrices of the old file are in the new one", text)
        self.assertEqual(stored(self.new), ({"FLOAT16": 8}, 9))
        self.assertEqual(len(check_file.File(self.new).decoder.model.externalBuffers), 1)

    def test_table_in_the_graph(self):
        """A GPU cannot look tokens up in a table of 16-bit floats."""
        code, text = self.fast("file", self.old, self.new, "--form", "input.tokens", "--threads", "2")
        self.assertEqual(code, 3, text)
        self.assertIn("The token table has 16-bit numbers, and a GPU does not look tokens up in such a table. "
                      "Omit --form input.tokens to keep the separate token lookup.", text)
        self.assertEqual(list(self.new.parent.iterdir()), [self.old])

    def test_float_table_stays_in_the_graph_section(self):
        """A GPU needs the 32-bit table in the decoder's graph section."""
        def float_table(graph, name):
            if name != "embed":
                return PLAIN(graph, name)
            codes, scales = graph.model.weights[name]
            return graph.tensor(codes.shape, TYPE.FLOAT32, name, (codes * scales).astype("<f4").tobytes())

        with mock.patch.object(tiny_file._Graph, "matrix", float_table):
            tiny_file.write_tiny_file(self.old)
        old = check_file.File(self.old).decoder
        expected = old.stored(next(t for t in old.subgraph("decode").tensors if t.name == b"embed")).tobytes()

        code, text = self.fast("file", self.old, self.new, "--threads", "2")
        self.assertEqual(code, 0, text)
        file = check_file.File(self.new)
        decoder = file.decoder
        end = next(end for _, _, begin, end in file.sections if begin == decoder.begin)
        self.assertIn("tokens", decoder.ports("decode")[0])
        for signature in decoder.signatures:
            with self.subTest(signature=signature):
                graph = decoder.subgraph(signature)
                lookup = next(o for o in graph.operators if decoder.name(o) == "EMBEDDING_LOOKUP")
                table = graph.tensors[lookup.inputs[1]]
                self.assertEqual((table.type, table.externalBuffer), (TYPE.FLOAT32, 0))
                self.assertGreater(table.buffer, 0)
                buffer = decoder.model.buffers[table.buffer]
                self.assertLessEqual(decoder.begin + buffer.offset + buffer.size, end)
                self.assertEqual(decoder.stored(table).tobytes(), expected)

        plain = pack.Binder.bind

        def outside_table(binder, graph, tensor, name):
            if name != "embed":
                return plain(binder, graph, tensor, name)
            tensor.name, tensor.externalBuffer = name, binder.place(binder.weight(name))

        outside = self.new.with_name("outside.litertlm")
        with mock.patch.object(pack.Binder, "bind", outside_table):
            rewrite.Rewrite(self.old).write(outside)
        code, text = self.fast("test", self.old, outside, "--threads", "2")
        self.assertEqual(code, 1, text)
        self.assertIn("the table embed of 32-bit floats lies outside of the section of the graph", text)

    def test_no_dequantize(self):
        """Without it no CPU opens the file."""
        plan = rewrite.Rewrite(self.old)
        with mock.patch.object(pack.Binder, "widened", lambda binder, graph, tensor, name: tensor):
            plan.write(self.new)
        code, text = self.fast("test", self.old, self.new)
        self.assertNotEqual(code, 0, text)


if __name__ == "__main__":
    unittest.main()

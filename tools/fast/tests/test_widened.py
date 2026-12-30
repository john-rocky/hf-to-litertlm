"""The test of two files where a DEQUANTIZE stands between a product, or the table of the tokens, and its stored numbers of 16 bits. The runtime has no
product with 16 bits (tflite/kernels/fully_connected.cc), so files hold such matrices in this way. The test has to find the stored numbers behind it, and
it may not pass over a matrix that it can not find. Small random files, and the released runtime. No download; about a minute.

    python -m unittest tests.test_widened        or        python tests/test_widened.py"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

PLAIN = tiny_file._Graph.matrix


def halves(graph, name):
    """The tiny decoder's matrix in 16 bits."""
    codes, scales = graph.model.weights[name]
    return (codes * scales).astype("<f2")


def widened(graph, name):
    x = halves(graph, name)
    return graph.add(OP.DEQUANTIZE, [graph.tensor(x.shape, TYPE.FLOAT16, name, x.tobytes())], x.shape)


def computed(graph, name):
    """The sum of two stored halves of the matrix."""
    x = halves(graph, name).astype("<f4") / 2
    return graph.plus(graph.floats(x, x.shape), graph.floats(x, x.shape))


class Widened(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))

    def write(self, name, way):
        """The old file: its matrix `name` is stored in this way, all others have 8 bits as usual. The new one is a copy of it."""
        matrix = lambda graph, other: way(graph, other) if other == name else PLAIN(graph, other)
        kept = {}
        with mock.patch.object(tiny_file._Graph, "matrix", lambda graph, other: kept.setdefault(other, halves(graph, other).tobytes()) and matrix(graph, other)):
            tiny_file.write_tiny_file(self.old, vectors=True)
        self.new.write_bytes(self.old.read_bytes())
        return kept[name]

    def change(self, before, after):
        data = self.old.read_bytes()
        self.assertEqual(data.count(before), 1)
        self.new.write_bytes(data.replace(before, after))

    def lines(self, code):
        """{name of a line of the test: what it says}"""
        done = subprocess.run([sys.executable, "-B", HERE.parent / "fast.py", "test", self.old, self.new, "--threads", "2", "--no-gpu"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(done.returncode, code, done.stdout)
        return {line.split()[0]: line for line in done.stdout.splitlines() if line.strip()}

    def test_one_matrix(self):
        numbers = self.write("1.q", widened)
        said = self.lines(0)
        self.assertIn("all 16 matrices of the old file are in the new one", said["weights"])  # 15 of the decoder, and the table of the tokens
        self.assertIn(" ok ", said["logits"])
        self.change(numbers, (np.frombuffer(numbers, "<f2") * 2).tobytes())
        self.assertIn("FAILED  layer 1, q, k and v: 64 of 64 rows have other numbers", self.lines(1)["weights"])
        one = np.frombuffer(numbers, "<u2").copy()
        one[3] ^= 1  # the lowest bit of one number
        self.change(numbers, one.tobytes())
        self.assertIn("FAILED  layer 1, q, k and v: 1 of 64 rows have other numbers", self.lines(1)["weights"])

    def test_table_of_the_tokens(self):
        """It lies in the graph that turns tokens into vectors."""
        self.write("embed", widened)
        said = self.lines(0)
        self.assertIn("all 16 matrices of the old file are in the new one", said["weights"])
        for line in ("kernels", "logits", "control"):
            self.assertIn(" ok ", said[line])

    def test_unnamed_computed_product(self):
        from fast.check_file import File
        from fast.check_weights import compare_weights
        from fast.errors import Refused

        self.write("1.q", computed)
        old = File(self.old)
        graph = old.decoder
        sub = graph.subgraph(next(iter(graph.signatures)))
        product = next(op for op in sub.operators if graph.name(op) == "FULLY_CONNECTED" and graph.stored(graph.source(sub, op.inputs[1])) is None)
        index = product.outputs[0]
        sub.tensors[index].name = None
        with self.assertRaisesRegex(Refused, rf"first gives tensor {index}\)"):
            compare_weights(old, File(self.new), 1)

    def test_computed(self):
        """A matrix that is not stored as such is no reason to say nothing of it."""
        self.write("1.q", computed)
        self.assertIn("3 products multiply with a matrix that is not stored as it is", self.lines(3)["Not"])  # one in each of the three graphs


if __name__ == "__main__":
    unittest.main()

"""Read a drafted file again and find one changed item at a time."""

import tempfile
import unittest
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import flatbuffers
import numpy as np

from fast import check_drafts, drafted, drafting
from fast.check_file import File
from fast.find_model import find_model
from fast.graph import tfl
from tests.draft_fixture import drafter_at, model, original_at


class Packing(unittest.TestCase):
    def test_packed_products(self):
        from dataclasses import replace
        from fast import pack
        from tests.test_drafted import DSPARK, LANGUAGE, made, shapes
        from tests.test_late import BASE, Weights, stand_ins, weights

        class Matrix:
            def __init__(self, name, shape, bits):
                self.shape = shape
                self.bits = 32 if shape[0] == 1 and not name.endswith((".a", ".b")) else bits
                self.block, self.scale_bits = 0, 32 if self.bits < 16 else 0
                self.tensor = SimpleNamespace(version=12)

            def codes(self, start, count):
                return bytes(count * self.shape[1] * self.bits // 8)

            def scales(self, start, count):
                return np.ones(count, "<f4").tobytes()

        for bits in (8, 2, 16):
            c = replace(BASE, gate_groups=("z", "ba")) if bits == 16 else LANGUAGE
            graph = made(c, DSPARK, 3)
            sizes = stand_ins(weights(c) if c.linear_heads else Weights(shapes(c)), DSPARK).shapes
            for i in c.conv_layers:
                sizes[f"{i}.rate"] = (1, c.linear_heads)
            suffix = (".a", ".b") if bits == 16 else ("0.o",)
            matrices = {k: Matrix(k, v, bits if k.endswith(suffix) else 8) for k, v in sizes.items()}
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as folder:
                path = Path(folder, "file.litertlm")
                pack.write_file(str(path), graph, matrices, [])
                file = File(path)
                checked = check_drafts.compare_graph(file, graph, matrices)
                self.assertTrue(checked.passed, checked)
                numbers = check_drafts.compare_numbers(file, graph, matrices)
                self.assertTrue(numbers.passed, numbers)
                decoder = file.decoder
                if bits == 2:
                    code = next(code for code in decoder.model.operatorCodes if code.version == 12 and code.builtinCode == tfl.BuiltinOperator.FULLY_CONNECTED)
                    code.version = 11
                    self.assertFalse(check_drafts.compare_graph(file, graph, matrices).passed)
                if bits == 16:
                    sub = decoder.subgraph("verify")
                    one, two = [op for op in sub.operators if decoder.name(op) == "DEQUANTIZE"][:2]
                    one.inputs = two.inputs
                    self.assertFalse(check_drafts.compare_graph(file, graph, matrices).passed)


class LastCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        original = original_at(cls.folder, "original")
        old = cls.folder / "old.litertlm"
        done = model(cls.folder, original, old, "--bits", 8, context=68)
        if done.returncode:
            raise RuntimeError(done.stdout + done.stderr)
        source = drafter_at(cls.folder, "drafter")
        parser = ArgumentParser()
        drafting.add_draft_command(parser.add_subparsers())
        cls.path = cls.folder / "good.litertlm"
        cls.args = parser.parse_args(["draft", str(old), str(source), str(cls.path), "--no-test", "--threads", "1"])
        cls.both = drafting.Both(cls.args, find_model(str(source)))
        cls.both.prove()
        pool = ThreadPoolExecutor(1)
        cls.addClassCleanup(pool.shutdown)
        cls.both.read_weights(pool)
        cls.both.write(str(cls.path))
        cls.good = cls.path.read_bytes()

    def checks(self, path=None, graph=None):
        expected = SimpleNamespace(
            graph=self.both.graph if graph is None else graph,
            matrices=self.both.matrices,
            drafts=self.both.drafts,
        )
        lines = {}
        for name, line in check_drafts.lines(expected, str(path or self.path), self.args):
            lines[name] = line
            if line.passed is False:
                break
        return lines

    def wrong_byte(self, name, scale=False):
        decoder = File(self.path).decoder
        sub, tensor = next((sub, t) for sub in decoder.model.subgraphs for t in sub.tensors if t.name == name.encode())
        if scale:
            tensor = sub.tensors[tensor.quantization.details.scales]
            self.assertTrue(tensor.name.endswith(b"_scales"))
        if tensor.externalBuffer:
            buffer = decoder.external[tensor.externalBuffer]
            offset = decoder.groups[buffer.group] + buffer.offset
        else:
            model = tfl.Model.GetRootAs(decoder.file.map, decoder.begin)
            buffer = model.Buffers(tensor.buffer)
            if buffer.Offset() > 1:
                offset = decoder.begin + buffer.Offset()
            else:
                stored = buffer.DataAsNumpy()
                self.assertGreater(stored.size, 0)
                offset = stored.ctypes.data - decoder.file.bytes.ctypes.data
        wrong = self.folder / "changed.litertlm"
        data = bytearray(self.good)
        data[offset] ^= 1
        wrong.write_bytes(data)
        return self.checks(path=wrong)

    def wrong_graph(self, change):
        model = tfl.ModelT.InitFromPackedBuf(self.both.graph, 0)
        sub = next(g for g in model.subgraphs if g.name == b"verify")
        change(sub)
        builder = flatbuffers.Builder(1024)
        builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
        return self.checks(graph=bytes(builder.Output()))

    def numbers_fail(self, name, sentence, scale=False):
        lines = self.wrong_byte(name, scale)
        self.assertEqual(list(lines), ["graphs", "numbers"])
        self.assertIs(lines["graphs"].passed, True, lines["graphs"])
        self.assertIs(lines["numbers"].passed, False, lines["numbers"])
        self.assertEqual(lines["numbers"].sentence, f"the numbers of {name} in the file are not the ones that were computed: {sentence}")

    def graphs_fail(self, lines, sentence):
        self.assertEqual(list(lines), ["graphs"])
        self.assertIs(lines["graphs"].passed, False, lines["graphs"])
        self.assertEqual(lines["graphs"].sentence, f"the file does not hold the graphs that were proved: {sentence}")

    def test_good_file(self):
        lines = self.checks()
        self.assertEqual(list(lines), ["graphs", "numbers", "range", "opens", "replies"])
        self.assertIs(lines["graphs"].passed, True, lines["graphs"])
        self.assertIs(lines["numbers"].passed, True, lines["numbers"])
        self.assertEqual(lines["numbers"].details, {"weights": 50})
        for name in ("range", "opens", "replies"):
            self.assertIsNone(lines[name].passed)
            self.assertEqual(lines[name].sentence, "not asked: --no-test")

    def test_one_byte_of_a_language_matrix(self):
        self.numbers_fail("0.o", "they differ behind byte 0")

    def test_one_byte_of_a_draft_matrix(self):
        self.numbers_fail("d0.o", "they differ behind byte 0")

    def test_one_block_becomes_a_row_scale(self):
        decoder = File(self.path).decoder
        tensors = {t.name.decode(): t for t in decoder.subgraph("verify").tensors}
        for name in ("draft.w1", "draft.w2"):
            m = self.both.matrices[name]
            self.assertEqual(m.block, m.shape[1])
            q = tensors[name].quantization
            self.assertIsNone(q.details)
            np.testing.assert_array_equal(q.scale, np.frombuffer(m.scales(0, m.shape[0]), "<f2"))
        self.assertIsNotNone(tensors["d0.o"].quantization.details)

    def test_one_scale(self):
        self.numbers_fail("d0.o", "their scales are others", scale=True)

    def test_two_tiny_blocks(self):
        decoder = File(self.path).decoder
        sub = decoder.subgraph("verify")
        tensor = next(t for t in sub.tensors if t.name == b"d0.o")
        scales = sub.tensors[tensor.quantization.details.scales]
        start = decoder.stored(scales).ctypes.data - decoder.file.bytes.ctypes.data
        data = bytearray(self.good)
        data[start:start + 4] = b"\x01\x00" * 2
        wrong = self.folder / "tiny.litertlm"
        wrong.write_bytes(data)
        line = self.checks(path=wrong)["numbers"]
        self.assertFalse(line.passed)
        self.assertIn("d0.o has 2 nonzero blocks", line.sentence)

    def test_one_operator_option(self):
        def change(sub):
            option = next(op.builtinOptions for op in sub.operators if isinstance(op.builtinOptions, tfl.FullyConnectedOptionsT))
            option.keepNumDims = not option.keepNumDims

        lines = self.wrong_graph(change)
        self.graphs_fail(lines, "an operator of verify is another one, or is connected in another way")

    def test_two_tensors_trade_places(self):
        def change(sub):
            names = [t.name for t in sub.tensors]
            first, second = (next(i for i, name in enumerate(names) if name.endswith(suffix)) for suffix in (b":0.o", b":1.o"))
            sub.tensors[first], sub.tensors[second] = sub.tensors[second], sub.tensors[first]

        lines = self.wrong_graph(change)
        self.graphs_fail(lines, "verify reads 0.o in the place of 1.o")

    def test_graph_for_another_number_of_drafts(self):
        plan = self.both.plan
        other = drafted.write_drafted(plan.old.config, plan._graph_form(), plan.lengths, self.both.drafter, 3, self.both.check)
        lines = self.checks(graph=other)
        self.graphs_fail(lines, "its signatureDefs are others")


if __name__ == "__main__":
    unittest.main()

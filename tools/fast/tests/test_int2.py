"""Small signed matrices and an open linear layer with a counted update."""
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_linear_counts import Counted, HEADS, KEY, VALUE, WIDTHS
from test_recurrent import Linear
from tiny_file import TYPE, tfl

from fast import head4, int2, interrupted, run_inplace
from fast.container import Container
from fast.check_answers import cpu_answers
from fast.check_file import File, Refused, Unusable
from fast.read_lm import read
from fast.check_weights import compare_weights
from fast.check_logits import Comparison
from fast.check_kernels import compare_kernels
from fast.check_short import low_scores
from fast.plans import plan_for

Decoder = tiny_file._Decoder
product = tiny_file._Graph.product


class Bonsai(Counted):
    def build(self, signature):
        w = self.model.weights
        random = np.random.default_rng(42)
        for n in (0, 1):
            p = f"{n}."
            for name, rows in (("conv", sum(WIDTHS)), ("z", HEADS * VALUE), ("b", HEADS), ("a", HEADS), ("o", 144)):
                shape = (rows, HEADS * VALUE if name == "o" else 144)
                w[p + name] = random.integers(-80, 80, shape, dtype="i1"), random.uniform(.001, .002, (rows, 1)).astype("<f4")
            w[p + "gain"] = random.uniform(.7, 1.3, VALUE).astype("<f4")
            w[p + "before"] = random.uniform(.7, 1.3, 144).astype("<f4")
            w[p + "taps"] = random.normal(0, .4, (4, sum(WIDTHS))).astype("<f4")
            w[p + "bias"] = random.uniform(-5, -2, HEADS).astype("<f4")
            w[p + "rate"] = -random.uniform(.5, 2, HEADS).astype("<f4")
            w[p + "q_gain"] = np.full(KEY, 1 / KEY, "<f4")
            w[p + "k_gain"] = np.full(KEY, KEY ** -.5, "<f4")
        Decoder.build(self, signature)

    def port(self, name, *args):
        if name.startswith(("kv_cache_c_", "kv_cache_r_")):
            name = name[:-1] + str(int(name[-1]) - 1)
        return Decoder.port(self, name, *args)

    def attention(self, x, layer):
        if layer >= 2:
            return Decoder.attention(self, x, layer)
        if layer == 0:
            self.count_tokens()
        y = self.linear(x, layer)
        for k in "cr":
            self.outputs[f"kv_cache_{k}_{layer}"] = self.outputs.pop(f"kv_cache_{k}_{layer + 1}")
        return y


def transformed(g, x, name):
    """As in the public graph, the two small gates alone read the input directly."""
    if name.endswith((".a", ".b")):
        return product(g, x, name)
    if not hasattr(g, "transformed"):
        g.transformed = {}
    if x not in g.transformed:
        shape = g.shapes[x]
        signs = g.floats(np.resize([1., -1.], shape[-1]), [shape[-1]])
        rows = g.reshape(g.mul(x, signs), int(np.prod(shape)) // 16, 16)
        basis = g.floats(np.eye(16)[::-1], [16, 16])
        y = g.add(tiny_file.OP.FULLY_CONNECTED, [rows, basis, -1], g.shapes[rows], options="FullyConnectedOptions")
        g.transformed[x] = g.reshape(y, *shape)
    return product(g, g.transformed[x], name)


def write(path, block=False, tied=False, decoder=Decoder, basis=False, vectors=False, head8=False, **sizes):
    matrix = tiny_file._Graph.matrix

    def signed(g, name):
        if head8 and name == "head":
            return matrix(g, name)
        x, _ = g.model.weights["embed" if tied and name == "head" else name]
        rows, width = x.shape
        codes = (x.astype("i2") // 55).clip(-2, 1).astype("i1").view("u1") & 3
        packed = sum(codes[:, i::4] << (2 * i) for i in range(4))
        t = g.tensor(x.shape, TYPE.INT2, name, packed.tobytes())
        q = g.sub.tensors[t].quantization = tfl.QuantizationParametersT()
        if block and width % 128 == 0 and (tied or name != "embed"):
            scales = np.linspace(.035, .086, rows * (width // 128), dtype="<f2").reshape(rows, -1)
            q.detailsType, q.details = tfl.QuantizationDetails.BlockwiseQuantization, tfl.BlockwiseQuantizationT()
            q.details.scales = g.tensor(scales.shape, TYPE.FLOAT16, name + "_scales", scales.tobytes())
            q.details.zeroPoints, q.details.blockSize = -1, 128
        else:
            q.scale, q.zeroPoint = np.linspace(.035, .086, rows, dtype="<f4"), np.zeros(rows, "<i8")
        return t

    linear = decoder is not Decoder
    with (mock.patch.object(tiny_file, "_Decoder", decoder),
          mock.patch.object(tiny_file._Graph, "matrix", signed),
          mock.patch.object(tiny_file._Graph, "product", transformed if basis else product),
          mock.patch.object(Bonsai, "other", {"relu": "alone"} if basis else {})):
        defaults = dict(layers=4 if basis else 3 if linear else 2, hidden=144 if linear else 128, ffn=256,
                        head_dim=32, cache=64, vectors=vectors, prompts=(5, 2), head_gates="every number" if linear else False)
        tiny_file.write_tiny_file(path, **(defaults | sizes))


class TwoBits(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / f"{n}.litertlm" for n in ("old", "new"))

    def check(self, **how):
        write(self.old, **how)
        plan = plan_for(self.old)
        self.assertEqual(plan.report()["rewrite"], "whole", getattr(plan, "why", ""))
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        for path in (self.old, self.new):
            graph = read(path).decode.graph
            versions = {op.inputs[1].version for op in graph.operators if op.kind == "FULLY_CONNECTED" and op.inputs[1].type == "INT2"}
            self.assertEqual(versions, {12})
        a, b = File(self.old), File(self.new)
        weights = compare_weights(a, b, 1)
        self.assertTrue(weights.passed, weights)
        test = Comparison(a, b, 1)
        for line in (compare_kernels(test.programs[b].values(), 1), *test.run(), low_scores(test)):
            self.assertTrue(line.passed, line)

    def test_widening_inside_an_earlier_buffer(self):
        import struct
        from fast.container import Table

        write(self.old, block=True, head8=True)
        buffers = Table.root(Container(self.old).source, File(self.old).decoder.begin).tables(9)
        data = bytearray(self.old.read_bytes())
        # Place the last INT2 projection inside the INT8 head.
        struct.pack_into("<Q", data, buffers[-2]._field(2), buffers[-1].number(2, "Q") + 64)
        self.old.write_bytes(data)
        with self.assertRaisesRegex(Refused, "overlaps"):
            int2.Copy(self.old)

    def test_transposed_scales(self):
        from test_inplace import weights_inside

        def turn(model):
            sub = next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey == b"decode")
            q = next(t for t in sub.tensors if t.name == b"0.q").quantization
            scales = sub.tensors[q.details.scales]
            scales.shape = scales.shape[::-1].copy()

        write(self.old, block=True)
        weights_inside(self.old, self.new, turn)
        with self.assertRaisesRegex(Refused, "scale"):
            compare_weights(File(self.old), File(self.new), 1)
        with self.assertRaisesRegex(Refused, "scale"):
            read(self.new)

    def test_copies(self):
        write(self.old, block=True, tied=True)
        plan = plan_for(self.old)
        self.assertGreater(plan.report()["needs"]["with_test"]["temporary_disk_bytes"], 2 * self.old.stat().st_size)
        plan.write(self.new)
        with int2.copies(self.old, self.new) as paths:
            for path in paths:
                self.assertFalse(int2.has_int2(File(path)))
            before, after = read(self.new), read(paths[1])
            for name, m in before.matrices.items():
                if m.bits == 2:
                    n = after.matrices[name]
                    self.assertEqual(n.bits, 4)
                    self.assertEqual(m.scales(0, m.shape[0]), n.scales(0, n.shape[0]))
            original = paths[1].read_bytes()
            q = after.matrices["0.q"]
            for label, at in (("code", q.at), ("scales", q.scales_at)):
                data = bytearray(original)
                data[at] ^= 1
                paths[1].write_bytes(data)
                with self.assertRaisesRegex(Refused, label):
                    int2.verify(self.new, paths[1])
        self.assertFalse(any(path.exists() for path in paths))
        with mock.patch("fast.int2.need_room", side_effect=Unusable("no space")), self.assertRaisesRegex(Unusable, "no space"):
            with int2.copies(self.old, self.new):
                self.fail("created copies without checking space")

    def test_no_answer_fits(self):
        from fast.check import test_report

        write(self.old, cache=16)
        plan_for(self.old).write(self.new)
        report = test_report(self.old, self.new, threads=2, tell=lambda _: None, no_gpu=True)
        self.assertFalse(report["passed"])
        self.assertIn("No answer task fits", report["verdict"] + str(report["checks"]))

    def test_answers(self):
        write(self.old, block=True)
        plan_for(self.old).write(self.new)
        a, b = File(self.old), File(self.new)
        refusal = None, "Failed to allocate tensors", None
        for fails in (False, True):
            seen = []

            def ask(path, *args):
                if path == self.old:
                    return refusal
                self.assertFalse(int2.has_int2(File(path)))
                seen.append(path)
                return refusal if fails and len(seen) == 2 else ({"question": (True, "yes")}, None, None)

            with mock.patch("fast.check_answers._ask", ask):
                line = cpu_answers(a, b, 64, 1)
            self.assertEqual(line.passed, not fails, line)
            self.assertIn("temporary INT4", line.sentence)
            self.assertEqual(len(set(seen)), 2)
            self.assertFalse(any(path.exists() for path in seen))

    def test_wrong_numbers(self):
        write(self.old, block=True)
        plan_for(self.old).write(self.new)
        m = read(self.new).matrices["head"]
        original = self.new.read_bytes()
        for label, at in (("code", m.at), ("scale", m.scales_at)):
            with self.subTest(label):
                data = bytearray(original)
                data[at] ^= 1
                self.new.write_bytes(data)
                self.assertFalse(compare_weights(File(self.old), File(self.new), 1).passed)
        data = bytearray(original)
        for at, size in ((m.at, m.shape[1] // 4), (m.scales_at, m.scale_bits // 8)):
            data[at:at + size * 2] = data[at + size:at + size * 2] + data[at:at + size]
        self.new.write_bytes(data)
        a, b = File(self.old), File(self.new)
        self.assertTrue(compare_weights(a, b, 1).passed)
        self.assertFalse(Comparison(a, b, 1).run()[0].passed)

    def test_wrong_gate(self):
        write(self.old, decoder=Bonsai)
        plan_for(self.old).write(self.new)
        weights = read(self.new).matrices
        a, b = weights["0.a"], weights["0.b"]
        data = bytearray(self.new.read_bytes())
        at = a.at + a.runs[0][0] * a.shape[1] // 4
        data[at:at + a.shape[1] // 4] = b.codes(0, 1)
        self.new.write_bytes(data)
        self.assertFalse(compare_weights(File(self.old), File(self.new), 1).passed)

    def test_in_place(self):
        # The two counted layers are followed by a layer with a state the whole reader does not know.
        write(self.old, decoder=Counted)
        plan = plan_for(self.old)
        report = plan.report()
        self.assertEqual(report["rewrite"], "in_place")
        self.assertTrue(report["why_not_whole"])
        self.assertGreater(report["needs"]["with_test"]["temporary_disk_bytes"], 2 * self.old.stat().st_size)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])

    def test_file_in_place(self):
        # Short keys rule out a whole rewrite. Ordinary operators let the CPU compare every state.
        write(self.old, block=True, decoder=Linear, cache=2048, hidden=64, key=16, prefix="", scores=True,
              head_gates=False, fault="", damage="")
        cli = HERE.parent / "fast.py"
        main = runpy.run_path(str(cli))["main"]
        run = run_inplace.run_both

        def wrong_code(old, new, *args):
            # Damage a code after the structural proof, so the state check itself must catch it.
            head = head4.locate(Container(new))[0]
            self.assertEqual(head.bits, 2)
            data, was = bytearray(Path(new).read_bytes()), Path(new).stat()
            data[head.at] ^= 1
            # Give the state check a damaged copy. Rewriting the staged file
            # would also trigger the separate check for replacement during a test.
            new = Path(new).with_name("damaged.litertlm")
            Path(new).write_bytes(data)
            os.utime(new, ns=(was.st_atime_ns, was.st_mtime_ns))  # a later date would already keep the name back
            return run(old, new, *args)

        for bad in (False, True):
            new = self.old.with_name("wrong.litertlm") if bad else self.new
            report = new.with_suffix(".json")
            argv = [str(cli), "file", str(self.old), str(new), "--threads", "1", "--json", str(report), "--no-gpu"]
            with (self.subTest(bad=bad), mock.patch.object(sys, "argv", argv), mock.patch.object(interrupted, "listen"),
                  mock.patch.object(tempfile, "tempdir", str(self.old.parent)), redirect_stdout(io.StringIO()) as out,
                  mock.patch.object(run_inplace, "run_both", wrong_code if bad else run),
                  mock.patch.object(run_inplace, "same_states", wraps=run_inplace.same_states) as states,
                  mock.patch.object(run_inplace, "same_answers", wraps=run_inplace.same_answers) as answers):
                self.assertEqual(main(), int(bad), out.getvalue())
                paths = states.call_args.args[:2]
                self.assertFalse(any(p.exists() for p in paths))
                self.assertFalse(list(self.old.parent.glob("fast-int2-*")))
                if bad:
                    self.assertIn("decode gives other numbers", out.getvalue())
                    self.assertFalse(new.exists())
                    self.assertTrue(new.with_suffix(".failed.litertlm").is_file())
                else:
                    self.assertEqual(paths, answers.call_args.args[:2])
                    result = json.loads(report.read_text())
                    self.assertEqual(result["rewrite"], "in_place")
                    checks = {line["name"]: line for line in result["test"]["checks"]}
                    self.assertEqual(checks["states"]["graphs"], ["prefill_5", "prefill_2", "decode"])
                    for name in ("states", "answers"):
                        self.assertTrue(checks[name]["passed"])
                        self.assertTrue(checks[name]["int2_copies"])
                        self.assertIn("temporary INT4 copies", checks[name]["sentence"])

    def test_basis(self):
        self.check(decoder=Bonsai, basis=True, block=True, tied=True, vectors=True)

    def test_linear(self):
        self.check(decoder=Bonsai)

    def test_plain(self):
        self.check(block=True, tied=True)


if __name__ == "__main__":
    unittest.main()

"""Small mixed decoders written in the open forms, and damage to both sides of the rewrite."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import check_weights, convolutions, read_lm, report, rewrite, rotation  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_kernels import compare_kernels  # noqa: E402
from fast.check_logits import Comparison  # noqa: E402
from fast.check_short import Packed  # noqa: E402
from fast.check_weights import compare_weights  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.graph import frequencies, tfl  # noqa: E402
from fast.pack import oldest_runtime  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.rewrite import Rewrite  # noqa: E402

N = 64
FORMS = ("mask", "tokens", "positions", "wide")  # wide: a sum of products for one token, a convolution over the width for more


class Mixed(tiny_file._Decoder):
    """Two convolutions with an attention layer between them."""

    def build(self, signature):
        self.wrong = self.s["wrong"] if self.s["damage"] == signature else ""
        self.form = self.s["form"]
        self.wide = self.form == "wide"
        self.length = 7 if self.form == "positions" else 3
        w, rng = self.model.weights, np.random.default_rng(42)
        for i in (0, 2):
            w[f"{i}.abc"] = (
                rng.integers(-80, 80, (3 * N, N), dtype="i1"), rng.uniform(.001, .003, (3 * N, 1)).astype("<f4"))
            w[f"{i}.filter"] = rng.normal(0, .3, (self.length, N)).astype("<f4")
        if self.s["wrong"] in ("states", "both ports"):
            # Do not let the comparison of the filters give the exchange away.
            w["2.filter"] = w["0.filter"].copy()
        for i in range(3):
            for name in ("o", "down"):
                w[f"{i}.{name}.gain"] = rng.uniform(.8, 1.2, N).astype("<f4")

        def product(g, x, name):
            y = plain(g, x, name)
            if self.form == "positions" and name.endswith((".o", ".down")):
                return g.norm(y, name + ".gain", self.s["eps"])
            return y

        plain = tiny_file._Graph.product
        with mock.patch.object(tiny_file._Graph, "product", product):
            super().build(signature)

    def cast(self, x, kind):
        g = self.g
        return g.add(OP.CAST, [x], g.shapes[x], kind, "CastOptions", inDataType=g.sub.tensors[x].type, outDataType=kind)

    def waves(self, width, base):
        if not self.s.get("half"):
            return super().waves(width, base)
        # Half of the pairs turn. The pairs still span the two halves of the whole head.
        g = self.g
        at = self.cast(g.reshape(self.positions, 1, self.t, 1), TYPE.FLOAT32)
        row = np.zeros(width // 2, "<f4")
        for i in range(width // 4):
            row[i] = np.float32(1) / np.float32(1_000_000 ** (2 * i / width))
        angle = g.mul(at, g.floats(row, [len(row)]))
        angle = g.concat([angle, angle], 2)
        return tuple(g.add(op, [angle], g.shapes[angle]) for op in (OP.COS, OP.SIN))

    def flags(self):
        g, t = self.g, self.t
        if self.form == "mask":
            rows = g.reshape(self.mask, t, self.s["cache"])
            best = g.add(OP.REDUCE_MAX, [rows, g.ints(1)], [t], options="ReducerOptions")
            real = g.add(OP.GREATER, [best, g.floats(-1000, [])], [t], TYPE.BOOL)
        elif self.form == "tokens":
            real = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.ints(0)], [1, t], TYPE.BOOL)
        else:
            places = [g.slice(self.positions, [j], [t - 1]) for j in (1, 0)]
            rises = g.add(OP.GREATER, places, [t - 1], TYPE.BOOL)
            first = g.tensor([1], TYPE.BOOL, data=b"\1")
            real = g.add(OP.CONCATENATION, [first, rises], [t], TYPE.BOOL, "ConcatenationOptions", axis=0)
        flags = self.cast(g.reshape(real, 1, t, 1), TYPE.FLOAT32)
        count = g.add(OP.SUM, [flags, g.ints(1, 2)], [1], options="ReducerOptions")
        return flags, g.ints(t) if self.wrong == "padding" else self.cast(count, TYPE.INT32)

    def attention(self, x, layer):
        if layer == 1:
            return super().attention(x, layer)
        g, t, length = self.g, self.t, self.length
        kept, shape = length - 1, [1, t, N]
        if t > 1:
            if layer == 0:
                self.real, self.count = self.flags()
            if self.form != "mask":
                x = g.mul(x, self.real)
        row = g.product(x, f"{layer}.abc")
        order = (2, 1, 0) if self.wrong == "a and c" else (0, 1, 2)
        a, b, c = [g.slice(row, [0, 0, i * N], shape) for i in order]
        s = g.mul(a, c)
        if t > 1 and self.form == "mask":
            s = g.mul(s, self.real)
        s = g.reshape(s, 1, N, 1) if t == 1 else g.transpose(s, 0, 2, 1)
        source = 2 - layer if self.wrong in ("states", "both ports") else layer
        state = self.port(f"kv_cache_c_{source}", [1, N, kept])
        whole = g.concat([state, s], 2)
        target = source if self.wrong == "both ports" else layer
        self.outputs[f"kv_cache_c_{target}"] = self.remember(whole, kept)
        w = self.model.weights[f"{layer}.filter"].copy()
        if self.wrong == "reversed":
            w = w[::-1]
        if self.wrong == "row":
            w[1, 3] = np.nextafter(w[1, 3], np.float32(0))
        if length == 3 and not (self.wide and t == 1):
            over = (lambda n: (1, 1, n, N)) if self.wide else (lambda n: (1, n, 1, N))
            values = g.transpose(g.reshape(whole, 1, N, t + kept, 1), *((0, 3, 2, 1) if self.wide else (0, 2, 3, 1)))
            bias = np.zeros(N)
            bias[4] = 1e-20 if self.wrong == "bias" else 0
            inputs = [values, g.floats(w, over(length)), g.floats(bias, [N])]
            y = g.add(OP.DEPTHWISE_CONV_2D, inputs, over(t), options="DepthwiseConv2DOptions", padding=1,
                      strideW=1, strideH=1, depthMultiplier=1, dilationHFactor=2 if self.wrong == "dilation" else 1)
            y = g.reshape(y, *shape)
        elif t == 1:
            y = g.add(OP.SUM, [g.mul(whole, g.floats(w.T, [1, N, length])), g.ints(2)], [1, N], options="ReducerOptions")
        else:
            for j in range(length):
                source = state if j + t <= kept else whole
                piece = s if j == kept else g.slice(source, [0, 0, j], [1, N, t])
                part = g.mul(piece, g.floats(w[j], [1, N, 1]))
                total = g.plus(total, part) if j else part
            y = g.transpose(total, 0, 2, 1)
        return g.mul(b, y)

    def remember(self, whole, kept):
        g, t = self.g, self.t
        shape = [1, N, kept]
        if t == 1:
            return g.slice(whole, [0, 0, 0 if self.wrong == "shift" else 1], shape)
        indices = g.add(OP.ADD, [self.count, g.ints(*range(kept))], [kept], TYPE.INT32, "AddOptions")
        if self.form in ("positions", "wide"):
            return g.add(OP.GATHER, [whole, indices], shape, options="GatherOptions", axis=2)
        if self.form == "tokens":
            places = g.tensor([t + kept, 1], TYPE.INT32, data=np.arange(t + kept, dtype="<i4").tobytes())
            which = g.add(OP.EQUAL, [g.reshape(indices, 1, kept), places], [t + kept, kept], TYPE.BOOL)
            return g.add(OP.BATCH_MATMUL, [whole, self.cast(which, TYPE.FLOAT32)], shape, options="BatchMatMulOptions")
        ok = g.add(OP.LESS, [indices, g.ints(t + kept)], [kept], TYPE.BOOL)
        rows = g.add(OP.GATHER_ND, [g.transpose(whole, 2, 0, 1), g.reshape(indices, kept, 1)], [kept, 1, N])
        return g.add(OP.SELECT_V2, [ok, g.transpose(rows, 1, 2, 0), g.floats(np.nan, [])], shape, options="SelectV2Options")


class Convolutions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / f"{n}.litertlm" for n in ("old", "new"))

    def write(self, form, wrong="", damage="decode", prompts=(16, 4, 1), **options):
        with mock.patch.object(tiny_file, "_Decoder", Mixed):
            tiny_file.write_tiny_file(self.old, layers=3, hidden=N, prompts=prompts, cache=128,
                                      form=form, wrong=wrong, damage=damage, **options)

    def test_filter_by_channels(self):
        """Files for LiteRT-LM 0.19 keep the four numbers of a channel side by side, newer ones all channels of a step, as every body does that has
        the filter as well. The graphs of LFM2 choose zeros for the state themselves in front of the first token."""
        steps, found = np.arange(4 * N, dtype="f4").reshape(4, N), []
        nothing = np.zeros(1, "f4")
        for numbers, shape, state, start in ((steps, (1, 4, N), 1, nothing), (steps.T, (N, 1, 4), 1, nothing), (steps, (1, 4, N), 7, nothing), (steps, (1, 4, N), 7, nothing + 1)):
            choice = SimpleNamespace(kind="SELECT_V2", inputs=[5, 6, 1], outputs=[7])
            op = SimpleNamespace(kind="odml.short_conv_step", inputs=[0, state, 2], outputs=[3], builtinOptions2=SimpleNamespace(decompositionSubgraphIndex=0))
            sub = SimpleNamespace(operators=[choice, op], tensors={2: SimpleNamespace(shape=shape, type=check_weights.TYPE.FLOAT32, data=numbers), 6: SimpleNamespace(data=start)})
            body = SimpleNamespace(operators=[SimpleNamespace(kind="DEPTHWISE_CONV_2D", inputs=[0, 1])], tensors={1: SimpleNamespace(data=steps)})
            graph = SimpleNamespace(subgraph=lambda _, s=sub: s, ports=lambda _: ({"kv_cache_c_0": 1}, {}), name=lambda o: o.kind,
                                    stored=lambda t: np.ascontiguousarray(t.data).reshape(-1).view("u1"), model=SimpleNamespace(subgraphs=[body]))
            if start.any():  # the state is not emptied but filled with something else
                with self.assertRaisesRegex(Refused, "one constant filter per state"):
                    check_weights._filters(graph, "decode", set())
                continue
            found.append(check_weights._filters(graph, "decode", set()))
        self.assertEqual(found, [{"kv_cache_c_0": steps.tobytes()}] * 3)

    def test_round_trip(self):
        for form in FORMS:
            with self.subTest(form):
                self.write(form)
                plan = Rewrite(self.old)
                c = plan.old.config
                self.assertEqual(Config.from_dict(c.as_dict()), c)
                self.assertEqual(c.conv_layers, (0, 2))
                self.assertEqual(c.extra_norms, form == "positions")
                self.assertEqual(plan.after[convolutions.NAME], 2)
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                new = read(self.new)
                self.assertLess(new.prove(), plan.limit)
                for name in new.model.signature_names:
                    call = new.model.signature(name)
                    ops = [o for o in call.graph.operators if o.kind == convolutions.NAME]
                    self.assertEqual(len(ops), 2)
                    for i, op in zip(c.conv_layers, ops):
                        self.assertEqual(op.attributes, {"conv_L_cache": c.conv_length})
                        self.assertEqual(len(op.inputs), 3 if name in ("decode", "prefill_1") else 4)
                        self.assertIs(op.inputs[1], call.inputs[f"kv_cache_c_{i}"])
                        self.assertIs(op.outputs[1], call.outputs[f"kv_cache_c_{i}"])
                        self.assertEqual(op.inputs[1].shape, (1, c.conv_length - 1, N))
                        self.assertEqual(op.inputs[2].values().tobytes(), plan.old.matrices[f"{i}.filter"].codes(0, 1))
                self.new.unlink()

    def test_refused(self):
        faults = {
            "shift": "convolution rows",
            "states": "layer order",
            "both ports": "layer order",
            "a and c": "first and third parts",
            "reversed": "filter.*differs",
            "row": "filter.*differs",
            "padding": "convolution state.*then decode",
            "bias": "bias.*zero",
            "dilation": "unit stride, dilation and multiplier",
        }
        for form in FORMS:
            for wrong, message in faults.items():
                if form == "positions" and wrong in ("bias", "dilation"):
                    continue
                prompt = wrong in ("padding", "row", "both ports") or form == "wide" and wrong in ("bias", "dilation")
                with self.subTest(form, wrong=wrong):
                    self.write(form, wrong, "prefill_4" if prompt else "decode")
                    with self.assertRaisesRegex(Refused, message):
                        read(self.old).prove()

    def test_interpreter(self):
        self.write("mask")
        plan = Rewrite(self.old)
        plan.write(self.new)
        comparison = Comparison(File(self.old), File(self.new), 1)
        line = compare_kernels(comparison.programs[comparison.new].values(), 1)
        self.assertTrue(line.passed, line)
        for line in comparison.run():
            self.assertTrue(line.passed, line)
        self.assertTrue(compare_weights(comparison.old, comparison.new, 1).passed)

        # A change in the last bit of one filter need not show in the scores.
        graph = comparison.new.decoder
        sub = graph.subgraph("decode")
        step = next(op for op in sub.operators if graph.name(op) == convolutions.NAME)
        buffer = graph.model.buffers[sub.tensors[step.inputs[2]].buffer]
        buffer.data = buffer.data.copy()
        buffer.data[4 * N] ^= 1
        self.assertFalse(compare_weights(comparison.old, comparison.new, 1).passed)

    def test_four_at_a_time(self):
        # A four-token graph takes slices directly from the six old rows. The next call must see what this one wrote.
        self.write("positions", prompts=(4, 1))
        Rewrite(self.old).write(self.new)
        comparison = Comparison(File(self.old), File(self.new), 1)
        for line in comparison.run():
            self.assertTrue(line.passed, line.sentence)

    def test_packed(self):
        self.write("mask")
        Rewrite(self.old).write(self.new)
        comparison = Comparison(File(self.old), File(self.new), 1)
        program = comparison.programs[comparison.new]["prefill_4"]
        packed = Packed([[0], [1, 2], [3]], 4)
        d, op = next((d, op) for d, steps in program.operators.items() for op in steps if program.graph.name(op) == convolutions.NAME)
        w = program.graph.constant(program.sub.tensors[op.inputs[2]]).reshape(3, N)
        given = {op.inputs[0]: np.ones((1, 4, 3 * N), "f4"), op.outputs[0]: np.zeros((1, 4, N), "f4")}
        packed.separate(program, d, given)
        np.testing.assert_array_equal(given[op.outputs[0]][0], [w[2], w[2], w[1] + w[2], w[2]])

    def test_padding_in_body(self):
        self.write("tokens")
        original = convolutions.step

        def all_rows(g, row, state, weight, count=None):
            if count is not None:
                count = g.integers([g.shapes[row][1]])
            return original(g, row, state, weight, count)

        with mock.patch.object(convolutions, "step", all_rows):
            with self.assertRaisesRegex(Refused, "convolution state.*then decode"):
                Rewrite(self.old)

    @staticmethod
    def by_number(g, mask, t):
        ids = next(i for i, tensor in enumerate(g.sub.tensors) if tensor.name == "tokens")
        nonzero = g.op(OP.NOT_EQUAL, [ids, g.integers([0])], [1, t], TYPE.BOOL)
        flags = g.cast(g.reshape(nonzero, [1, t, 1]))
        count = g.op(OP.SUM, [flags, g.integers([1, 2])], [1], options=tfl.ReducerOptionsT())
        return flags, g.cast(count, TYPE.INT32)

    def test_real_zero(self):
        self.write("mask")
        with mock.patch.object(convolutions, "real_tokens", self.by_number):
            with self.assertRaisesRegex(Refused, "convolution state.*then decode"):
                Rewrite(self.old)

    def test_long_prompt_of_a_file_that_goes_by_the_token_number(self):
        """Among so many tokens drawn at random is the one that stands for an empty place. The old graphs are right to leave it out."""
        for prompts in (512,), (512, 64):
            with self.subTest(prompts=prompts), mock.patch.object(tiny_file, "_Decoder", Mixed):
                tiny_file.write_tiny_file(self.old, layers=3, hidden=N, prompts=prompts, cache=1024, form="tokens", wrong="", damage="decode")
                Rewrite(self.old).write(self.new)
                for line in Comparison(File(self.old), File(self.new), 1).run():
                    self.assertTrue(line.passed, line)
                self.new.unlink()

    def test_old_file_that_goes_by_the_token_number(self):
        """A public file has the operator already and counts the tokens that are not 0. It is right, for no real token is 0; the new one goes by the mask."""
        self.write("mask")
        with mock.patch.object(convolutions, "real_tokens", self.by_number), mock.patch.object(read_lm, "prove_padded", lambda *a, **k: (0.0, 0.0)):
            Rewrite(self.old).write(self.new)
        old = read(self.new)
        self.assertTrue(any(o.kind == "NOT_EQUAL" for o in old.model.signature("prefill_4").graph.operators))
        self.assertLess(old.prove(), 1e-6)
        plan = Rewrite(self.new)
        for name in ("prefill_16", "prefill_4"):
            tokens = plan.new.signature(name).inputs["tokens"]
            self.assertFalse([o for o in plan.new.signature(name).graph.operators if o.kind == "NOT_EQUAL" and o.inputs[0] is tokens])

    def test_old_file_that_keeps_its_empty_rows(self):
        self.write("mask")

        def all_rows(g, mask, t):  # right only for a prompt that fills the graph
            return self.by_number(g, mask, t)[0], g.integers([t])

        with mock.patch.object(convolutions, "real_tokens", all_rows), mock.patch.object(read_lm, "prove_padded", lambda *a, **k: (0.0, 0.0)):
            Rewrite(self.old).write(self.new)
        with self.assertRaisesRegex(Refused, "convolution state.*then decode"):
            read(self.new).prove()

    def test_oldest_release(self):
        """A GPU takes a convolution over 3 tokens as one operator since 0.20.0, and one over 7 since 0.21.0. A CPU runs the body."""
        for form, first in (("mask", "0.20.0"), ("positions", "0.21.0")):
            with self.subTest(form):
                self.write(form)
                plan = Rewrite(self.old)
                self.assertEqual(report.describe(plan)["meant_for"]["oldest_runtime"], first)
                plan.write(self.new)
                self.assertEqual(oldest_runtime(Container(self.new), "0.0.1"), first)
                self.new.unlink()
        self.assertEqual(Rewrite(self.old, path="cpu").oldest_runtime, "0.20.0")
        self.assertRaisesRegex(Unusable, "needs? LiteRT-LM 0.21.0 or later, not 0.20.1", Rewrite, self.old, runtime="0.20.1")

    def test_every_number_of_real_tokens(self):
        """A count that is wrong for a prompt of one token alone. The proof and the check of the kernels both have to see it."""
        self.write("mask")
        original = convolutions.real_tokens

        def at_least_two(g, mask, t):
            flags, count = original(g, mask, t)
            return flags, g.op(OP.MAXIMUM, [count, g.integers([2])], [1], TYPE.INT32)

        with mock.patch.object(convolutions, "real_tokens", at_least_two):
            with self.assertRaisesRegex(Refused, "convolution state .* with 1 tokens, then decode"):
                Rewrite(self.old)
            with mock.patch.object(rewrite, "prove_graph", lambda *a, **k: 0.0):
                Rewrite(self.old).write(self.new)
        comparison = Comparison(File(self.old), File(self.new), 1)
        line = compare_kernels(comparison.programs[comparison.new].values(), 1)
        self.assertFalse(line.passed)
        self.assertIn("told to keep [2] tokens where the mask has 1 real rows", str(line))

    def test_state_behind_a_single_token(self):
        """Rows of the state that are lost when fewer real tokens come in than it holds. The proof and the check of the kernels both have to see it."""
        original = convolutions.last_rows

        def lost(g, joined, kept, count):
            return original(g, joined, kept, count and g.op(OP.MAXIMUM, [count, g.integers([kept])], [1], TYPE.INT32))

        for form in ("mask", "positions"):  # three tokens and seven
            with self.subTest(form), mock.patch.object(convolutions, "last_rows", lost):
                self.write(form, prompts=(16,))
                with self.assertRaisesRegex(Refused, "convolution state"):
                    Rewrite(self.old)
                with mock.patch.object(rewrite, "prove_graph", lambda *a, **k: 0.0):
                    Rewrite(self.old).write(self.new)
                comparison = Comparison(File(self.old), File(self.new), 1)
                self.assertFalse(compare_kernels(comparison.programs[comparison.new].values(), 1).passed)
                self.new.unlink()

    def test_more_tokens_than_a_gpu_counts(self):
        self.write("mask", prompts=(64, 4))
        with mock.patch.object(rewrite, "COUNTED", 32), self.assertRaisesRegex(Refused, "only counts up to 32 of them. This file has a prompt graph of 64"):
            Rewrite(self.old)

    def test_the_ledger_chooses(self):
        """The form of the attention goes by timings here too, not by the number of operators."""
        self.write("mask", kv_heads=1)
        plan = Rewrite(self.old)
        self.assertEqual(plan.form["decode"]["attention"], "two_products")
        bits = report.describe(plan)["bits"]
        self.assertEqual([bits[n] for n in ("0.filter", "0.abc", "1.q")], [32, 8, 8])
        asked = Rewrite(self.old, ["attention.one_operator"])
        self.assertEqual(asked.form["decode"]["attention"], "one_operator")
        self.assertGreater(sum(plan.after.values()), sum(asked.after.values()))

    def test_attributes_and_ports(self):
        self.write("mask")
        plan = Rewrite(self.old)
        c, call = plan.old.config, plan.new.signature("prefill_4")
        ops = [o for o in call.graph.operators if o.kind == convolutions.NAME]
        for attrs in ({"conv_L_cache": 3.0}, {"conv_L_cache": 7}, {"conv_L_cache": 3, "more": 1}):
            with self.subTest(attrs), mock.patch.object(ops[0], "attributes", attrs):
                with self.assertRaisesRegex(Refused, "inputs, outputs and length"):
                    convolutions.ports(call, c)
        with mock.patch.object(ops[0], "inputs", [ops[0].inputs[0], ops[1].inputs[1], *ops[0].inputs[2:]]):
            with self.assertRaisesRegex(Refused, "layer order"):
                convolutions.ports(call, c)
        with mock.patch.object(ops[0], "inputs", [*ops[0].inputs[:2], ops[1].inputs[2], ops[0].inputs[3]]):
            with self.assertRaisesRegex(Refused, "filter.*GPU"):
                convolutions.ports(call, c)
        with mock.patch.object(call.inputs["kv_cache_c_0"], "shape", (1, N, 2)):
            with self.assertRaisesRegex(Refused, "shape or type"):
                convolutions.ports(call, c)
        with mock.patch.object(call.inputs["kv_cache_k_1"], "shape", (1, 2, 4, 8)):
            with self.assertRaisesRegex(Refused, "another kv_cache_k_1"):
                plan._same_ports()

    def test_partial_rotation(self):
        row = frequencies(1_000_000, 128)
        row[32:] = 0
        self.assertEqual(rotation.partial(row), (1_000_000, .5))
        self.assertIs(type(rotation.partial(row)[1]), float)
        for wrong in (0, 4, 42):
            with self.subTest(wrong):
                changed = row.copy()
                changed[wrong] = .123
                with self.assertRaisesRegex(Refused, "frequencies"):
                    rotation.base_of(changed, 128)
        self.write("positions", half=True)
        plan = Rewrite(self.old)
        plan.write(self.new)
        program = Comparison(File(self.old), File(self.new), 1)
        line = compare_kernels(program.programs[program.new].values(), 1)
        self.assertTrue(line.passed, line)
        for line in program.run():
            self.assertTrue(line.passed, line)


if __name__ == "__main__":
    unittest.main()

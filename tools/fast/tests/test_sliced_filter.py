"""A four-row filter and a stable softplus inside two composites."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from flatbuffers import flexbuffers

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from tiny_file import OP, TYPE, tfl  # noqa: E402
from test_recurrent import D, H, N, Linear  # noqa: E402

from fast import read_lm  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_logits import Comparison  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import frequencies  # noqa: E402
from fast.plans import plan_for  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.rotation import partial  # noqa: E402
from fast.rewrite import BLOCK  # noqa: E402


def composite(g, name, inputs, attributes, build):
    b = tiny_file._Graph(g.model, name + ".impl")
    args = [b.input(g.shapes[i], g.sub.tensors[i].type) for i in inputs]
    b.sub.outputs = list(build(b, *args))
    y, state = (b.shapes[i] for i in b.sub.outputs)
    out = g.add(OP.STABLEHLO_COMPOSITE, inputs, y)
    op = g.sub.operators[-1]
    op.builtinOptions2Type = tfl.BuiltinOptions2.StableHLOCompositeOptions
    o = op.builtinOptions2 = tfl.StableHLOCompositeOptionsT()
    o.name, o.decompositionSubgraphIndex, o.version = name.encode(), b.number, 1
    o.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attributes)), "u1")
    op.outputs.append(g.tensor(state))
    return out, op.outputs[1]


class Sliced(Linear):
    def attention(self, x, layer):
        if layer == 2:
            return super().attention(x, layer)
        if not layer:
            self.real, self.count = self.flags()
        g, t, p = self.g, self.t, f"{layer}."
        w, n = self.model.weights, self.width
        eps = float(np.float32(self.s["eps"]))
        w[p + "zba"] = tuple(np.concatenate(group) for group in zip(*(w[p + role] for role in "zba")))
        conv, state = (f"kv_cache_{kind}_{layer}" for kind in "cr")
        row = g.product(x, p + "x")
        args = [row, self.port(conv, [1, 3, n]), g.floats(w[p + "w"], [1, 4, n])]
        if t > 1:
            args.append(self.count)
        attrs = dict(conv_L_cache=4, is_gated=False, use_silu=True)
        mixed, self.outputs[conv] = composite(g, "odml.short_conv_step", args, attrs, self.mix)
        log = np.log(-w[p + "rate"])
        if self.fault == "overflow":
            log[0] = 100
        flag = g.reshape(self.real, 1, t) if t > 1 else g.floats(0 if self.fault == "mask" else 1, [1, 1])
        args = [mixed, g.product(x, p + "zba"), g.floats(log, [H]), g.floats(w[p + "bias"], [H]),
                g.floats(w[p + "out"], [D]), self.port(state, [1, H, self.key, D]), flag]
        attrs = dict(eps=eps, mode=0, norm_eps=eps)
        y, self.outputs[state] = composite(g, "odml.gated_delta_block", args, attrs, self.block)
        return y

    def mix(self, b, x, history, weight, count=None):
        t, n = self.t, self.width
        joined = b.concat([history, x], 1)
        for i in range(4):
            j = 1 - i if self.fault == "row" and i < 2 else i
            w = b.slice(weight, [0, j, 0], [1, 1, n])
            part = b.mul(x if i == 3 else b.slice(joined, [0, i, 0], [1, t, n]), w)
            y = b.plus(y, part) if i else part
        at = b.ints(1, 2, 3) if count is None else b.add(OP.ADD, [count, b.ints(0, 1, 2)], [3], TYPE.INT32, "AddOptions")
        new = b.add(OP.GATHER, [joined, at], [1, 3, n], options="GatherOptions", axis=1)
        return b.mul(y, b.add(OP.LOGISTIC, [y], b.shapes[y])), new

    def block(self, b, mixed, gates, log, bias, gain, state, flag):
        t = self.t
        z = b.slice(gates, [0, 0, 0], [1, t, H * D])
        take, a = (b.slice(gates, [0, 0, i], [1, t, H]) for i in (H * D, H * (D + 1)))
        x = b.plus(a, bias)
        each = lambda op, y: b.add(op, [y], b.shapes[y])
        relu = each(OP.RELU, a if self.fault == "relu" else x)
        absolute = each(OP.ABS, a if self.fault == "abs" else x)
        exp = each(OP.EXP, b.mul(absolute, b.floats(-1, [])))
        soft = b.plus(relu, each(OP.LOG, b.plus(exp, b.floats(1, []))))
        rate = b.mul(each(OP.EXP, log), b.floats(1 if self.fault == "sign" else -1, []))
        mask = b.reshape(flag, 1, t, 1)
        take = b.mul(each(OP.LOGISTIC, take), mask)
        decay = b.mul(b.mul(rate, soft), mask)
        y, new = self.counted(b, mixed, take, decay, state, flag)
        mean = b.add(OP.MEAN, [b.mul(y, y), b.ints(3)], [1, t, H, 1], options="ReducerOptions", keepDims=True)
        norm = b.mul(b.mul(y, each(OP.RSQRT, b.plus(mean, b.floats(self.s["eps"], [])))), gain)
        return b.mul(b.reshape(norm, 1, t, H * D), b.mul(z, each(OP.LOGISTIC, z))), new

    def counted(self, b, mixed, take, decay, state, flag):
        t, k = self.t, self.key

        def normalized(at, scale):
            y = b.reshape(b.slice(mixed, [0, 0, at], [1, t, k]), 1, t, 1, k)
            mean = b.add(OP.MEAN, [b.mul(y, y), b.ints(3)], [1, t, 1, 1], options="ReducerOptions", keepDims=True)
            inv = b.add(OP.RSQRT, [b.plus(mean, b.floats(self.s["eps"] / k, []))], [1, t, 1, 1])
            return b.transpose(b.mul(b.mul(y, inv), b.floats(scale, [])), 0, 2, 1, 3)

        q, key = normalized(0, 1 / k), normalized(k, k ** -.5)
        v = b.reshape(b.slice(mixed, [0, 0, 2 * k], [1, t, H * D]), 1, t, H, D)
        args = [q, key, b.transpose(v, 0, 2, 1, 3), b.transpose(take, 0, 2, 1), b.transpose(decay, 0, 2, 1), state]
        if t > 1:
            numbers = b.mul(flag, b.floats(np.arange(1, t + 1), [1, t]))
            last = b.add(OP.REDUCE_MAX, [numbers, b.ints(1)], [1], options="ReducerOptions")
            count = b.add(OP.CAST, [last], [1], TYPE.INT32, "CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32)
            args.append(last if self.fault == "count" else count)
        y = b.add(OP.CUSTOM, args, [1, H, t, D])
        op = b.sub.operators[-1]
        self.model.schema.operatorCodes[op.opcodeIndex].customCode = b"gated_delta_update"
        options = {"mode": int(self.fault == "mode"), "state_dtype": "float32"}
        op.customOptions = np.frombuffer(bytes(flexbuffers.Dumps(options)), "u1")
        new = b.tensor(b.shapes[state])
        op.outputs.append(new)
        return b.transpose(y, 0, 2, 1, 3), new


class Flagged(Sliced):
    """In the graph for one token a flag of the token multiplies what goes into the convolution, as in the published file of Qwen3.5-35B-A3B."""

    def flags(self):
        found = super().flags()
        if self.t == 1:
            g, product = self.g, self.g.product
            real = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.ints(257)], [1, 1], TYPE.BOOL)
            row = g.reshape(g.add(OP.CAST, [real], [1, 1], options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32), 1, 1, 1)
            g.product = lambda x, name, *args: g.mul(product(x, name, *args), row) if name.endswith(".x") else product(x, name, *args)
        return found


class SlicedFilter(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / f"{n}.litertlm" for n in ("old", "new"))

    def write(self, fault="", kind=Sliced, **options):
        with mock.patch.object(tiny_file, "_Decoder", kind):
            tiny_file.write_tiny_file(self.old, layers=3, hidden=N, cache=64, prompts=(5, 1),
                                      fault=fault, damage="prefill_1" if fault == "mask" else "prefill_5", prefix="", key=128, custom=True, **options)

    def test_round_trip(self):
        self.write()
        plan = plan_for(self.old, [BLOCK])
        self.assertEqual(plan.report()["rewrite"], "whole")
        self.assertTrue(plan.old.config.linear_mean)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        after = read(self.new)
        after.prove()
        self.assertIn("in the fast form already", plan_for(self.new).report()["why_not"])
        for i in (0, 1):
            old = [o for o in plan.old.decode.graph.operators if o.kind == "odml.gated_delta_block"][i]
            new = after.matrices[f"{i}.a_log"].tensor.values()
            self.assertEqual(new.tobytes(), old.inputs[2].values().tobytes())
            self.assertEqual((-np.exp(new)).tobytes(), (-np.exp(old.inputs[2].values())).tobytes())

    def test_only_by_name(self):
        """The block is there already, so the edit in place is enough."""
        self.write(scores=True)
        with mock.patch.object(read_lm.OldFile, "prove", side_effect=AssertionError):
            plan = plan_for(self.old)
        report = plan.report()
        self.assertEqual(report["rewrite"], "in_place")
        self.assertIn("one operator already", " ".join(plan.words(report)))
        self.write()  # the prompts end at the caches, so nothing is left to edit
        with self.assertRaisesRegex(Refused, "one operator already.*--form " + BLOCK):
            plan_for(self.old)
        plan_for(self.old, [BLOCK]).write(self.new)
        self.assertIn("in the fast form already", plan_for(self.new).report()["why_not"])
        self.write("relu")  # named, but not to be written whole: that is the reason somebody can use, not only that there is nothing to edit
        with self.assertRaisesRegex(Refused, "time bias.* nothing that it could change"):
            plan_for(self.old, [BLOCK])

    def test_faults(self):
        for fault, reason in (("row", "wrong projection"), ("relu", "time bias"), ("abs", "time bias"),
                              ("sign", "minus the exponential"), ("count", "token-by-token"), ("mode", "token-by-token"),
                              ("mask", "two states"), ("overflow", "finite and negative")):
            with self.subTest(fault=fault):
                self.write(fault)
                with self.assertRaisesRegex(Refused, reason):
                    read(self.old).prove()

    def test_answers(self):
        self.write()
        plan_for(self.old, [BLOCK]).write(self.new)
        for line in Comparison(File(self.old), File(self.new), 1).run():
            self.assertTrue(line.passed, line)
        self.write("mode")
        with self.assertRaisesRegex(Refused, "token-by-token"):
            Comparison(File(self.old), File(self.new), 1).run()

    def test_a_flag_in_front_of_the_convolution(self):
        """The rows with the flag are read by the convolution alone, and the check of its state needs them."""
        self.write(kind=Flagged)
        for line in Comparison(File(self.old), File(self.old), 1).run():
            self.assertTrue(line.passed, line)

    def test_partial(self):
        base = float(np.float32(1e28))
        row = frequencies(base, 256)
        row[32:] = 0
        self.assertEqual(partial(row), (base, .25))
        row[3] = np.nextafter(row[3], np.float32(0))
        self.assertIsNone(partial(row))

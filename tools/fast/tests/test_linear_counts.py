"""Layers with linear attention in the spelling of Ternary-Bonsai-2 and MiniCPM-V-4.7: each becomes one operator, and a layer that is written in yet another way
stays as it is. A small random model, no download; about two minutes.

    python -m unittest tests.test_linear_counts        or        python tests/test_linear_counts.py"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import OP, TYPE, write_sections  # noqa: E402
from test_linear import HEADS, HIDDEN, KEY, VALUE, WIDTHS, SpelledOut, answer  # noqa: E402

from fast import gated_delta, inplace, linear, linear_counts, short_conv  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.inplace import NothingToEdit, find_decoder, plan_edits  # noqa: E402
from fast.old_graph import Model  # noqa: E402

EDIT = next(e for e in inplace.EDITS if e.name == "linear_counts")._replace(asked=False, runtime="")
TAPS, WIDTH = 4, HEADS * VALUE


class Counted(SpelledOut):
    """Two layers of linear attention as those files have them, and behind them a third one with a state of another kind."""

    def build(self, signature):
        for n in range(2):
            self.model.weights.setdefault(f"{n}.taps", np.random.default_rng(n).normal(0, 0.5, (1, TAPS, sum(WIDTHS))).astype("<f4"))
        super().build(signature)

    def count_tokens(self):
        g, t = self.g, self.t
        cast = lambda y, kind: g.add(OP.CAST, [y], g.shapes[y], kind, options="CastOptions", inDataType=g.sub.tensors[y].type, outDataType=kind)
        self.count = None
        if self.tokens:  # a token stands behind the one before it, and an empty place has the position 0
            at = g.reshape(self.positions, 1, t)
            prefix = self.how("prefix", 1)
            first_pos = g.slice(at, [0, t - prefix if prefix > 1 else 0], [1, prefix])
            shifted = g.add(OP.CONCATENATION, [first_pos, at], [1, t + prefix], TYPE.INT32, options="ConcatenationOptions", axis=1)
            before = g.slice(shifted, [0, 0], [1, t])
            first = g.tensor([1, t], TYPE.BOOL, data=(np.arange(t) < self.how("first", 1)).tobytes())
            real = g.add(OP.LOGICAL_OR, [g.add(OP.GREATER, [at, before], [1, t], TYPE.BOOL), first], [1, t], TYPE.BOOL)
            real = cast(g.reshape(real, t), TYPE.FLOAT32)
            self.count = g.reshape(cast(g.add(OP.SUM, [real, g.ints(0)], [], options="ReducerOptions"), TYPE.INT32), 1)

    def unknown_layer(self, x, state):
        g, t = self.g, self.t
        self.count_tokens()
        for n in range(2):
            x = g.plus(x, g.product(self.linear(g.norm(x, f"{n}.before", 1e-6), n), f"{n}.out"))
        new = g.plus(g.mul(state, g.floats(0.5, [])), g.slice(x, [0, t - 1, 0], [1, 1, self.s["hidden"]]))
        return g.plus(x, new), new

    def short_conv(self, x, n):
        g, t, width = self.g, self.t, sum(WIDTHS)
        weight = g.tensor([1, TAPS, width], name=f"{n}.taps", data=self.model.weights[f"{n}.taps"].tobytes())
        ins = [x, self.port(f"kv_cache_c_{n + 1}", [1, TAPS - 1, width]), weight, *([] if self.count is None else [self.count])]
        b = tiny_file._Graph(self.model, f"{short_conv.NAME}.impl_{len(self.model.schema.subgraphs)}")
        y, state, taps, *count = (b.input(g.shapes[i], g.sub.tensors[i].type) for i in ins)
        line, out = b.concat([state, y], 1), None
        for k in range(TAPS):
            part = b.mul(b.slice(line, [0, k, 0], [1, t, width]), b.slice(taps, [0, k, 0], [1, 1, width]))
            out = part if out is None else b.plus(out, part)
        out = b.mul(out, b.add(OP.LOGISTIC, [out], b.shapes[out]))
        if count:
            rows = b.add(OP.ADD, [count[0], b.ints(*range(TAPS - 1))], [TAPS - 1], TYPE.INT32, options="AddOptions")
            kept = b.add(OP.GATHER, [line, rows], [1, TAPS - 1, width], options="GatherOptions", axis=1)
        else:
            kept = b.slice(line, [0, t, 0], [1, TAPS - 1, width])
        b.sub.outputs = [out, kept]
        y = g.add(OP.STABLEHLO_COMPOSITE, ins, [1, t, width])
        op, new = g.sub.operators[-1], g.tensor([1, TAPS - 1, width])
        op.outputs.append(new)
        op.builtinOptions2Type, op.builtinOptions2 = tfl.BuiltinOptions2.StableHLOCompositeOptions, tfl.StableHLOCompositeOptionsT()
        op.builtinOptions2.name, op.builtinOptions2.decompositionSubgraphIndex = short_conv.NAME.encode(), b.number
        op.builtinOptions2.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({"conv_L_cache": TAPS, "is_gated": False, "use_silu": True})), "u1")
        self.outputs[f"kv_cache_c_{n + 1}"] = new
        return y

    def linear(self, x, n):
        g, t, w = self.g, self.t, self.model.weights
        one = lambda code, y: g.add(code, [y], g.shapes[y])
        conv = self.short_conv(g.product(x, f"{n}.conv"), n)
        alone = self.how("relu", "in a product") == "alone"
        turned = x if alone else g.reshape(g.mul(x, g.floats(w[f"{n}.before"], [1, 1, HIDDEN])), t, HIDDEN)
        z = g.product(turned, f"{n}.z")
        b = one(OP.LOGISTIC, self.small(x, f"{n}.b"))
        q, k, v = (g.reshape(g.slice(conv, [0, 0, sum(WIDTHS[:i])], [1, t, WIDTHS[i]]), 1, t, WIDTHS[i] // (VALUE if i == 2 else KEY), VALUE if i == 2 else KEY) for i in self.how("cuts", (0, 1, 2)))
        plain = self.small(x, f"{n}.a", g.floats(w[f"{n}.bias"], [HEADS]))
        if alone:
            above = one(OP.RELU, self.small(x, f"{n}.b") if self.how("a relu of b", False) else plain)
        else:
            above = self.small(x, self.how("another a", f"{n}.a"), g.floats(w[f"{n}.bias"], [HEADS]))
            g.sub.operators[-1].builtinOptions.fusedActivationFunction = self.how("activation", tfl.ActivationFunctionType.RELU)
        a = g.plus(above, one(OP.LOG, g.plus(one(OP.EXP, g.mul(one(OP.ABS, plain), g.floats(self.how("minus", -1), []))), g.floats(self.how("one", 1), []))))
        a = g.mul(a, g.floats(w[f"{n}.rate"] * np.float32(self.how("times", 1)), [1, 1, HEADS]))
        q, k = g.norm(q, f"{n}.q_gain", self.how("q_eps", 1e-6) / KEY), g.norm(k, f"{n}.k_gain", 1e-6 / KEY)
        q, k, v = (self.heads_first(y, 0, 2, 1, 3) for y in (q, k, v))
        b, a = self.heads_first(b, 0, 2, 1), self.heads_first(a, 0, 2, 1)
        ins = [q, k, v, b, a, self.port(f"kv_cache_r_{n + 1}", [1, HEADS, KEY, VALUE]), *([] if self.count is None else [self.count])]
        y = g.add(OP.CUSTOM, ins, [1, HEADS, t, VALUE])
        op, state = g.sub.operators[-1], g.tensor([1, HEADS, KEY, VALUE])
        op.outputs.append(state)
        op.customOptions = np.frombuffer(bytes(flexbuffers.Dumps({"mode": self.how("mode", 0), "state_dtype": "float32"})), "u1")
        next(c for c in self.model.schema.operatorCodes if c.builtinCode == OP.CUSTOM).customCode = b"gated_delta_update"
        self.outputs[f"kv_cache_r_{n + 1}"] = state
        y, z = self.heads_first(y, 0, 2, 1, 3), g.reshape(z, 1, t, HEADS, VALUE)
        y = g.norm(y, f"{n}.gain", 1e-6)
        if self.how("read_twice", False) and n == 0:
            self.outputs["kv_cache_x_0"] = y
        return g.reshape(g.mul(y, g.mul(z, one(OP.LOGISTIC, z))), 1, t, WIDTH)


FORMS = {"Ternary-Bonsai-2": {}, "MiniCPM-V-4.7": {"relu": "alone", "mixed": True}}  # b and a in 32-bit floats and z in 4 bits, behind the same vector
OTHERS = {  # what the kernels would not compute, or do not take
    "q and k exchanged": {"cuts": (1, 0, 2)},
    "another scale for q": {"q_gain": 1 / 64},
    "another scale for k": {"k_gain": 1.0},
    "two numbers under the roots": {"q_eps": 1e-5},
    "log(2 + exp(a))": {"one": 2},
    "log(1 + exp(-2|a|))": {"minus": -2},
    "a state that grows": {"times": -1},
    "a first place that counts twice": {"first": 2},
    "two positions before the prompt": {"prefix": 2},
    "a product without a RELU": {"activation": tfl.ActivationFunctionType.NONE},
    "another product with a RELU": {"another a": "0.b"},
    "a RELU of another product": {"relu": "alone", "a relu of b": True},
    "another way through the tokens": {"mode": 1},
    "a result that somebody else reads": {"read_twice": True},
}


def wrong_layer(**values):
    """A reader that hands on another number than it has read."""
    layer = linear_counts._Reader.layer

    def other(self, update):
        block = layer(self, update)
        return block._replace(layer=block.layer._replace(**{name: change(getattr(block.layer, name)) for name, change in values.items()}))

    return mock.patch.object(linear_counts._Reader, "layer", other)


def body_with(kind):
    """A writer that puts another operator into the body where the RELU should stand."""
    return mock.patch.object(linear_counts._Writer, "code", lambda self, name, real=linear_counts._Writer.code: real(self, kind if name == "RELU" else name))


def any_relu():
    """A finder that does not look whether the product with the RELU is the other one."""
    return mock.patch.object(linear_counts._Reader, "same_but_relu", lambda self, plain, above: True)


FAULTS = {  # an edit that is wrong, and what the proof has to say
    "another rate": (lambda: wrong_layer(rate=lambda x: tuple(1.001 * y for y in x)), "its body and its kernel disagree", {}),
    "another number under the roots": (lambda: wrong_layer(eps=lambda x: 10 * x), "its body and its kernel disagree", {}),
    "another number under the last root": (lambda: wrong_layer(norm_eps=lambda x: 1e4 * x), "its body and its kernel disagree", {}),
    "an ABS for the RELU": (lambda: body_with("ABS"), "ABS|FULLY_CONNECTED", {}),
    "a RELU behind another product": (any_relu, "the RELU in its body does not stand behind the product", {"another a": "0.b"}),
}


class LayersThatCount(unittest.TestCase):
    def test_accounted(self):
        from fast import accounted

        for form, spelling in FORMS.items():
            with self.subTest(form):
                source = Container(self.file(form, spelling))
                decoder = find_decoder(source)
                model = Model(source.source, decoder.begin, lambda group: source.weights_of(decoder.model_type))
                model.counted = {name: linear_counts.layers(model.signature(name)) for name in model.signature_names}
                accounted.check(model)

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)

    def file(self, name, other):
        path = Path(self.folder.name) / f"{abs(hash((name, str(other))))}.litertlm"
        if not path.exists():
            with mock.patch.object(tiny_file, "_Decoder", Counted), mock.patch.object(Counted, "other", other):
                tiny_file.write_tiny_file(path, hidden=HIDDEN, cache=512, prompts=(16, 4))
        return path

    def edited(self, form):
        old = self.file(form, FORMS[form])
        plan = plan_edits(Container(old), (EDIT.form,))
        new = old.with_suffix(".new.litertlm")
        write_sections(new, plan.sections, plan.container.system)
        self.assertTrue(plan.check(new)["passed"])
        return plan, old, new

    def test_named_or_not(self):
        plan, old, new = self.edited("MiniCPM-V-4.7")
        for edits in plan.edits, plan_edits(Container(old)).edits:  # the ledger has this form as a default
            self.assertIn(EDIT.name, [edit["name"] for edit in edits])
        self.assertTrue(inplace.plan_of_pair(old, new).check(new)["passed"])

    def test_the_file(self):
        for form in FORMS:
            with self.subTest(form):
                self.the_file(form)

    def the_file(self, form):
        _, old, new = self.edited(form)
        before, after = (Model(Container(p).source, find_decoder(Container(p)).begin) for p in (old, new))
        for name in after.signature_names:
            call, was = after.signature(name), before.signature(name)
            kinds = [o.kind for o in call.graph.operators]
            self.assertEqual((kinds.count(linear.NAME), kinds.count(linear.UPDATE), kinds.count(short_conv.NAME)), (2, 0, 2), name)
            tokens = call.inputs["input_pos"].shape[0]
            for conv, block in zip(*([o for o in call.graph.operators if o.kind == kind] for kind in (short_conv.NAME, linear.NAME))):
                self.assertIs(block.inputs[0], conv.outputs[0])
                self.assertEqual({k: round(v, 12) for k, v in block.attributes.items()}, {"eps": 1e-6, "mode": 0, "norm_eps": 1e-6})
                shapes = [(1, tokens, sum(WIDTHS)), (1, tokens, WIDTH + 2 * HEADS), (HEADS,), (HEADS,), (VALUE,), (1, HEADS, KEY, VALUE), (1, tokens, 1)]
                self.assertEqual([x.shape for x in block.inputs], shapes if tokens > 1 else shapes[:-1])
                self.assertEqual([x.shape for x in block.outputs], [(1, tokens, WIDTH), (1, HEADS, KEY, VALUE)])
            self.assertLess(len(kinds), len(was.graph.operators) - 2 * 20, name)

    def test_others_stay(self):
        for name, other in OTHERS.items():
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaises(NothingToEdit):
                plan_edits(Container(self.file(name, other)))

    def test_the_proof(self):
        for name, (fault, says, other) in FAULTS.items():
            gated_delta.KNOWN.clear(), short_conv.KNOWN.clear()
            old = self.file("Ternary-Bonsai-2", other)
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), fault(), self.assertRaisesRegex(Refused, says):
                plan_edits(Container(old)).sections

    def test_same_bytes_every_time(self):
        for form in FORMS:
            a, b = (self.edited(form)[2].read_bytes() for _ in range(2))
            self.assertEqual(a, b)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_same_answers(self):
        """The released runtime on a CPU: the same tokens, and the same bits in the score of every token."""
        for form in FORMS:
            with self.subTest(form):
                _, old, new = self.edited(form)
                a, b = answer(old), answer(new)
                self.assertEqual(a, b)
                self.assertGreater(len(a[1]), 20)


if __name__ == "__main__":
    unittest.main()

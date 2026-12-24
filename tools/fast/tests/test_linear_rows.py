"""Layers with linear attention in the spelling of OvisOCR3: each becomes one operator, and the convolution in front of it takes the SiLU in. A layer that
is written in yet another way stays as it is. A small random model, no download; about two minutes.

    python -m unittest tests.test_linear_rows        or        python tests/test_linear_rows.py"""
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

from fast import gated_delta, inplace, linear, linear_rows, short_conv  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.inplace import NothingToEdit, find_decoder, plan_edits  # noqa: E402
from fast.old_graph import Model  # noqa: E402

EDIT = next(e for e in inplace.EDITS if e.name == "linear_rows")._replace(asked=False, runtime="")
TAPS, WIDTH = 4, HEADS * VALUE


class InRows(SpelledOut):
    """Two layers of linear attention as that file has them, and behind them a third one with a state of another kind."""

    def build(self, signature):
        for n in range(2):
            self.model.weights.setdefault(f"{n}.taps", np.random.default_rng(n).normal(0, 0.5, (1, TAPS, sum(WIDTHS))).astype("<f4"))
        super().build(signature)

    def unknown_layer(self, x, state):
        g, t = self.g, self.t
        self.real = self.low = self.count = None
        cast = lambda y, kind: g.add(OP.CAST, [y], g.shapes[y], kind, options="CastOptions", inDataType=g.sub.tensors[y].type, outDataType=kind)
        if self.tokens:  # a place with a token stands behind the one before it, and an empty one has the position 0
            at = g.reshape(self.positions, 1, t)
            grows = g.add(OP.GREATER, [g.slice(at, [0, 1], [1, t - 1]), g.slice(at, [0, 0], [1, t - 1])], [1, t - 1], TYPE.BOOL)
            real = g.concat([g.floats(self.how("first", 1), [1, 1]), cast(grows, TYPE.FLOAT32)], 1)
            self.count = g.reshape(cast(g.add(OP.SUM, [real, g.ints(1)], [1], options="ReducerOptions"), TYPE.INT32), 1)
            self.real = g.reshape(real, 1, t, 1)
            self.low = g.mul(g.add(OP.SUB, [g.floats(1, []), self.real], [1, t, 1], options="SubOptions"), g.floats(self.how("low", -30), []))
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
        op.builtinOptions2.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({"conv_L_cache": TAPS, "is_gated": False, "use_silu": self.how("silu", False)})), "u1")
        self.outputs[f"kv_cache_c_{n + 1}"] = new
        return y

    def linear(self, x, n):
        g, t, w, real = self.g, self.t, self.model.weights, self.real
        one = lambda code, y: g.add(code, [y], g.shapes[y])
        masked = lambda y: y if real is None else g.mul(y, real)
        x = masked(x)
        conv, parts = self.short_conv(g.product(x, f"{n}.conv"), n), []
        for i in self.how("cuts", (0, 1, 2)):
            y = g.slice(conv, [0, 0, sum(WIDTHS[:i])], [1, t, WIDTHS[i]])
            parts.append(masked(g.mul(y, one(OP.LOGISTIC, y))))
        q, k, v = g.reshape(parts[0], 1, t, 1, KEY), g.reshape(parts[1], 1, t, 1, KEY), parts[2]

        def divided(y, kind, axis, eps):
            size = g.shapes[y][:axis]
            root = g.plus(g.add(kind, [g.mul(y, y), g.ints(axis)], size, options="ReducerOptions"), g.floats(eps, []))
            return g.mul(y, one(OP.RSQRT, g.reshape(root, *size, 1)))

        q, k = divided(q, OP.SUM, 3, self.how("q_eps", 1e-6)), divided(k, OP.SUM, 3, 1e-6)
        q = g.mul(q, g.floats(self.how("q_gain", KEY**-0.5), []))
        front = lambda y, heads, size: g.reshape(y, 1, heads, 1, size) if t == 1 else g.reshape(g.transpose(g.reshape(y, t, heads, size), 1, 0, 2), 1, heads, t, size)
        b = one(OP.LOGISTIC, self.product_of_floats(x, f"{n}.b"))
        if real is None:
            a = self.product_of_floats(x, f"{n}.a", g.floats(w[f"{n}.bias"], [HEADS]))
        else:
            a = g.plus(g.plus(masked(self.product_of_floats(x, f"{n}.a")), self.low), g.floats(w[f"{n}.bias"], [1, 1, HEADS]))
        soft = one(OP.LOG, g.plus(one(OP.EXP, a), g.floats(self.how("one", 1), [])))
        large = g.add(OP.GREATER, [a, g.floats(self.how("limit", 20), [])], g.shapes[a], TYPE.BOOL)
        a = g.mul(g.add(OP.SELECT, [large, a, soft], g.shapes[a]), g.floats(w[f"{n}.rate"] * np.float32(self.how("times", 1)), [1, 1, HEADS]))
        gates = lambda y: g.reshape(y, 1, HEADS, 1) if t == 1 else g.reshape(g.transpose(g.reshape(y, t, HEADS), 1, 0), 1, HEADS, t)
        ins = [front(q, 1, KEY), front(k, 1, KEY), front(v, HEADS, VALUE), gates(b), gates(a), self.port(f"kv_cache_r_{n + 1}", [1, HEADS, KEY, VALUE])]
        y = g.add(OP.CUSTOM, ins, [1, HEADS, t, VALUE])
        op, state = g.sub.operators[-1], g.tensor([1, HEADS, KEY, VALUE])
        op.outputs.append(state)
        op.customOptions = np.frombuffer(bytes(flexbuffers.Dumps({"mode": self.how("mode", 0), "state_dtype": "float32"})), "u1")
        next(c for c in self.model.schema.operatorCodes if c.builtinCode == OP.CUSTOM).customCode = b"gated_delta_update"
        self.outputs[f"kv_cache_r_{n + 1}"] = state
        y = g.reshape(y if t == 1 else g.transpose(y, 0, 2, 1, 3), t * HEADS, VALUE)
        z = g.reshape(g.product(x, f"{n}.z"), t * HEADS, VALUE)
        y = g.mul(divided(y, OP.MEAN, 1, 1e-6), g.floats(w[f"{n}.gain"], [1, VALUE]))
        if self.how("read_twice", False) and n == 0:
            self.outputs["kv_cache_x_0"] = y
        return g.reshape(g.mul(y, g.mul(z, one(OP.LOGISTIC, z))), t, WIDTH)


OTHERS = {  # what the kernels would not compute, or do not take
    "q and k exchanged": {"cuts": (1, 0, 2)},
    "another scale for q": {"q_gain": 1 / 16},
    "two numbers under the roots": {"q_eps": 1e-5},
    "a limit that counts": {"limit": 5},
    "log(2 + exp(a))": {"one": 2},
    "a state that grows": {"times": -1},
    "empty places that fade": {"low": -3},
    "a first place that counts twice": {"first": 2},
    "a SiLU that is there already": {"silu": True},
    "another way through the tokens": {"mode": 1},
    "a result that somebody else reads": {"read_twice": True},
}


def wrong_attribute(name, value):
    """A writer whose composites say something else than their bodies do."""
    return mock.patch.object(linear_rows, "encoded", lambda a, real=linear_rows.encoded: real(a | {name: value} if name in a else a))


def wrong_layer(**values):
    """A reader that hands on another number than it has read."""
    layer = linear_rows._Reader.layer

    def other(self, update):
        silu, block = layer(self, update)
        return silu, block._replace(layer=block.layer._replace(**{name: change(getattr(block.layer, name)) for name, change in values.items()}))

    return mock.patch.object(linear_rows._Reader, "layer", other)


FAULTS = {  # an edit that is wrong, and what the proof has to say
    "a convolution that does not say that it has a SiLU": (lambda: wrong_attribute("use_silu", False), "its body and its kernel disagree about the result"),
    "another number under the roots": (lambda: wrong_attribute("eps", 1e-4), "its body and its kernel disagree"),
    "another number under the last root": (lambda: wrong_attribute("norm_eps", 1e-2), "its body and its kernel disagree"),
    "no dt_bias": (lambda: wrong_layer(dt_bias=lambda x: (0.0,) * len(x)), "its body and its kernel disagree"),
    "another rate": (lambda: wrong_layer(rate=lambda x: tuple(1.001 * y for y in x)), "its body and its kernel disagree"),
    "another gain": (lambda: wrong_layer(weight=lambda x: x[::-1]), "its body and its kernel disagree"),
    "no mask": (lambda: wrong_layer(mask=lambda x: -1), "reads something else"),
}


class LayersInRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)

    def file(self, name, other):
        path = Path(self.folder.name) / f"{name.replace(' ', '_')}.litertlm"
        if not path.exists():
            with mock.patch.object(tiny_file, "_Decoder", InRows), mock.patch.object(InRows, "other", other):
                tiny_file.write_tiny_file(path, hidden=HIDDEN, cache=512, prompts=(16, 4))
        return path

    def edited(self):
        old = self.file("as in the public file", {})
        plan = plan_edits(Container(old), (EDIT.form,))
        new = old.with_suffix(".new.litertlm")
        write_sections(new, plan.sections, plan.container.system)
        self.assertTrue(plan.check(new)["passed"])
        return plan, old, new

    def test_named_or_not(self):
        plan, old, new = self.edited()
        for edits in plan.edits, plan_edits(Container(old)).edits:  # the ledger has this form as a default
            self.assertIn(EDIT.name, [edit["name"] for edit in edits])
        self.assertTrue(inplace.plan_of_pair(old, new).check(new)["passed"])

    def test_the_file(self):
        _, old, new = self.edited()
        before, after = (Model(Container(p).source, find_decoder(Container(p)).begin) for p in (old, new))
        for name in after.signature_names:
            call, was = after.signature(name), before.signature(name)
            kinds = [o.kind for o in call.graph.operators]
            self.assertEqual((kinds.count(linear.NAME), kinds.count(linear.UPDATE), kinds.count(short_conv.NAME)), (2, 0, 2), name)
            tokens = call.inputs["input_pos"].shape[0]
            for conv, block in zip(*([o for o in call.graph.operators if o.kind == kind] for kind in (short_conv.NAME, linear.NAME))):
                self.assertEqual(conv.attributes, {"conv_L_cache": TAPS, "is_gated": False, "use_silu": True})
                self.assertIs(block.inputs[0], conv.outputs[0])
                self.assertEqual({k: round(v, 12) for k, v in block.attributes.items()}, {"eps": 1e-6, "mode": 0, "norm_eps": 1e-6})
                shapes = [(1, tokens, sum(WIDTHS)), (1, tokens, WIDTH + 2 * HEADS), (HEADS,), (HEADS,), (VALUE,), (1, HEADS, KEY, VALUE), (1, tokens, 1)]
                self.assertEqual([x.shape for x in block.inputs], shapes if tokens > 1 else shapes[:-1])
                self.assertEqual([x.shape for x in block.outputs], [(1, tokens, WIDTH), (1, HEADS, KEY, VALUE)])
                self.assertEqual(bool(block.inputs[3].values().any()), tokens > 1)  # dt_bias, which stands in the product where there is one token
            # of a layer 47 operators go with one token and 59 with more, and 6 come: the convolution, the product, the row, the block, a RESHAPE
            self.assertLess(len(kinds), len(was.graph.operators) - 2 * 40, name)

    def test_others_stay(self):
        for name, other in OTHERS.items():
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaises(NothingToEdit):
                plan_edits(Container(self.file(name, other)))

    def test_the_proof(self):
        old = self.file("as in the public file", {})
        for name, (fault, says) in FAULTS.items():
            gated_delta.KNOWN.clear(), short_conv.KNOWN.clear()
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), fault(), self.assertRaisesRegex(Refused, says):
                plan_edits(Container(old)).sections

    def test_same_bytes_every_time(self):
        a, b = (self.edited()[2].read_bytes() for _ in range(2))
        self.assertEqual(a, b)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_same_answers(self):
        """The released runtime on a CPU: the same tokens, and the same bits in the score of every token."""
        _, old, new = self.edited()
        a, b = answer(old), answer(new)
        self.assertEqual(a, b)
        self.assertGreater(len(a[1]), 20)


if __name__ == "__main__":
    unittest.main()

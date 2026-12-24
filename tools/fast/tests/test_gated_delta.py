"""A layer of linear attention as one composite: the check knows a body that computes what the kernels do from one that does not.
Two spellings of the layer that public files have; every change of one operator, one constant or one attribute is refused.
No download; a few seconds.

    python -m unittest tests.test_gated_delta        or        python tests/test_gated_delta.py"""
import contextlib
import sys
import unittest
from pathlib import Path

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402

from fast import gated_delta  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.folded import Folded  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.regraph import Pieces  # noqa: E402

OP, KEY = tfl.BuiltinOperator, 128
EPS = float(np.float32(1e-6))


class Body:
    """The operators of the layer. `wrong` names the one thing that is not as it should be."""

    def __init__(self, tokens, short, keys=2, heads=4, value=16, wrong=""):
        self.t, self.short, self.keys, self.heads, self.value, self.wrong = tokens, short, keys, heads, value, wrong
        self.model = tiny_file._Model({"q": np.full(KEY, 1 / KEY, "<f4"), "k": np.full(KEY, KEY**-0.5, "<f4")})
        random = np.random.default_rng(1)
        self.a_log, self.dt_bias, self.gain = (random.uniform(-2, 1, n).astype("<f4") for n in (heads, heads, value))
        self.minus_a = -np.exp(self.a_log)
        self.model.weights["y"] = self.gain
        if wrong == "one gain of q":
            self.model.weights["q"][5] *= 1.001
        if wrong == "one constant":
            self.minus_a[1] *= np.float32(1.0001)
        self.g = tiny_file._Graph(self.model, "layer")
        self.build()

    def build(self):
        g, t, h, n, v = self.g, self.t, self.heads, self.keys * KEY, self.heads * self.value
        joined, zba = g.input([1, t, 2 * n + v]), g.input([1, t, v + 2 * h])
        a_log, dt_bias, gain = g.input([h]), g.input([h]), g.input([self.value])
        state, mask = g.input([1, h, KEY, self.value]), g.input([1, t, 1])
        q, k, value = (g.slice(joined, [0, 0, at], [1, t, size]) for at, size in self.swap("q and k", (0, n), (n, n), (2 * n, v)))
        z, b, a = (g.slice(zba, [0, 0, at], [1, t, size]) for at, size in self.swap("b and a", (v, h), (v + h, h), first=(0, v)))
        q, k, value = (g.reshape(x, 1, t, count, width) for x, count, width in ((q, self.keys, KEY), (k, self.keys, KEY), (value, h, self.value)))
        take, forget = g.add(OP.LOGISTIC, [b], [1, t, h]), self.softplus(a if self.short else g.plus(a, dt_bias))
        if self.wrong == "one operator left out":
            forget = a
        forget = g.mul(forget, g.floats(self.minus_a, [1, 1, h]))
        take, forget = (g.mul(x, mask) for x in (take, forget)) if self.wrong != "no mask" else (take, forget)
        q = g.mul(q, g.reshape(mask, 1, t, 1, 1))
        small = 1e-6 if self.wrong == "the small number of q" else EPS / KEY
        q, k = g.norm(q, "q", small), g.norm(k, "k", EPS / KEY)
        if t == 1:
            turn = lambda x, count, *width: g.reshape(x, 1, count, 1, *width)
        else:
            turn = lambda x, count, *width: g.transpose(x, 0, 2, 1, *([3] if width else []))
        inputs = [turn(q, self.keys, KEY), turn(k, self.keys, KEY), turn(value, h, self.value), turn(take, h), turn(forget, h), state]
        y = g.add(OP.CUSTOM, inputs, [1, h, t, self.value])
        new = g.tensor([1, h, KEY, self.value])
        g.sub.operators[-1].outputs.append(new)
        next(c for c in self.model.schema.operatorCodes if c.builtinCode == OP.CUSTOM).customCode = b"gated_delta_update"
        y = g.reshape(y, 1, t, h, self.value) if t == 1 else g.transpose(y, 0, 2, 1, 3)
        z = g.reshape(z, 1, t, h, self.value)
        y = g.norm(y, "y", EPS)
        gate = g.add(OP.LOGISTIC, [z], g.shapes[z])
        y = g.reshape(g.mul(y, gate if self.wrong == "another gate" else g.mul(z, gate)), 1, t, v)
        g.sub.outputs = [y, new]

    def swap(self, name, a, b, *more, first=None):
        pair = [b, a] if self.wrong == name else [a, b]
        return ([first] if first else []) + pair + list(more)

    def softplus(self, x):
        g, size = self.g, self.g.shapes[x]
        if self.short:  # log(exp(min(x, 50)) + 1)
            return g.add(OP.LOG, [g.plus(g.add(OP.EXP, [g.add(OP.MINIMUM, [x, g.floats(50, [])], size)], size), g.floats(1, []))], size)
        far = g.mul(g.add(OP.ABS, [x], size), g.floats(-1, []))
        return g.plus(g.add(OP.RELU, [x], size), g.add(OP.LOG, [g.plus(g.add(OP.EXP, [far], size), g.floats(1, []))], size))

    def folded(self, **changed):
        data = self.model.serialize()
        graph = Model(Pieces([data])).graph(self.g.number)
        bias = np.zeros(self.heads, "<f4") if self.short else self.dt_bias
        constants = [None, None, self.a_log, bias, self.gain, None, None]
        return Folded(**({"name": gated_delta.NAME, "attributes": {"eps": EPS, "norm_eps": EPS, "mode": 0}, "constants": constants,
                          "added": lambda k: None, "truth": lambda k: k == 6, "unread": [2, 3, 4], "body": graph,
                          "options": [bytes(flexbuffers.Dumps(gated_delta.PLAIN))]} | changed))  # fmt: skip


class GatedDelta(unittest.TestCase):
    def test_right(self):
        for short in (True, False):
            for tokens in (1, 5):
                for keys, heads, value in ((2, 4, 16), (3, 3, 32)):
                    with self.subTest(short=short, tokens=tokens, heads=heads):
                        gated_delta.check(Body(tokens, short, keys, heads, value).folded())

    def test_wrong_body(self):
        for wrong in ("q and k", "b and a", "one gain of q", "one constant", "one operator left out", "no mask", "the small number of q", "another gate"):
            for tokens in (1, 5):
                if (wrong, tokens) != ("no mask", 1):  # one token is always a real one
                    with self.subTest(wrong, tokens=tokens), self.assertRaisesRegex(Refused, "disagree"):
                        gated_delta.check(Body(tokens, True, wrong=wrong).folded())

    def test_wrong_inputs(self):
        body = Body(5, True)
        right = body.folded()

        def constant(at, change):
            new = list(right.constants)
            new[at] = change(new[at].copy())
            return {"constants": new}

        one = np.array([1, 0, 0, 0], "<f4")
        for name, changed in {
            "one a_log": constant(2, lambda x: x + one * np.float32(1e-3)),
            "a_log and dt_bias": {"constants": [right.constants[i] for i in (0, 1, 3, 2, 4, 5, 6)]},
            "dt_bias twice": constant(3, lambda x: x + body.dt_bias),
            "one gain": constant(4, lambda x: x * np.float32(1.001)),
            "eps": {"attributes": right.attributes | {"eps": 1e-5}},
            "norm_eps": {"attributes": right.attributes | {"norm_eps": 1e-5}},
        }.items():
            with self.subTest(name), self.assertRaisesRegex(Refused, "disagree"):
                gated_delta.check(right._replace(**changed))

    def test_beyond_the_limit(self):
        """What the product in front adds is a part of the decay. The body goes to 50 and no further, the kernel has no limit."""
        for bias, right in (24, True), (26, False):
            added = np.concatenate([np.zeros(64 + 4), np.full(4, bias)]).astype("<f4")  # z, b, a
            folded = Body(5, True).folded(added=lambda k: added if k == 1 else None)
            with self.subTest(bias), contextlib.nullcontext() if right else self.assertRaisesRegex(Refused, "disagree"):
                gated_delta.check(folded)

    def test_what_the_parser_ignores(self):
        right = Body(1, True).folded()
        for changed in ({"attributes": {"epsilon": EPS, "norm_eps": EPS, "mode": 0}}, {"attributes": right.attributes | {"output_gate_type": "sigmoid"}},
                        {"attributes": right.attributes | {"mode": 1}}, {"unread": [2, 3, 6]}, {"constants": [None] * 7}, {"truth": lambda k: False},
                        {"options": [bytes(flexbuffers.Dumps({"mode": 1}))]}, {"options": [bytes(flexbuffers.Dumps({"state_dtype": "float16"}))]}):  # fmt: skip
            with self.subTest(changed), self.assertRaisesRegex(Refused, "would not compute"):
                gated_delta.check(right._replace(**changed))

    def test_sizes(self):
        sizes = [[1, 5, 576], [1, 5, 72], [4], [4], [16], [1, 4, 128, 16], [1, 5, 1]]
        outs = [[1, 5, 64], [1, 4, 128, 16]]
        self.assertEqual(gated_delta.sizes(sizes, outs), (2, 4))
        for at, size in ((0, [1, 5, 640]), (1, [1, 5, 73]), (2, [1, 1, 4]), (3, [1, 4]), (4, [1, 16]), (5, [1, 4, 64, 16]), (5, [1, 4, 128, 24]), (6, [5]), (6, [1, 1, 5, 1])):
            with self.subTest(at=at, size=size), self.assertRaisesRegex(Refused, "would not compute"):
                gated_delta.sizes(sizes[:at] + [size] + sizes[at + 1 :], outs)


if __name__ == "__main__":
    unittest.main()

"""Damaged files of the edit in linear.py: every change of one link, one number or one name is refused, wherever it stands. The damage is
done to the finished tables, after the edit. No download; the whole takes about three minutes.

    python -m unittest tests.test_linear_wrong        or        python tests/test_linear_wrong.py"""
import copy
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
from test_inplace import OP  # noqa: E402
from test_linear import EDIT, HEADS, HIDDEN, VALUE, SpelledOut  # noqa: E402

from fast import inplace, linear  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402

COPIED = "The new graph is not the old one"  # the comparison with the old operators sees it
KERNEL = "A kernel for odml.gated_delta_block would not compute"  # only the definition of the kernel does: no operator of the body shows it
CONV, JOINED, A_LOG, DT_BIAS, WEIGHT, STATE, MASK = range(7)


class Tables:
    """The tables of one graph behind the edit."""

    def __init__(self, model, name):
        self.model = model
        self.g = next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey == name)
        self.blocks = [op for op in self.g.operators if op.builtinOptions2 is not None and getattr(op.builtinOptions2, "name", b"") == linear.NAME.encode()]
        self.bodies = [model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex] for op in self.blocks]

    def kind(self, op):
        return self.model.operatorCodes[op.opcodeIndex].builtinCode

    def body_operator(self, kind, n=0, layer=1):
        return [op for op in self.bodies[layer].operators if self.kind(op) == kind][n]

    def change(self, graph, tensor, function):
        """Gives a constant other numbers, for this tensor alone."""
        t = graph.tensors[tensor]
        b = copy.copy(self.model.buffers[t.buffer])
        b.data = np.frombuffer(function(np.asarray(b.data, "u1").view("<i4" if t.type == 2 else "<f4").copy()).tobytes(), "u1")
        self.model.buffers.append(b)
        t.buffer = len(self.model.buffers) - 1

    def exchange(self, at, side="inputs"):
        a, b = (getattr(op, side) for op in self.blocks)
        a[at], b[at] = b[at], a[at]

    def attributes(self, layer=1, **values):
        options = self.blocks[layer].builtinOptions2
        have = flexbuffers.Loads(np.asarray(options.compositeAttributes, "u1").tobytes()) | values
        options.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({k: v for k, v in have.items() if v is not None})), "u1")


def one_scale(t):
    q = next(x for x in t.g.tensors if x.name == b"linear_0.matrix").quantization
    q.scale = q.scale.copy()
    q.scale[HEADS * VALUE] *= np.float32(1.01)  # the first row of b


def b_and_a_exchanged(t):
    """The body takes a for b and b for a: both have the same size."""
    b, a = (t.body_operator(OP.SLICE, n) for n in (1, 2))
    b.inputs[1], a.inputs[1] = a.inputs[1], b.inputs[1]


def one_operator_left_out(t):
    body, limit = t.bodies[1], t.body_operator(OP.MINIMUM)
    next(op for op in body.operators if limit.outputs[0] in op.inputs).inputs[0] = limit.inputs[0]
    body.operators.remove(limit)


def another_order(t):
    ops = t.bodies[1].operators
    i = next(i for i, op in enumerate(ops) if t.kind(op) == OP.LOGISTIC)
    ops[i], ops[i + 1] = ops[i + 1], ops[i]


def state_in_and_out(t):
    t.exchange(STATE)
    t.exchange(1, "outputs")


def a_log_for_dt_bias(t):
    ins = t.blocks[1].inputs
    ins[A_LOG], ins[DT_BIAS] = ins[DT_BIAS], ins[A_LOG]


def one_body_for_both(t):
    t.blocks[1].builtinOptions2.decompositionSubgraphIndex = t.blocks[0].builtinOptions2.decompositionSubgraphIndex


def another_way_through_the_tokens(t):
    t.body_operator(OP.CUSTOM).customOptions = np.frombuffer(bytes(flexbuffers.Dumps({"mode": 1, "state_dtype": "float32"})), "u1")


def constant_of_the_graph(at, function):
    return lambda t: t.change(t.g, int(t.blocks[1].inputs[at]), function)


def constant_of_the_body(kind, at, function, n=0):
    return lambda t: t.change(t.bodies[1], int(t.body_operator(kind, n).inputs[at]), function)


one_more = np.array([1] + [0] * (HEADS - 1), "<f4")
WRONG = {
    "one scale": (one_scale, COPIED),
    "b and a exchanged": (b_and_a_exchanged, COPIED),
    "z cut elsewhere": (constant_of_the_body(OP.SLICE, 1, lambda x: x + [0, 0, 1]), COPIED),
    "k in place of q": (constant_of_the_body(OP.SLICE, 1, lambda x: x + [0, 0, 128], n=3), COPIED),
    "one operator left out": (one_operator_left_out, COPIED),
    "two operators in another order": (another_order, COPIED),
    "another way through the tokens": (another_way_through_the_tokens, COPIED),
    "the other layer's vector": (lambda t: t.exchange(CONV), COPIED),
    "the other layer's z, b and a": (lambda t: t.exchange(JOINED), COPIED),
    "the other layer's weight": (lambda t: t.exchange(WEIGHT), COPIED),
    "the other layer's state": (lambda t: t.exchange(STATE), COPIED),
    "the other layer's new state": (lambda t: t.exchange(1, "outputs"), COPIED),
    "the other layer's state, in and out": (state_in_and_out, COPIED),
    "the other layer's body": (one_body_for_both, COPIED),
    "one number of the rate": (constant_of_the_body(OP.MUL, 1, lambda x: x * np.float32(1 + 1e-6)), COPIED),
    "one number of the bias": (lambda t: t.change(t.g, next(i for i, x in enumerate(t.g.tensors) if x.name == b"linear_1.bias"), lambda x: x * np.float32(1 + 1e-6)), COPIED),
    "the other layer's a_log": (lambda t: t.exchange(A_LOG), KERNEL),
    "a_log for dt_bias": (a_log_for_dt_bias, KERNEL),
    "one number of a_log": (constant_of_the_graph(A_LOG, lambda x: x + one_more * np.float32(1e-4)), KERNEL),
    "dt_bias once more": (constant_of_the_graph(DT_BIAS, lambda x: x + one_more), KERNEL),
    "another name for eps": (lambda t: t.attributes(eps=None, epsilon=1e-6), KERNEL),
    "another eps": (lambda t: t.attributes(eps=1e-5), KERNEL),
    "no norm_eps": (lambda t: t.attributes(norm_eps=None), KERNEL),
    "another gate": (lambda t: t.attributes(output_gate_type="sigmoid"), KERNEL),
    "without the mask": (lambda t: setattr(t.blocks[1], "inputs", t.blocks[1].inputs[:MASK]), COPIED),
}


class Damaged(unittest.TestCase):
    def test_all(self):
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "old.litertlm"
            with mock.patch.object(tiny_file, "_Decoder", SpelledOut):
                tiny_file.write_tiny_file(old, hidden=HIDDEN, cache=512, prompts=(16, 4))
            for name, (damage, why) in [("nothing", (lambda t: None, "")), *WRONG.items()]:
                for graph in (b"decode", b"prefill_16"):
                    with self.subTest(name, graph=graph.decode()):
                        self.one(old, graph, damage, why)

    def one(self, old, graph, damage, why):
        seen = []

        def change(model, claims):
            made = linear.change(model, claims)
            damage(Tables(model, graph))
            seen.append(graph)
            return made

        with mock.patch.object(inplace, "EDITS", [EDIT._replace(change=change)]):
            plan = inplace.plan_edits(Container(old))
            if why:
                with self.assertRaisesRegex(Refused, why):
                    plan.sections
            else:
                self.assertTrue(plan.sections)
        self.assertEqual(seen, [graph])


if __name__ == "__main__":
    unittest.main()

"""Corrupt the serialized graph, independently of the scheduler."""
import sys
import unittest
from copy import copy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast.errors import Refused
from fast.graph import Model
from fast.order_check import compare
from fast.order_file import read, serialize, transform


class ProofTests(unittest.TestCase):
    def setUp(self):
        m = Model()
        g = m.graph("decode")
        x, y = g.tensor([1, 4]), g.tensor([1, 4])
        a = g.cast(x)
        b = g.subtract(a, g.number(2))
        c = g.add(x, g.number(3))
        d = g.add(y, g.number(4))
        m.signature(g, {"x": x, "y": y}, {"x": c, "y": d, "score": b})
        self.raw = m.serialize()
        self.m = read(self.raw)
        self.sub = self.m.subgraphs[0]
        self.ops = self.sub.operators

    def reject(self):
        with self.assertRaises(Refused):
            compare(self.raw, serialize(self.m))

    def test_forward_read(self):
        self.ops[:2] = self.ops[1::-1]
        self.reject()

    def test_updates(self):
        self.ops[-2:] = self.ops[:-3:-1]
        self.reject()

    def test_two_updates_of_one_cache(self):
        m = Model()
        g = m.graph("decode")
        x = g.tensor([1, 4])
        a = g.update(x, g.number(1, [1, 1]), g.integers([0, 0]))
        b = g.update(x, g.number(2, [1, 1]), g.integers([0, 2]))
        m.signature(g, {"cache": x}, {"cache": g.add(a, b)})
        raw = m.serialize()
        altered = read(raw)
        ops = altered.subgraphs[0].operators
        ops[0], ops[1] = ops[1], ops[0]
        with self.assertRaisesRegex(Refused, "State operations"):
            compare(raw, serialize(altered))

    def test_changed_body(self):
        m = Model()
        g = m.graph("decode")
        x = g.tensor([1, 4])
        y, = g.composite("test", [x], [[1, 4]], {}, lambda h, v: [h.add(v, v)])
        m.signature(g, {"x": x}, {"out": y})
        raw = m.serialize()
        altered = read(raw)
        altered.subgraphs[1].operators[0].builtinOptions.fusedActivationFunction = 1
        with self.assertRaisesRegex(Refused, "calculation"):
            compare(raw, serialize(altered))

    def test_composite_named_add(self):
        m = Model()
        g = m.graph("decode")
        x, y = g.tensor([1, 4]), g.tensor([1, 4])
        a, b = g.softmax(x), g.softmax(y)
        z, = g.composite("ADD", [a, b], [[1, 4]], {}, lambda h, u, v: [h.subtract(u, v)])
        m.signature(g, {"x": x, "y": y}, {"out": z})
        raw = m.serialize()
        self.assertEqual(transform(raw)[0], raw)
        changed = read(raw)
        op = changed.subgraphs[0].operators[-1]
        op.inputs = op.inputs[::-1].copy()
        with self.assertRaisesRegex(Refused, "decode.*operator.*input 0"):
            compare(raw, serialize(changed))

    def test_diagnostics(self):
        self.ops[1].inputs = self.ops[1].inputs[::-1].copy()
        with self.assertRaisesRegex(Refused, "decode.*operator 1.*SUB.*input 0"):
            compare(self.raw, serialize(self.m))
        self.ops[1].inputs = self.ops[1].inputs[::-1].copy()
        constant = self.sub.tensors[self.ops[1].inputs[1]]
        constant.buffer = self.sub.tensors[self.ops[2].inputs[1]].buffer
        with self.assertRaisesRegex(Refused, "decode.*operator 1.*input 1.*buffer"):
            compare(self.raw, serialize(self.m))

    def test_subtraction(self):
        self.ops[1].inputs = self.ops[1].inputs[::-1].copy()
        self.reject()

    def test_late_state_read(self):
        op = copy(self.ops[0])
        op.outputs = np.array([len(self.sub.tensors)], '<i4')
        self.sub.tensors.append(copy(self.sub.tensors[2]))
        self.ops.append(op)
        self.reject()

    def test_constant(self):
        self.ops[1].inputs = self.ops[1].inputs.copy()
        self.ops[1].inputs[1] = self.ops[2].inputs[1]
        self.reject()

    def test_output(self):
        self.m.signatureDefs[0].outputs.pop()
        self.reject()

    def test_positive(self):
        self.assertEqual(len(compare(self.raw, serialize(self.m))), 3)

    def test_copy_and_serialize(self):
        from fast.graph import OP
        m = Model()
        g = m.graph("decode")
        x = g.tensor([1, 4])
        a = g.cast(g.softmax(x))
        m.signature(g, {"x": x}, {"score": g.multiply(a, g.each(OP.LOGISTIC, a))})
        raw = m.serialize()
        head, counts = transform(raw)
        self.assertEqual(counts["decode"], (3, 1))
        self.assertEqual(len(compare(raw, head)), 1)


if __name__ == "__main__":
    unittest.main()

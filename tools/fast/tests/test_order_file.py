"""Ordering at the boundary between the graph tables and their data."""
import io
import unittest
from contextlib import redirect_stdout

from fast.errors import Refused
from fast.graph import Model, OP
from fast.order_check import compare
from fast.order_file import read, serialize, transform


class OrderFile(unittest.TestCase):
    def graph(self, custom=False):
        m = Model()
        g = m.graph("decode")
        x, y = g.tensor([1, 4]), g.tensor([1, 4])
        if custom:
            a, b = (g.op(OP.CUSTOM, [t], [1, 4]) for t in (x, y))
            m.schema.operatorCodes[0].customCode = b"ADD"
        else:
            a, b = g.softmax(x), g.softmax(y)
        m.signature(g, {"x": x, "y": y}, {"out": g.subtract(a, b)})
        return read(m.serialize())

    def unchanged(self, obj, reason):
        raw = serialize(obj)
        with redirect_stdout(io.StringIO()) as log:
            self.assertEqual(transform(raw)[0], raw)
        self.assertIn(reason, log.getvalue())

    def test_unknown_custom(self):
        obj = self.graph(custom=True)
        self.unchanged(obj, "unknown")
        raw = serialize(obj)
        ops = obj.subgraphs[0].operators
        ops[0], ops[1] = ops[1], ops[0]
        with self.assertRaises(Refused):
            compare(raw, serialize(obj))

    def test_no_output(self):
        obj = self.graph()
        op = obj.subgraphs[0].operators[-1]
        op.outputs = []
        self.unchanged(obj, "no result")
        raw = serialize(obj)
        obj.subgraphs[0].operators.pop()
        with self.assertRaises(Refused):
            compare(raw, serialize(obj))

    def test_written_twice(self):
        obj = self.graph()
        obj.signatureDefs[0].outputs[0].name = b"x"
        ops = obj.subgraphs[0].operators
        ops[0].outputs = ops[-1].outputs
        self.unchanged(obj, "twice")

    def test_large_options(self):
        obj = self.graph(custom=True)
        op = obj.subgraphs[0].operators[0]
        op.largeCustomOptionsOffset, op.largeCustomOptionsSize = 2048, 8
        raw = serialize(obj).ljust(2048, b"\0") + b"12345678"
        with self.assertRaisesRegex(Refused, "options outside"):
            transform(raw)
        with self.assertRaisesRegex(Refused, "decode.*operator 0.*options outside"):
            compare(raw, raw[:-8])

    def test_gpu_contract(self):
        m = Model()
        g = m.graph("decode")
        x, y = g.tensor([1, 4]), g.tensor([1, 4])
        a = g.subtract(g.softmax(x), g.softmax(y))
        z, = g.composite("odml.no_kernel", [a], [[1, 4]], {}, lambda h, u: [h.softmax(u)])
        m.signature(g, {"x": x, "y": y}, {"out": z})
        with self.assertRaisesRegex(Refused, "GPU rule.*no_kernel"):
            transform(m.serialize())

    def test_identical_calculations(self):
        m = Model()
        g = m.graph("decode")
        x = g.tensor([1, 4])
        a = g.softmax(x)
        b = g.cast(a)
        c = g.multiply(b, g.each(OP.LOGISTIC, b))
        m.signature(g, {"x": x}, {"score": c, "same": g.cast(a)})
        result, counts = transform(m.serialize())
        self.assertEqual(counts["decode"], (5, 3))
        self.assertEqual(len(read(result).subgraphs[0].operators), 6)

    def test_two_forks_in_a_row(self):
        m = Model()
        g = m.graph("decode")
        x = g.tensor([1, 4])
        a = g.each(OP.ABS, x)
        b = g.each(OP.LOGISTIC, a)
        c = g.each(OP.ABS, a)
        d = g.multiply(g.each(OP.NEG, b), b)
        m.signature(g, {"x": x}, {"first": c, "last": d})
        result, counts = transform(m.serialize())
        self.assertEqual(counts["decode"], (4, 3))
        self.assertEqual(len(read(result).subgraphs[0].operators), 6)

    def test_trailing_buffer(self):
        from fast.graph import tfl
        m = Model()
        g = m.graph("decode")
        x = g.tensor([1, 4])
        a = g.cast(g.softmax(x))
        m.signature(g, {"x": x}, {"out": g.multiply(a, g.each(OP.LOGISTIC, a))})
        obj = read(m.serialize())
        buffer = tfl.BufferT()
        obj.buffers.append(buffer)
        buffer.offset, buffer.size = 8, 8
        buffer.offset = len(serialize(obj))
        raw = serialize(obj) + b"12345678"
        result, counts = transform(raw)
        self.assertEqual(counts["decode"], (3, 1))
        self.assertGreater(read(result).buffers[-1].offset, buffer.offset)
        self.assertTrue(compare(raw, result))
        with self.assertRaisesRegex(Refused, "buffer 1"):
            compare(raw, result[:-1] + b"9")

    def test_awake_reads(self):
        from fast.decoder import write_graph
        from tests.test_awake import config, ON
        raw = write_graph(config(), {"prompt": ON}, (512,))
        obj = read(raw)
        ops = obj.subgraphs[0].operators
        places = [i for i, op in enumerate(ops) if obj.operatorCodes[op.opcodeIndex].customCode == b"moe"]
        at = places[7] + 1
        ops[at:at + 4] = ops[at + 2:at + 4] + ops[at:at + 2]
        with self.assertRaisesRegex(Refused, "awake"):
            compare(raw, serialize(obj))

"""Small counterexamples for the GPU schedule."""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast.container import Source
from fast.graph import Model, OP
from fast.old_graph import Model as Read
from fast.steps import graphs, steps
from fast.order import arrange, peak, sides


class Case(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.g = self.model.graph("decode")
        self.x = self.g.tensor([1, 4])
        self.y = self.g.tensor([1, 4])

    def graph(self, *outputs):
        self.model.signature(self.g, dict(x=self.x, y=self.y), dict(enumerate_names(outputs)))
        return next(graphs(Read(Source(self.model.serialize()))))

    def test_branches(self):
        g = self.g
        a = g.softmax(self.x)
        b, c = g.each(OP.LOGISTIC, a), g.each(OP.ABS, a)
        graph = self.graph(g.multiply(b, c))
        self.assertEqual(steps(graph), (1, [graph.operators]))
        graph.outputs.append(graph.operators[1].outputs[0])
        self.assertEqual(steps(graph)[0], 4)

    def test_multiple_reads(self):
        a = self.g.softmax(self.x)
        self.assertEqual(steps(self.graph(self.g.multiply(a, a)))[0], 2)

    def test_reorder(self):
        g = self.g
        a = g.reshape(self.x, [1, 1, 4])
        b = g.reshape(a, [1, 1, 1, 4])
        self.assertEqual(steps(self.graph(g.each(OP.ABS, b)))[0], 1)

    def test_nontrivial_reorder(self):
        x = self.g.tensor([1, 16])
        self.x = x
        a = self.g.reshape(x, [1, 4, 4])
        b = self.g.reshape(a, [1, 2, 8])
        graph = self.graph(b)
        self.assertEqual(steps(graph)[0], 1)
        graph.outputs.append(graph.operators[0].outputs[0])
        self.assertEqual(steps(graph)[0], 2)

    def test_broadcast(self):
        g = self.g
        self.x = g.tensor([1, 1])
        a = g.softmax(self.y)
        graph = self.graph(g.op(OP.MUL, [self.x, a], [1, 4]))
        self.assertEqual(steps(graph)[0], 2)
        self.assertEqual(steps(arrange(graph))[0], 1)

    def test_sides(self):
        g = self.g
        a, b = g.softmax(self.x), g.softmax(self.y)
        graph = self.graph(g.add(a, b))
        self.assertEqual(steps(graph)[0], 3)
        self.assertEqual(steps(sides(graph))[0], 2)
        self.assertEqual(steps(graph)[0], 3)

    def test_subtraction(self):
        g = self.g
        a, b = g.softmax(self.x), g.softmax(self.y)
        graph = self.graph(g.subtract(a, b))
        self.assertEqual(steps(sides(graph))[0], 3)

    def test_schedule(self):
        g = self.g
        a, b = g.softmax(self.x), g.softmax(self.y)
        graph = self.graph(g.subtract(a, b))
        new = arrange(graph)
        self.assertEqual(steps(new)[0], 2)
        self.assertEqual([o.at for o in new.operators], [1, 0, 2])
        self.assertEqual(peak(new), peak(graph))

    def test_repeat_until_stable(self):
        g, x, y = self.g, self.x, self.y
        a, b = g.multiply(x, y), g.subtract(y, x)
        c, d = g.each(OP.NEG, b), g.subtract(b, a)
        e, f = g.add(c, a), g.each(OP.ABS, c)
        z, h = g.subtract(e, x), g.each(OP.ABS, e)
        graph = self.graph(f, h, g.subtract(d, z))
        result = arrange(graph)
        self.assertEqual((steps(graph)[0], steps(result)[0]), (9, 7))
        self.assertIs(arrange(result), result)
        self.assertLessEqual(100 * peak(result), 102 * peak(graph))

    def test_cycle(self):
        g = self.g
        a = g.softmax(self.x)
        b = g.softmax(a)
        graph = self.graph(g.subtract(a, b))
        self.assertEqual(arrange(graph).operators, graph.operators)

    def test_state_order(self):
        g = self.g
        a, b = g.softmax(self.x), g.softmax(self.y)
        graph = self.graph(g.subtract(a, b))
        graph.states.update(graph.inputs)
        self.assertEqual(arrange(graph).operators, graph.operators)

    def test_no_large_copy(self):
        g = self.g
        self.x = g.tensor([1, 65537])
        a = g.cast(g.softmax(self.x))
        graph = self.graph(g.multiply(a, g.each(OP.LOGISTIC, a)))
        self.assertEqual(len(arrange(graph).operators), 4)

    def test_live_limit(self):
        g = self.g
        self.x, self.y = g.tensor([1, 64]), g.tensor([1, 64])
        a = g.slice(g.softmax(self.x), [0, 0], [1, 4])
        b = g.slice(g.softmax(self.y), [0, 0], [1, 4])
        graph = self.graph(g.subtract(a, b))
        new = arrange(graph)
        self.assertEqual(peak(graph), 288)
        self.assertLessEqual(100 * peak(new), 102 * peak(graph))

    def test_link_chain(self):
        g = self.g
        a = g.softmax(self.x)
        b = g.each(OP.LOGISTIC, a)
        c = g.softmax(self.y)
        graph = self.graph(g.subtract(b, c))
        first = arrange(graph)
        second = arrange(graph)
        self.assertEqual(steps(first)[0], 2)
        self.assertEqual([o.at for o in first.operators], [o.at for o in second.operators])

    def test_copy(self):
        g = self.g
        a = g.softmax(self.x)
        b = g.cast(a)
        graph = self.graph(g.multiply(b, g.each(OP.LOGISTIC, b)))
        new = arrange(graph)
        self.assertEqual(len(new.operators), 5)
        self.assertEqual(steps(new)[0], 1)
        self.assertEqual(steps(graph)[0], 3)

    def test_no_state_copy(self):
        g = self.g
        a = g.cast(self.x)
        graph = self.graph(g.multiply(a, g.each(OP.LOGISTIC, a)))
        graph.states.add(graph.inputs[0])
        self.assertEqual(len(arrange(graph).operators), 3)

    def test_tag(self):
        a = self.g.softmax(self.x)
        graph = self.graph(self.g.each(OP.LOGISTIC, a))
        graph.operators[0].optional_tag = 1
        self.assertEqual(steps(graph)[0], 2)


def enumerate_names(outputs):
    return [(f"result{i}", x) for i, x in enumerate(outputs)]


if __name__ == "__main__":
    unittest.main()

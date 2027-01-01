"""The custom operator with stored codes, compared to the CPU kernel."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from flatbuffers import flexbuffers

from fast.check_experts import compute
from fast.check_file import Graph
from fast.errors import Refused
from fast.graph import Model, INT32, OP, tfl
from fast.moe import mixture, one_hot, options, product, side_by_side, top


def example(activation="gelu"):
    m = Model()
    g = m.graph("decode")
    h, f, n, k = 64, 32, 4, 2
    x = g.tensor([1, 2, h])
    weights = g.tensor([1, 2, k])
    ids = g.tensor([1, 2, k], INT32)
    args = [x, weights, ids]
    rng = np.random.default_rng(97)
    data = []
    for rows, width in [(f, h), (f, h), (h, f)]:
        shape = (rows, n, 1, width)
        codes = rng.integers(-7, 8, size=shape, dtype="i1")
        raw = (codes.ravel()[0::2] & 15) | (codes.ravel()[1::2] << 4)
        scales = rng.uniform(.01, .06, size=(*shape[:-1], width // 32)).astype("f4")
        ind = g.tensor(shape, tfl.TensorType.INT4)
        g.sub.tensors[ind].buffer = m.buffer(raw.tobytes())
        args.extend([ind, g.constant(scales, scales.shape)])
        data.extend([codes, scales])
    factors = np.array([.4, .6, .9, 1.3], "f4").reshape(1, 1, 1, n)
    args.append(g.constant(factors, factors.shape))
    y = g.op(OP.CUSTOM, args, g.shapes[x])
    m.schema.operatorCodes[-1].customCode = b"moe"
    options = dict(activation=activation, hidden_dim=f, model_dim=h, num_active_experts=k, num_experts=n,
                   renormalized_top_weights=True, weight_type="int4")
    g.sub.operators[-1].customOptions = np.frombuffer(flexbuffers.Dumps(options), "u1")
    m.signature(g, dict(x=x, weights=weights, ids=ids), dict(y=y))
    inputs = dict(x=rng.normal(size=g.shapes[x]).astype("f4"), weights=np.array([[[.3, .7], [.6, .4]]], "f4"),
                  ids=np.array([[[0, 2], [3, 1]]], "i4"))
    return m.serialize(), inputs, data, factors, options


class Mixture(unittest.TestCase):
    def test_cpu(self):
        graph, inputs, data, factors, options = example()
        interpreter = Interpreter(model_content=graph, num_threads=1)
        expected = interpreter.get_signature_runner("decode")(**inputs)["y"]
        op = SimpleNamespace(attributes=options)
        found = mixture(op, *inputs.values(), *data, factors)
        np.testing.assert_allclose(found, expected, atol=2e-6, rtol=2e-6)

        # The file checker reads packed nibbles and groups rows by expert.
        raw = SimpleNamespace(map=graph, sections=[])
        decoder = Graph(raw, None, None, 0, len(graph))
        program = SimpleNamespace(graph=decoder, sub=decoder.subgraph("decode"))
        node = program.sub.operators[0]
        values = dict(zip(node.inputs[:3], inputs.values()))
        for threads in (1, 2):
            found = compute(program, node, values, threads)
            np.testing.assert_allclose(found, expected, atol=2e-6, rtol=2e-6)
        inputs["ids"][0, 0] = 2, 2
        expected = interpreter.get_signature_runner("decode")(**inputs)["y"]
        np.testing.assert_allclose(compute(program, node, values, 1), expected, atol=2e-6, rtol=2e-6)

    def test_silu(self):
        _, inputs, data, factors, options = example()
        options["activation"] = "silu"
        matrices = [w[:, :, 0] * np.repeat(s[:, :, 0], 32, axis=-1) for w, s in zip(data[::2], data[1::2])]
        expected = np.zeros_like(inputs["x"])
        for t, x in enumerate(inputs["x"][0]):
            for e, weight in zip(inputs["ids"][0, t], inputs["weights"][0, t]):
                gate, up, down = [m[:, e] for m in matrices]
                y = gate @ x
                expected[0, t] += factors.flat[e] * weight * (down @ ((up @ x) * y / (1 + np.exp(-y))))
        found = mixture(SimpleNamespace(attributes=options), *inputs.values(), *data, factors)
        np.testing.assert_allclose(found, expected, atol=2e-6, rtol=2e-6)

    def test_tie(self):
        for delta in (0., 1e-15, -1e-15, 1e-5):
            values = np.array([[.1, .5, .1 + delta]])
            weights, ids = top(None, values, np.array(2))
            np.testing.assert_array_equal(ids, [[1, 2 if delta > 1e-12 else 0]])
            np.testing.assert_array_equal(weights, values[:, ids[0]])

    def test_one_hot(self):
        ids = np.array([[2, 0]])
        for axis in (-1, 1):
            o = SimpleNamespace(option=lambda *args: axis)
            result = one_hot(o, ids, np.array(3), 2., -1.)
            np.testing.assert_array_equal(np.moveaxis(result, axis, -1), [[[-1, -1, 2], [2, -1, -1]]])

    def test_options(self):
        _, inputs, data, factors, attrs = example()
        self.assertEqual(options(attrs), (64, 32, 2, 4))
        for change in (dict(weight_type="int2"), dict(num_active_experts=5), dict(hidden_dim=0),
                       dict(activation="unknown"), dict(renormalized_top_weights=1), dict(clamp=4)):
            with self.subTest(change=change), self.assertRaises(Refused):
                options(attrs | change)
        for number in (-1, 4):
            inputs["ids"][0, 0, 0] = number
            with self.assertRaises(Refused):
                mixture(SimpleNamespace(attributes=attrs), *inputs.values(), *data, factors)


class SideBySide(unittest.TestCase):
    def test_threads_change_no_number(self):
        rng = np.random.default_rng(3)
        codes, scales = rng.integers(-128, 128, (16, 7, 1, 20), "i1"), rng.uniform(.01, .06, (16, 7, 1, 1)).astype("f4")
        ids = rng.integers(0, 7, 30)
        for kind in "f2", "f4":
            x = rng.normal(size=(30, 40)).astype(kind)
            expected = product(codes, scales, x, ids)
            self.assertEqual(expected.dtype, x.dtype)
            with ThreadPoolExecutor(3) as pool, side_by_side(pool):
                np.testing.assert_array_equal(product(codes, scales, x, ids), expected)
            np.testing.assert_array_equal(product(codes, scales, x, ids), expected)

    def test_the_callers_rule_for_overflow_holds_in_the_threads(self):
        codes, scales = np.full((2, 2, 1, 2), 119, "i1"), np.full((2, 2, 1, 1), 9000., "f4")
        x, ids = np.full((2, 4), 60000., "f2"), np.array([0, 1])
        with ThreadPoolExecutor(2) as pool, side_by_side(pool):
            with np.errstate(over="ignore"):
                self.assertTrue(np.isinf(product(codes, scales, x, ids)).all())
            with np.errstate(over="raise"), self.assertRaises(FloatingPointError):
                product(codes, scales, x, ids)

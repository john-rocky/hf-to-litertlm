"""Run the written router from its projection onwards, with exact inputs."""
import unittest
from types import SimpleNamespace

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from fast import moe_layer, simulate
from fast.container import Source
from fast.graph import Model
from fast.old_graph import Model as Reader
from fast.record import Mixture
from tests.test_half_choice import half


def router(n, k, shares="chosen", rank=False, tokens=1):
    m = Mixture(n, k, 32, shares)
    model = Model()
    g = model.graph("router")
    scores = g.tensor([1, tokens, m.padded])
    g.linear = lambda x, w: x
    g.weight = lambda name, shape: None
    form = SimpleNamespace(choice="by_rank" if rank else "top", router="")
    call = SimpleNamespace(g=g, t=tokens, c=SimpleNamespace(mixture=m, hidden=32), form=form)
    ids, values = moe_layer.choose(call, 0, scores)
    model.signature(g, {"scores": scores}, {"ids": ids, "shares": values})
    return model.serialize()


def run_half(data, x):
    graph = Reader(Source(data)).signature("router").graph
    values = {graph.inputs[0]: half(x)}
    for op in graph.operators:
        args = [values[t] if t in values else half(t.values()) if t.type == "FLOAT32" else t.values() for t in op.inputs]
        result = simulate.COMPUTE[op.kind](op, *args)
        if len(op.outputs) == 1:
            result = [result]
        for t, y in zip(op.outputs, result, strict=True):
            values[t] = half(y) if t.type == "FLOAT32" else y
    return [values[t][0] for t in graph.outputs]


def run_cpu(data, x):
    result = Interpreter(model_content=data, num_threads=1).get_signature_runner("router")(scores=x)
    return result["ids"][0], result["shares"][0]


def padded(rows):
    x = np.atleast_2d(np.asarray(rows, "f4"))
    return np.pad(x, ((0, 0), (0, -x.shape[-1] % 4)))[None]


class Choice(unittest.TestCase):
    def test_invalid(self):
        for run in (run_cpu, run_half):
            for mode in ("chosen", "all"):
                for row in ([np.nan, 0, 0, 0, 0], [-np.inf]*5, [np.nan]*5, [np.inf]*5, [0]*5, [-65504]*5):
                    with self.subTest(run=run, mode=mode, first=row[0]):
                        ids, shares = run(router(5, 5, mode), padded(row))
                        self.assertEqual(sorted(ids[0]), list(range(5)))
                        self.assertTrue(np.isfinite(shares).all())
                        self.assertAlmostEqual(float(shares.sum()), 1., places=3)

    def test_mixed(self):
        for run in (run_cpu, run_half):
            for mode in ("chosen", "all"):
                x = padded([[np.nan, 0, 0, 0, 0], [-np.inf]*5, [-np.inf, 1, 0, -np.inf, 1]])
                ids, shares = run(router(5, 2, mode, tokens=3), x)
                np.testing.assert_array_equal(ids, [[1, 2], [0, 1], [1, 4]])
                expected = [.5]*3 if mode == "chosen" else [.25, .2, 1/(2+1/np.e)]
                np.testing.assert_allclose(shares, np.repeat(expected, 2).reshape(3, 2), atol=.0005)

    def test_invalid_rank(self):
        for run in (run_cpu, run_half):
            for mode in ("chosen", "all"):
                with self.subTest(run=run, mode=mode):
                    ids, shares = run(router(9, 9, mode, rank=True), padded([np.nan]*9))
                    np.testing.assert_array_equal(ids[0], np.arange(9))
                    np.testing.assert_allclose(shares, 1/9, atol=1e-4)

    def test_tiny(self):
        x = padded([[-20, -19, -18, -17, 0], [1, 1, 0, 0, 0]])
        for mode in ("chosen", "all"):
            with self.subTest(mode=mode):
                ids, shares = run_half(router(5, 2, mode, tokens=2), x)
                np.testing.assert_array_equal(ids, [[4, 3], [0, 1]])
                np.testing.assert_allclose(shares[1], .5 if mode == "chosen" else 1/(2+3/np.e), atol=.0005)

    def test_many(self):
        ids, shares = run_half(router(20001, 2), padded([0]*20001))
        np.testing.assert_array_equal(ids, [[0, 1]])
        np.testing.assert_array_equal(shares, [[.5, .5]])

    def test_neighbours(self):
        row = [-7.7753, -7.3233, -7.0131] + [0]*6
        ids, _ = run_half(router(9, 9, rank=True), padded(row))
        np.testing.assert_array_equal(ids[0], [3, 4, 5, 6, 7, 8, 2, 1, 0])

    def test_direct(self):
        row = [1/32 + i*2**-15 for i in range(3)] + [0]*6
        for mode in ("chosen", "all"):
            ids, _ = run_half(router(9, 8, mode, rank=True), padded(row))
            np.testing.assert_array_equal(ids[0], [2, 1, 0, 3, 4, 5, 6, 7])

    def test_aligned(self):
        """The two aligned choices as they are."""
        ids, _ = run_half(router(4, 1, "all"), padded([0, 2**-14, 0, 0]))
        np.testing.assert_array_equal(ids, [[0]])
        row = [1/32 + i*2**-15 for i in range(3)] + [0]*5
        ids, _ = run_half(router(8, 8, rank=True), padded(row))
        np.testing.assert_array_equal(ids[0], [0, 3, 0, 3, 4, 5, 6, 7])

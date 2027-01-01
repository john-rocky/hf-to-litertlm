"""Round the router written for one token, evaluating many independent tokens together."""
from types import SimpleNamespace
import unittest

import numpy as np

from fast import simulate
from fast.container import Source
from fast.graph import Model
from fast.moe_layer import choose
from fast.old_graph import Model as Reader
from fast.record import Mixture


def router(k, form):
    model = Model()
    g = model.graph("decode")
    m = Mixture(12, k, 64, shares="sigmoid", bias=True, direct=True, total=2.5)
    c = SimpleNamespace(hidden=64, mixture=m)
    x = g.tensor([1, 1, c.hidden])
    mode = SimpleNamespace(choice=form, router="apart")
    ids, shares = choose(SimpleNamespace(g=g, c=c, form=mode, t=1), 0, x)
    model.signature(g, dict(x=x), dict(ids=ids, shares=shares))
    return Reader(Source(model.serialize())).signature("decode").graph


def evaluate(graph, scores, flush):
    def rounded(x):
        y = simulate.half(x)
        if flush and y.dtype.kind == "f":
            y[abs(y) < 2**-14] = 0
        return y

    # Start with the result of the projection. Use the leading singleton for the batch.
    batch = len(scores)
    values = {graph.operators[0].outputs[0]: rounded(scores[:, None])}
    for op in graph.operators[1:]:
        def value(t):
            if t in values:
                return values[t]
            if t.name.endswith(".expert_bias"):
                # Fix the chosen set so rounding the ranking cannot change membership.
                return -2. * np.arange(t.shape[-1]).reshape(t.shape)
            return t.values().astype(simulate.number_type(t))

        args = [value(t) for t in op.inputs]
        if op.kind == "RESHAPE":
            out = args[0].reshape(batch, -1) if len(args[1]) == 1 else args[0].reshape(batch, *args[1][1:])
        elif op.kind == "GATHER":
            out = np.take_along_axis(args[0].reshape(batch, -1), args[1].reshape(batch, -1), 1)
            out = out.reshape(batch, *op.outputs[0].shape[1:])
        elif op.kind == "SOFTMAX":
            out = simulate.softmax(op, args[0].astype("f4"))
        else:
            out = simulate.COMPUTE[op.kind](op, *args)
        for t, y in zip(op.outputs, out if isinstance(out, (list, tuple)) else [out], strict=True):
            values[t] = rounded(y)
    return [values[t][:, 0] for t in graph.outputs]


class HalfShares(unittest.TestCase):
    def test_selected(self):
        for k in (8, 10):
            for form in ("top", "by_rank"):
                graph = router(k, form)
                rng = np.random.default_rng(42)
                with self.subTest(k=k, form=form), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    _, equal = evaluate(graph, np.full((1, 12), -16.), flush=True)
                    np.testing.assert_array_equal(equal, 2.5 / k)
                    for lo, hi in ((-2, 6), (-6, 2), (-12, 0), (-24, -10), (-40, -16), (-24, 12)):
                        scores = np.full((20000, 12), -60.)
                        scores[:, :k] = simulate.half(rng.uniform(lo, hi, (len(scores), k)))
                        ids, actual = evaluate(graph, scores, flush=True)
                        np.testing.assert_array_equal(np.sort(ids, axis=1), np.tile(np.arange(k), (len(scores), 1)))
                        p = 1 / (1 + np.exp(-np.take_along_axis(scores, ids, 1)))
                        self.assertTrue(np.isfinite(actual).all())
                        self.assertLess(abs(actual - 2.5 * p / p.sum(1, keepdims=True)).max(), .004)
                        self.assertLess(abs(actual.sum(1) - 2.5).max(), .004)

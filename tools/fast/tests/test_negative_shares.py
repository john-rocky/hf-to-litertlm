"""Direct shares agree with the reference and stay normalized for tiny sums."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import moe_layer
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.errors import Refused
from fast.graph import Graph, OP
from fast.grouped_experts import choice
from tests.choice_model import config, write
from tests.test_laguna_shares import evaluate, router
from tests.test_original import Folder


class Shares(Folder):
    def setUp(self):
        super().setUp()
        c = config()
        self.m = replace(c.mixture, shares="sigmoid", total=2.5, direct=True, bias=True)
        self.c = replace(c, mixture=self.m)

    def test_authors_formula(self):
        scores = np.linspace(-30., 30., 61)[:, None] + np.linspace(-1., 1., 16)
        scores = np.clip(scores, -30., 30.)
        order, shares = choice(scores, self.m, np.linspace(.1, -.1, 16))
        selected = np.take_along_axis(scores, order, 1)
        p = 1 / (1 + np.exp(-selected))
        expected = 2.5 * p / (p.sum(1, keepdims=True) + 1e-20)
        np.testing.assert_allclose(shares, expected, rtol=2e-8, atol=0)

    def test_exact_normalization_below_range(self):
        # Even below the reference range we normalize exactly, without adding epsilon.
        for dtype in ("f2", "f4", "f8"):
            scores = np.linspace(-80, -73, 16, dtype=dtype)[None]
            order, shares = choice(scores, self.m, np.linspace(.1, -.1, 16), stored=True)
            selected = np.take_along_axis(scores.astype("f8"), order, 1)
            p = 1 / (1 + np.exp(-selected))
            self.assertTrue(np.isfinite(shares).all())
            np.testing.assert_allclose(shares, 2.5 * p / p.sum(), rtol=1e-6)

    def test_stored_shares(self):
        for form in ([], ["experts.by_rank"]):
            path = self.folder / ("rank.litertlm" if form else "direct.litertlm")
            write(self.folder, self.c, {path.name: form})
            tables_by_layer(File(path).decoder, "decode", rebuild=True, mixture=self.m)

    def test_half_underflow(self):
        scores = np.arange(12) + np.array([[-80.], [-16.], [-8.]])
        bias = (np.arange(12) - 6) / 512
        weight = Graph.weight

        def corrected(g, name, shape):
            return g.constant(bias, shape) if name.endswith(".expert_bias") else weight(g, name, shape)

        for form in ("top", "by_rank"):
            for fixed in (False, True):
                with patch.object(Graph, "weight", weight if fixed else corrected):
                    graph = router(8, form)
                order = np.arange(8) if fixed else np.arange(11, 3, -1)
                p = 1 / (1 + np.exp(-scores[:, order]))
                for flush in (False, True):
                    with self.subTest(form=form, fixed=fixed, flush=flush):
                        ids, actual = evaluate(graph, scores, flush)
                        np.testing.assert_array_equal(ids, np.tile(order, (len(scores), 1)))
                        np.testing.assert_allclose(actual, 2.5 * p / p.sum(1, keepdims=True), atol=.004)

    def test_checker_probes_below_minus_thirty(self):
        choose = moe_layer.choose

        def clipped(call, layer, x):
            g = call.g
            ids, shares = choose(call, layer, x)
            softmax = g.sub.operators[-2]
            logs = softmax.inputs[0]
            softmax.inputs[0] = g.op(OP.MAXIMUM, [logs, g.number(limit)], g.shapes[logs])
            g.sub.operators.insert(-2, g.sub.operators.pop())
            return ids, shares

        for limit in (-40, -75):
            path = self.folder / f"clipped{limit}.litertlm"
            with self.subTest(limit=limit), patch.object(moe_layer, "choose", clipped):
                write(self.folder, self.c, {path.name: []})
                with self.assertRaisesRegex(Refused, "shares differ"):
                    tables_by_layer(File(path).decoder, "decode", rebuild=True, mixture=self.m)

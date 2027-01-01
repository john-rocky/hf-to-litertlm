"""Ties and distinct weights in grouped routing."""
from types import SimpleNamespace
import unittest

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from test_kimi import Calls
from fast import moe_layer
from fast.bailing import Groups
from fast.graph import Model
from fast.grouped_experts import choice
from fast.parts import LingForm


class Routing(Calls):
    def test_compact(self):
        file = self.packed("kimi_groups.compact")
        graph = file.decoder
        for signature in graph.signatures:
            ops = [graph.name(o) for o in graph.subgraph(signature).operators]
            routers = ops.count("TOPK_V2") // 2
            self.assertGreater(routers, 0)
            self.assertGreaterEqual(ops.count("EQUAL"), routers)
            self.assertGreaterEqual(ops.count("REDUCE_ANY"), routers)
        self.compare(file)


class Ties(unittest.TestCase):
    def test_cutoff(self):
        for groups, chosen in ((4, 2), (8, 8)):
            n = 8 if groups == 4 else 128
            m = Groups(n, chosen, 32, "sigmoid", bias=True, total=2.5, groups=groups, selected=groups // 2)
            for t in (1, 16, 64, 256):
                model = Model()
                g = model.graph("choose")
                x = g.tensor([1, t, n])
                call = SimpleNamespace(g=g, t=t, c=SimpleNamespace(mixture=m, hidden=n), form=LingForm(kimi_groups="compact"))
                ids, shares = moe_layer.choose(call, 0, x)
                model.signature(g, dict(scores=x, bias=g.weights["0.expert_bias"], matrix=g.weights["0.expert_router"]),
                                dict(ids=ids, shares=shares))
                run = Interpreter(model_content=model.serialize(), num_threads=1).get_signature_runner("choose")
                rng = np.random.default_rng(42)
                for tied in (True, False):
                    values = np.zeros((t, n), "f4") if tied else rng.standard_normal((t, n), dtype="f4")
                    bias = np.zeros(n, "f4")
                    # All sums tie. The last group has the largest single score.
                    bias[-n // groups:] = -.25
                    bias[-n // groups] = .25
                    expected, weights = choice(values, m, bias)
                    result = run(scores=values[None], bias=bias[None, None], matrix=np.eye(n, dtype="f4"))
                    np.testing.assert_array_equal(result["ids"][0], expected)
                    np.testing.assert_allclose(result["shares"][0], weights, atol=1e-6)

    def test_rounding(self):
        from unittest.mock import patch
        from fast.errors import Refused
        from fast.grouped_experts import _runtime, fixed_shares

        m = Groups(4, 2, 32, "sigmoid", bias=True, total=2.5, groups=2, selected=1)
        x = np.array([[-.63667017, 1.1122427, .053177167, 1.9228021]], "f4")
        bias = np.array([0, 0, 0, -.28719509], "f4")
        scores = 1 / (1 + np.exp(-x))
        totals = (scores + bias).reshape(2, 2).sum(1)
        self.assertEqual(totals[1] - totals[0], np.spacing(totals[0]))
        runtime, _ = _runtime(x, bias[None], 2)
        sums = (runtime + bias).reshape(2, 2).sum(1)
        order, shares = choice(x, m, bias, stored=True)
        expected = [[1, 0]] if sums[0] >= sums[1] else [[3, 2]]
        np.testing.assert_array_equal(order, expected)
        np.testing.assert_allclose(fixed_shares(x.astype("f8"), order, m, bias, False), shares, rtol=1e-6)
        # A different group or a different expert within the right group must still be close.
        with patch("fast.grouped_experts._runtime", return_value=(runtime, order, np.array([[0]]))):
            with self.assertRaisesRegex(Refused, "beyond rounding"):
                choice(np.array([[-2, -2, 2, 2]], "f4"), m, bias, stored=True)
        m = Groups(4, 1, 32, "sigmoid", bias=True, total=2.5, groups=2, selected=1)
        with patch("fast.grouped_experts._runtime", return_value=(runtime, np.array([[0]]), np.array([[0]]))):
            with self.assertRaisesRegex(Refused, "beyond rounding"):
                choice(np.array([[0, 3, -2, -2]], "f4"), m, bias, stored=True)

    def test_discarded_bias(self):
        from unittest.mock import patch
        from fast.errors import Refused

        m = Groups(8, 2, 32, "sigmoid", bias=True, total=2.5, groups=2, selected=1)
        x = np.array([[-2, -2, 0, 0, 2, 2, 0, 0]], "f4")
        bias = np.array([0, 0, -1e8, -1e8] * 2, "f4")
        wrong = 1 / (1 + np.exp(-x)), np.array([[0, 1]]), np.array([[0]])
        with patch("fast.grouped_experts._runtime", return_value=wrong):
            with self.assertRaisesRegex(Refused, "beyond rounding"):
                choice(x, m, bias, stored=True)

"""Norm checks across independent prompt histories."""
import unittest
from unittest.mock import patch

import numpy as np

from fast import check_draft_range as check, simulate
from tests import test_draft_range, test_draft_scores


class Norms(unittest.TestCase):
    def setUp(self):
        self.packed = p = test_draft_scores.Packed()
        self.addCleanup(p.doCleanups)
        p.model(test_draft_range.FLASH)
        graph = p.verify.graph
        draft, _ = check.belonging(graph)
        self.fused = next(op for op in graph.operators if op.kind == "odml.qkv_norm_rope" and op.outputs[0] in draft)

    def test_epsilon(self):
        plain = next(op for op in self.packed.verify.graph.operators
                     if op.kind == "odml.rms_norm" and op.inputs[1].name == "draft.last_norm")
        for op in (plain, self.fused):
            for value in (0., -1., np.nan, np.inf):
                with self.subTest(norm=op.kind, value=value), patch.dict(op.attributes, epsilon=value):
                    line, _ = self.packed.measure()
                    self.assertFalse(line.passed)
                    self.assertIn("finite positive epsilon", line.sentence)

    def test_largest_head(self):
        p, run = self.packed, simulate.run
        q, k = self.fused.outputs[:2]
        width = q.shape[-1]
        keys, values = q.shape[1] * width, (q.shape[1] + k.shape[1]) * width
        prompts = {str(i): p.tokens[i:i+40] for i in range(3)}

        def observe(graph, *args, **kwargs):
            if graph is not p.verify.graph or not kwargs["half_width"]:
                return run(graph, *args, **kwargs)
            watch = kwargs["watch"]

            def measure(t, x):
                nonlocal visits
                if t is self.fused.inputs[0]:
                    visits += 1
                    if visits == 2:
                        # Change only the measurement. V is larger than every normalized head.
                        x = x.copy()
                        x[..., :keys], x[..., keys:values], x[..., values:] = query, key, 1000
                watch(t, x)

            kwargs["watch"] = measure
            return run(graph, *args, **kwargs)

        for query, key in ((100, 200), (300, 100)):
            visits = 0
            report = dict(before={"sample": 1}, state=1, norms=1)
            with self.subTest(query=query), patch.object(check, "_open", return_value=p.model_graph), patch.object(simulate, "run", observe):
                line = check.compare(p.file, prompts, report)
                self.assertTrue(line.passed, line)
                self.assertEqual(visits, 9)
                self.assertEqual(report["largest_norm_sum"], width * max(query, key)**2)
                self.assertIn("need 32 bits", line.sentence)

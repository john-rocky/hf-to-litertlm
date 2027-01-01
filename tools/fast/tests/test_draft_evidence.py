"""What can be seen in a small comparison of the two activation widths."""
import unittest
from unittest.mock import patch

from fast import check_draft_range as check, check_drafts, drafting, simulate
from tests import test_draft_range, test_draft_scores


class Evidence(unittest.TestCase):
    def test_rate_at_boundary(self):
        row = dict(prompt=[1], tokens=[2], stop=["max_tokens", 1], text="x", right=True, passes=101, kept=151)
        with patch.object(check_drafts, "ask", return_value=([row] * len(check_drafts.TASKS), None, None)):
            line = check_drafts.compare_replies(None, "cpu", 1, 4)
        self.assertFalse(line.passed, line)
        self.assertIn("1.49505", line.sentence)
        self.assertIn("minimum is 1.5", line.sentence)

    def test_table_coverage_is_only_a_warning(self):
        result = dict(share=.94, held_out=100)
        line, warning = drafting.table_lines(result)
        self.assertIn("94.00%", line)
        self.assertIn("can reduce", warning)
        self.assertEqual(len(list(drafting.table_lines(dict(result, share=.95)))), 1)

    def model(self, settings=test_draft_range.FLASH):
        packed = test_draft_scores.Packed()
        self.addCleanup(packed.doCleanups)
        packed.model(settings)
        return packed

    def test_prompt_state(self):
        p = self.model()
        prompt = p.model_graph.signature("prefill_16").graph
        state = next(o.inputs[0] for o in prompt.operators
                     if o.kind == "odml.rms_norm" and o.inputs[1].name == "draft.context_norm")
        run = simulate.run
        erased = []

        def observe(graph, *args, **kwargs):
            if graph is prompt and kwargs["half_width"]:
                watch = kwargs["watch"]

                def change(t, x):
                    if t is state:
                        row = x.reshape(-1, x.shape[-1])[0]
                        erased.append(row.any())
                        row.fill(0)
                    watch(t, x)

                kwargs["watch"] = change
            return run(graph, *args, **kwargs)

        with patch.object(simulate, "run", observe):
            line, report = p.measure()
        self.assertEqual(erased, [True])
        self.assertLess(report["mean_tv"], .1)
        self.assertFalse(line.passed, (line, report))
        self.assertIn("erase", line.sentence)

    def test_single_row(self):
        p = self.model()
        final, = p.scores.final
        changed = []

        def exchange(t, x, half):
            if t is final:
                x.fill(0)
                x[..., 0] = 50
                if half and not changed:
                    x.reshape(-1, x.shape[-1])[0, :2] = [0, 50]
                    changed.append(True)

        line, report = p.measure(exchange)
        self.assertFalse(line.passed, line)
        self.assertEqual(report["same"], 11)
        self.assertAlmostEqual(report["mean_tv"], 1/12)
        self.assertAlmostEqual(report["max_tv"], 1)
        self.assertEqual(report["verify_starts"], [16, 21, 26])
        self.assertIn("100.00%", line.sentence)

    def test_close_winners(self):
        p = self.model()
        final, = p.scores.final

        def exchange(t, x, half):
            if t is final:
                x.fill(0)
                x[..., int(half)] = .0001

        line, report = p.measure(exchange)
        self.assertTrue(line.passed, line)
        self.assertLess(report["mean_tv"], .001)
        self.assertEqual(report["same"], 0)
        self.assertIn("0 of 12", line.sentence)

    def test_shortlist(self):
        p = self.model(None)

        def sharpen(t, x, half):
            if t in p.scores.dense or t in p.first.dense:
                x.fill(0)
                x[..., 0] = 50 if half else 1
            if t in p.scores.final or t in p.first.final:
                x.fill(0)
                x[..., 0] = 1

        line, report = p.measure(sharpen)
        self.assertFalse(line.passed, line)
        self.assertGreater(report["mean_tv"], .9)
        self.assertEqual(report["same"], 16)
        self.assertEqual(report["final_mean_tv"], 0)
        self.assertIn("both stages", line.sentence)

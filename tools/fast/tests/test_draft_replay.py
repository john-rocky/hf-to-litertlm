"""Exercise the precision check at the boundaries between graphs and histories."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range as check, draft_samples, simulate
from fast.container import Source
from fast.look_ahead import layer
from fast.old_graph import Model
from tests import test_draft_range as fixtures, test_draft_scores as packed


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = packed.Packed()
        cls.addClassCleanup(cls.p.doCleanups)
        cls.p.model(fixtures.FLASH)

    def test_verifier_scores(self):
        def damage(t, x, half):
            if half and t is self.p.verify.outputs["logits"]:
                x[..., 0] = np.nan

        line, report = self.p.measure(damage)
        self.assertFalse(line.passed)
        self.assertFalse(report["finite"])
        self.assertIn("verifier", line.sentence)

    def test_digits(self):
        def change(t, x, half):
            if half and t is self.p.verify.outputs["activations"]:
                x[..., 1::2] = (x[..., 1::2] + 1) % 128

        line, report = self.p.measure(change)
        self.assertFalse(line.passed)
        self.assertEqual(report["same"], 0)
        self.assertLess(report["mean_tv"], .01)
        self.assertIn("draft winners", line.sentence)

    def test_other_history(self):
        call = check.Trial.call
        samples = dict(talk=self.p.tokens[:32], code=self.p.tokens[40:72])
        first = []

        def replay(trial, name, tokens, at, *args, **kwargs):
            if name == "verify" and trial.half and at == 16:
                first.append(tokens.copy())
                tokens = first[0]
            return call(trial, name, tokens, at, *args, **kwargs)

        report = dict(before={"start": 1}, state=1, norms=1)
        with patch.object(check.Trial, "call", replay):
            line = check.compare(self.p.file, samples, report)
        self.assertFalse(np.array_equal(*first))
        self.assertFalse(line.passed)
        self.assertIn("different histories", line.sentence)

    def test_batched_results(self):
        samples = dict(talk=self.p.tokens[:32], code=self.p.tokens[40:72])
        report = dict(before={"start": 1}, state=1, norms=1)
        batched, serial = report.copy(), report.copy()
        together, products = draft_samples.together, {}

        def recorded(call, seen):
            answer = None
            while True:
                try:
                    asked = call.send(answer)
                except StopIteration:
                    return
                answer = yield asked
                seen.append(answer.copy())

        def record(way, alone):
            def run(calls, cost):
                seen = [[] for _ in calls]
                products.setdefault(way, []).extend(seen)
                calls = [recorded(call, one) for call, one in zip(calls, seen)]
                for group in [[call] for call in calls] if alone else [calls]:
                    together(group, cost)
            return patch.object(draft_samples, "together", run)

        with record("batched", False):
            self.assertTrue(check.compare(self.p.file, samples, batched).passed)
        with record("serial", True):
            self.assertTrue(check.compare(self.p.file, samples, serial).passed)
        self.assertGreater(sum(map(len, products["serial"])), 20)
        for one, other in zip(products["batched"], products["serial"], strict=True):
            for x, y in zip(one, other, strict=True):
                np.testing.assert_allclose(x, y, rtol=0, atol=4e-3 * np.abs(y).max())
        for key in ("same", "drafts", "verify_starts", "acceptance"):
            self.assertEqual(batched[key], serial[key])
        for key in ("max_tv", "mean_tv"):  # a processor with fused products rounds one row and many rows differently
            self.assertAlmostEqual(batched[key], serial[key], delta=2e-4)

    def test_both_widths_borrow_guesses(self):
        samples = dict(talk=self.p.tokens[:32], code=self.p.tokens[40:72])
        call, guesses = check.Trial.call, []

        def replay(trial, name, tokens, at, *args, **kwargs):
            if name == "verify" and 16 < at <= 21:
                guesses.append(tokens[1:].copy())
                tokens = np.r_[tokens[0], guesses[0]]
            return call(trial, name, tokens, at, *args, **kwargs)

        report = dict(before={"start": 1}, state=1, norms=1)
        with patch.object(check.Trial, "call", replay):
            line = check.compare(self.p.file, samples, report)
        self.assertFalse(np.array_equal(guesses[0], guesses[1]))
        self.assertFalse(line.passed)
        self.assertIn("own history", line.sentence)

    def test_picture_norm(self):
        c = replace(fixtures.LOOK, prefill_input="embeddings")
        for n in (1, 16):
            graph = fixtures.made(c, layer(c, True), prompts=(n,))
            prompt = Model(Source(graph)).signature(f"prefill_{n}")
            for t in prompt.graph.tensors:
                t.name = t.name.removeprefix("weight:")
            draft, _ = check.belonging(prompt.graph)
            op = next(o for o in prompt.graph.operators if o.kind == "FULLY_CONNECTED" and o.inputs[1].name == "look.e")
            self.assertIn(op.inputs[0], draft)
            self.assertNotIn(prompt.inputs["embeddings"], draft)

    def test_direct_input(self):
        # A one-row picture can feed the same vector to both models.
        from fast.old_graph import Added
        from types import SimpleNamespace

        model = SimpleNamespace(unsure={})
        x, y, z = [Added(model, "FLOAT32", (1,)) for _ in range(3)]
        ops = [SimpleNamespace(kind="SQUARE", body=None, inputs=[x], outputs=[t]) for t in (y, z)]
        graph = SimpleNamespace(model=model, inputs=[x], outputs=[y, z], operators=ops)
        v = np.array([1.0003], "f4")
        wide, narrow = simulate.run(graph, [v], lambda t: None, half_width={z})
        np.testing.assert_array_equal(wide, v**2)
        np.testing.assert_array_equal(narrow, simulate.half(simulate.half(v)**2))
        self.assertFalse(np.array_equal(narrow, simulate.half(wide)))

    def test_layer_weight_starts_a_draft_branch(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        x, y = Mock(), Mock()
        x.name = "decoder_state"
        weight = Mock()
        weight.name = "d0.in_norm"
        op = SimpleNamespace(kind="odml.rms_norm", inputs=[x, weight], outputs=[y])
        draft, _ = check.belonging(SimpleNamespace(operators=[op]))
        self.assertEqual(draft, {y})

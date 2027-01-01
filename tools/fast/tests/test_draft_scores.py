"""Inject faults at operator boundaries of the finished decoder, without changing its file."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range as check, simulate
from fast.draft_scores import Scores
from tests import test_draft_range as fixture
from tests.test_drafter import LIBRARY
from tests.test_original import VOCAB


class Packed(unittest.TestCase):
    def model(self, settings, picture=False):
        make = fixture.Models()
        make.setUp()
        self.addCleanup(make.doCleanups)
        old, self.tokens, _ = make.language(settings is None)
        d, added = make.draft(old, settings)
        if picture:
            old.config = replace(old.config, prefill_input="embeddings")
            d = replace(d, table="embed")
        self.file, _ = make.file(old, d, added, "scores")
        self.model_graph = check._open(self.file)
        self.verify = self.model_graph.signature("verify")
        self.scores = Scores(self.verify, check.belonging(self.verify.graph)[0])
        self.decode = self.model_graph.signature("decode") if settings is None else None
        self.first = Scores(self.decode, check.belonging(self.decode.graph)[0], self.scores.count) if self.decode else None

    def measure(self, fault=None):
        report = dict(before={"sample": 1}, state=1, norms=1)
        run, calls = simulate.run, []

        def observe(graph, *args, **kwargs):
            if graph is self.verify.graph or self.decode and graph is self.decode.graph:
                half = kwargs["half_width"]
                calls.append((graph is self.verify.graph, half))
                watch = kwargs["watch"]

                def change(t, x):
                    if fault:
                        fault(t, x, half)
                    watch(t, x)

                kwargs["watch"] = change
            return run(graph, *args, **kwargs)

        with patch.object(check, "_open", return_value=self.model_graph), patch.object(simulate, "run", observe):
            line = check.compare(self.file, self.tokens, report)
        order = ([False] if self.decode else []) + [True] * 3
        self.assertEqual(calls, [(verify, half) for half in (False, True) for verify in order], line)
        self.assertIn("mean_tv", report, line)
        return line, report

    def tie(self, settings, picture=False):
        self.model(settings, picture)
        head = self.scores
        # The verifier would accept a different prefix. Also arrange opposite
        # winners of a close race in the first draft of every pass.
        def close(t, x, half):
            if t is self.verify.outputs["logits"] or self.decode and t is self.decode.outputs["logits"]:
                x.fill(0)
                x[..., int(half)] = 1
            if t is head.final[0] or self.first and t is self.first.final[0]:
                scores = x.ravel()
                live = np.flatnonzero(scores > -60000)
                scores[live] = 0
                scores[live[int(half)]] = .0001

        # Inspect the rows actually read in each width, including short-list
        # indices and a tied embedding gathered from the candidate vectors.
        before, after = [], []
        lookup = simulate.lookup

        def record(op, ids, table):
            if op in head.previous:
                before.append(ids.copy())
            return lookup(op, ids, table)

        def replay(op, ids, table):
            if op in head.previous or op in head.tied or self.first and op in self.first.tied:
                after.append(ids.copy())
            return lookup(op, ids, table)

        with patch.dict(simulate.COMPUTE, EMBEDDING_LOOKUP=record), patch.object(simulate, "lookup", replay):
            line, report = self.measure(close)
        self.assertTrue(line.passed, line)
        self.assertIn("%", line.sentence)
        self.assertLess(report["mean_tv"], .1)
        self.assertEqual(report["drafts"], 16 if settings is None else 12)
        self.assertGreaterEqual(report["drafts"] - report["same"], 4 if self.first else 3)
        if picture:
            self.assertEqual(len(head.tied), 3)
            self.assertEqual(len(self.first.tied), 3)
            self.assertEqual(len(after), 12)
        else:
            self.assertEqual(len(before), 12)
            np.testing.assert_array_equal(before, after)

    def test_markov(self):
        self.tie(fixture.SPARK)

    def test_short_markov(self):
        layers = LIBRARY["transformer_layer_config"] | dict(vocab_size=VOCAB)
        self.tie(LIBRARY | dict(speculators_model_type="dspark", sample_from_anchor=True, markov_rank=16, transformer_layer_config=layers))

    def test_selector(self):
        self.tie(fixture.SMALL)

    def test_sums(self):
        self.model(fixture.SMALL)
        ops = self.verify.graph.operators
        state = next(o.inputs[0] for o in ops if o.kind == "odml.rms_norm" and o.inputs[1].name == "draft.last_norm")
        mix = next(o.outputs[0] for o in ops if o.kind == "SUM" and o.outputs[0] in check.belonging(self.verify.graph)[0])

        def large(t, x, half):
            if t is state:
                x.fill(np.float16(915960 / 256))

        line, report = self.measure(large)
        self.assertTrue(line.passed, line)
        self.assertLess(report["largest_half"], 65504)
        self.assertEqual(report["largest_norm_sum"], 3578**2 * state.shape[-1])
        self.assertIn("need 32 bits", line.sentence)

        def overflow(t, x, half):
            if half and t is mix:
                x.fill(np.inf)

        line, report = self.measure(overflow)
        self.assertFalse(line.passed, line)
        self.assertFalse(report["finite"])

    def test_tied_picture(self):
        self.tie(None, picture=True)

    def test_faults(self):
        self.model(fixture.FLASH)
        final, = self.scores.final
        norm = next(o for o in self.verify.graph.operators if o.kind == "odml.rms_norm" and o.inputs[1].name == "draft.last_norm")

        def erase(t, x, half):
            if half and t is norm.inputs[0]:
                x.fill(0)

        with patch.dict(norm.attributes, epsilon=0.):
            line, report = self.measure()
            self.assertFalse(line.passed, line)
            self.assertIn("epsilon", line.sentence)
            self.assertEqual(report["same"], report["drafts"])
        line, report = self.measure(erase)
        self.assertFalse(line.passed, line)
        self.assertIn("erase", line.sentence)
        self.assertLess(report["same"], .9 * report["drafts"])
        for kind in ("exchange", "sharpen", "flatten", "limit", "overflow"):
            def damage(t, x, half):
                if t is final:
                    x.fill(0)
                    x[..., 0] = 6.
                    if half:
                        if kind == "exchange":
                            x[..., :2] = x[..., 1::-1].copy()
                        elif kind == "sharpen":
                            x *= 10
                        elif kind == "flatten":
                            x *= .01
                        elif kind == "limit":
                            x += check.LIMIT
                        else:
                            x[..., 0] = np.inf

            with self.subTest(kind=kind):
                line, report = self.measure(damage)
                self.assertFalse(line.passed, line)
                if kind == "exchange":
                    self.assertEqual(report["same"], 0)
                else:
                    self.assertEqual(report["same"], report["drafts"])
                if kind == "overflow":
                    self.assertIsNone(report["mean_tv"])
                elif kind == "limit":
                    self.assertEqual(report["mean_tv"], 0.)
                else:
                    expected = dict(exchange=.75869, sharpen=.23943, flatten=.75228)
                    self.assertAlmostEqual(report["mean_tv"], expected[kind], places=5)

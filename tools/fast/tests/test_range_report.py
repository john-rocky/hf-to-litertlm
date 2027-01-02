"""Follow a partial check through its measurements and the final verdict."""
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Record
from unittest.mock import patch

import numpy as np

from fast import check_isolated, check_sums, check_texts, check_written, coverage, read_hf, report, second_round
from fast.check_file import Line
from fast.check_product_range import Ranges
from fast.errors import Refused
from fast.half_products import ROLES
from test_original import write_original
from test_range_cost import Random, WIDTH


class Range(unittest.TestCase):
    def test_partial_sweep(self):
        with patch("test_range_cost.N", 128):
            model = Random(False)
        model.embeddings[:] = 0
        model.embeddings[:, 1] = 1
        model.embeddings[100, :2] = .6, .4
        model.weights["embed"] = Record(rows=lambda i, n: model.embeddings[i:i+n])
        for name, matrix in model.weights.items():
            if name != "embed":
                matrix.x[:] = 0
        model.weights["1.q"].x[0, 0] = 30000
        vocabulary = Record(numbers={}, special={}, beginning=[])
        # One layer of every token, then the whole decoder on the chosen tokens.
        work = 128 * (4 * WIDTH + 4 + 3 * WIDTH * 2) * WIDTH
        with (patch.object(check_isolated, "Numbers", return_value=model),
              patch.object(check_isolated, "Vocabulary", return_value=vocabulary)):
            with patch.object(check_isolated, "WORK", work):
                sample = check_isolated.examine(None, model, ROLES, 1)
            full = check_isolated.examine(None, model, ROLES, 1)
        self.assertEqual((sample["all_through"], sample["full"]), (1, 32))
        self.assertEqual(full["token"], 100)
        measured = Ranges(model)
        measured.record("q", write=np.zeros(1))
        measured.isolated = sample
        line = measured.line()
        summary = coverage.summarize({"checks": [dict(name="range", passed=line.passed, **line.details)]}, status="passed")
        self.assertIn("96 tokens stopped after 1 of 48 layers", summary["lines"][-1])
        measured.isolated = full
        self.assertFalse(measured.line().passed)
        self.assertGreater(full["largest"], 65504)
        measured.isolated = dict(full, largest=20000)
        self.assertIn("Warning", measured.line().sentence)

    def test_whole_prompt_measured(self):
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool:
            original = read_hf.read_model(write_original(Path(folder), "llama"), 256)
            ranges = Ranges(original)
            bank = original.weights

            def rows(name):
                return bank[name].rows(0, bank[name].shape[0])

            check_texts.chances(original, rows, lambda ids: rows("embed")[ids], [[1, 2, 3, 4]],
                                pool, lambda _: None, answers=[(2, 3)], ranges=ranges)
            self.assertEqual(ranges.tokens, 4)

    def test_second_wording_and_short_text(self):
        original = Record(config=Record(cache=256, vocab=8, hidden=64, learned_positions=0))
        ranges = Ranges(Record(config=Record(blocks=(), activation="silu")))
        products = Record(file=Record(sections=[]))
        cut = [[0] * 40, [0]] + [([1, 2], 1, 2)] * 120 + [([3, 2], 1, 2)] * 120

        def read(original, rows, embed, tokens, *args, ranges=None, answers=()):
            if ranges:
                ranges.record("q", write=np.array([70000 if tokens[-1][0] == 3 else 1]))
            prose = [[0.] * 39] if len(tokens) > len(answers) else []
            return prose + [[int(t[0] == 3) * 2] for t in tokens[-len(answers):]]

        with (patch.object(check_texts, "TEXTS") as samples, patch("fast.check_original.in_own_process", return_value=(cut, None)),
              patch.object(check_texts, "tables", return_value=[None]), patch("fast.check_rounding.finer", return_value=""),
              patch.object(check_texts, "chances", read)):
            samples.read_text.return_value = json.dumps([["a", "long"], ["b", "short"]])
            rows = dict(check_texts.readings(None, original, products, 1, True, True, ranges=ranges))
        self.assertEqual(rows["sums"].details["asked"], "the whole line")
        self.assertFalse(ranges.line().passed)
        self.assertEqual(rows["texts"].details["short_texts"], 1)
        summary = coverage.summarize({"checks": [dict(name="texts", passed=True, **rows["texts"].details)]}, status="passed")
        self.assertIn("1 too short", summary["lines"][-1])


class Reports(unittest.TestCase):
    def test_random_output_sample(self):
        choice = {"4": {"kl": .1}, "8": {"kl": .01}, "bits": 4, "positions": 127,
                  "sample": "random", "kl_saved": .09, "threshold": .15}
        result = coverage.summarize({}, status="passed", writer={"output_choice": choice})
        self.assertIn("random tokens", "\n".join(result["lines"]))
        self.assertIn("substitutes", result["lines"][-1])

    def test_inconclusive(self):
        line = check_sums.judge(list(check_sums.questions()), [False] * 120, [False] * 120)
        test = {"checks": [dict(name="sums", passed=line.passed, **line.details)]}
        result = coverage.summarize(test, status="passed")
        self.assertEqual(result["inconclusive"], ["sums"])
        self.assertIn("Inconclusive sums", result["lines"][-1])
        self.assertNotIn("on a CPU", result["lines"][-1])
        failed = coverage.summarize(test, status="failed")
        self.assertIn("answers (checks stopped early)", failed["lines"][-1])

    def test_answers_stopped_or_failed(self):
        early = coverage.summarize({}, status="failed", writer={"same_weights": {"same": False}})
        self.assertIn("answers", early["lines"][-1])
        result = coverage.summarize({"checks": [dict(name="answers", passed=False)]}, status="failed")
        self.assertNotIn("answers", result["lines"][-1])

    def test_plain_decoder_does_not_count_as_gpu_answers(self):
        rows = [dict(name="answers", passed=True, backend="plain", answers=["answer"]),
                dict(name="opens", passed=True, opened=True, adapter={"software": False})]
        result = coverage.summarize({"checks": rows}, status="passed")
        self.assertIn("open check only", result["lines"][-1])

    def test_waiting_for_hardware(self):
        args = Record(command="model", bits=8, no_gpu=False, no_test=False, no_sums=False, threads=1)
        saved = {"form": {"decode": {"products": "fp16"}}}
        original = Record(config=Record(parts=(), channels_apart=False), kind=None)
        clock = Record(stop=lambda _: None, parts={"opens": 0.})
        soft = Line(True, "software", dict(opened=True, adapter={"software": True}))
        with (patch.object(check_written, "compare", return_value=dict(same=True, before=dict(matrices=1))),
              patch.object(check_written, "checks", return_value=[]), patch.object(check_written, "opens_alone", return_value=soft),
              patch.object(check_written, "reason_not_to_ask", return_value=None), redirect_stdout(io.StringIO())):
            passed = check_written.test(args, None, {}, None, original, saved, clock, False, graph=None)
        self.assertIsNone(passed)
        coverage.finish(saved, args, passed, tell=None)
        self.assertFalse(saved["test"]["finished"])
        self.assertIn("needs a real GPU", saved["coverage"]["lines"][-1])

    def test_failed_retry(self):
        line = dict(name="limits", passed=False, faults=[{"part": "prompt"}])
        saved = dict(output={"path": "first"}, test={"checks": [line]})
        clock = Record(total=lambda: 1, parts={}, memory={})
        with (patch.object(second_round.attention_scores, "rebuild", side_effect=Refused("bad graph")),
              patch.object(second_round.os, "remove") as remove, redirect_stdout(io.StringIO())):
            self.assertFalse(second_round.second_round(Record(), line, None, None, saved, clock, None))
        self.assertIn("bad graph", saved["why_not"])
        remove.assert_not_called()
        self.assertEqual(saved["first_round"]["exit"], 1)

    def test_half_copy_space(self):
        container = Record(source=Record(size=100), sections=[])
        old = Record(container=container, section=Record(items={}), matrices={})
        plan = Record(old=old, own_memory=lambda: 1, output_bytes=lambda: 120, form={"decode": {"kimi_products": "fp16"}})
        self.assertEqual(report.needs(plan)["with_test"]["estimated_peak_disk_bytes"], 240)
        old.section.items.update(kimi_products="fp16")
        self.assertEqual(report.needs(plan)["with_test"]["estimated_peak_disk_bytes"], 340)

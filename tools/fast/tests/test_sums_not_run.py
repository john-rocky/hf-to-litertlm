"""A question that does not fit gives no evidence about arithmetic."""
from types import SimpleNamespace
from unittest.mock import patch

from fast import check, check_sums, check_texts, check_written
from fast.check_file import Line
from tests import tiny_file
from tests.test_original import Folder
from tests.test_repairs import write_report


class Skipped(Folder):
    def test_no_questions(self):
        for limit in (32, check_texts.LONGEST):
            with self.subTest(limit=limit):
                cut = [([1] * (limit + 1), 1, 2)] * 240  # each question in two wordings
                original = SimpleNamespace(config=SimpleNamespace(cache=limit, learned_positions=0))
                file = SimpleNamespace(sections=[], only_on_a_gpu=False, path="new", decoder=SimpleNamespace(slots=lambda: limit))
                with patch("fast.check_original.in_own_process", return_value=(cut, None)), patch.object(check_texts, "chances") as read:
                    result = dict(check_texts.readings("new", original, SimpleNamespace(file=file), 1, False, True))["sums"]
                    read.assert_not_called()
                self.assertIsNone(result.passed)
                self.assertEqual(result.details["questions"], 0)
                self.assertEqual(result.details["status"], "not run")
                self.assertIn("no question", result.sentence.lower())

    def test_reports_and_name(self):
        old, new = (self.folder / name for name in ("old.litertlm", "new.litertlm"))
        _, _, line = check_sums.bounded(list(check_sums.questions()), [([1] * 401, 1, 2)] * 120, 400)
        written, name = write_report(new, "sums", line)
        self.assertEqual(name, str(new))
        self.assertTrue(new.is_file())
        tiny_file.write_tiny_file(old)
        tiny_file.write_tiny_file(new)
        with patch.object(check, "_lines", return_value=[("sums", line)]):
            tested = check.test_report(old, new, threads=1, no_gpu=True, tell=lambda _: None)
        self.assertEqual(tested["exit"], 0)
        for report in (written, tested):
            self.assertEqual(report["not_run"], ["sums"])
            self.assertEqual(report["inconclusive"], [])
            self.assertIsNone(report["checks"][0]["passed"])
            self.assertIn("sums did not run", report["verdict"])

    def test_empty_answers(self):
        _, _, skipped = check_sums.bounded(list(check_sums.questions()), [([1, 2], 2, 2)] * 120, 80)
        self.assertIsNone(skipped.passed)
        self.assertIn("no answer token", skipped.sentence)
        self.assertEqual(skipped.details["questions"], 0)

    def test_later_failure(self):
        weak = check_sums.judge(list(check_sums.questions()), [False] * 120, [False] * 120)
        for line, key in ((weak, "inconclusive"), (check_sums.not_run("GPU only"), "not_run")):
            with self.subTest(key=key), patch.object(check_written, "ends_told", return_value=[("sums", line), ("opens", Line(False, "failed"))]):
                written, _ = write_report(self.folder / f"{key}.litertlm", "sums", line)
                self.assertFalse(written["passed"])

    def test_bad_predictions(self):
        cases = list(check_sums.questions())
        cut = [([1, 2], 1, 2)] * len(cases)
        for faulty in ([], [-1]):
            result = check_sums.result(cases, cut, [[2] for _ in cases], [faulty for _ in cases])
            self.assertIs(result.passed, False)

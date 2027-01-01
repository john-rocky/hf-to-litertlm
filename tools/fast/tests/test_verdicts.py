"""When the short sums judge a file and when they leave it open."""
from types import SimpleNamespace
from unittest.mock import patch

from fast import check_sums, check_texts
from tests.test_original import Folder
from tests.test_repairs import write_report


class Verdicts(Folder):
    def test_cap(self):
        products = SimpleNamespace(file=SimpleNamespace(sections=[], only_on_a_gpu=False, path="new", rounding="plain"))
        for count in (59, 60):
            cut = [([1] * (400 if i < count else 401), 1, 2) for i in range(120)] * 2  # each question in two wordings
            with (self.subTest(count=count),
                  patch("fast.check_original.in_own_process", return_value=(cut, None)),
                  patch.object(check_texts, "tables", return_value=[None]),
                  patch.object(check_texts, "chances", side_effect=lambda *a, **k: [[1] for _ in a[3]]) as read):
                line = dict(check_texts.readings("new", None, products, 1, False, True))["sums"]
                self.assertEqual(line.details["questions"], count)
                self.assertEqual(line.details["left_out"], 120 - count)
                if count < 60:
                    read.assert_not_called()
                    self.assertFalse(line.details["shown"])
                    self.assertIn("60", line.sentence)
                else:
                    self.assertEqual(read.call_count, 2)
                    self.assertEqual(line.details["tokens"], count * 400)
                    self.assertTrue(line.passed)

    def test_unproven(self):
        path = self.folder / "new.litertlm"
        line = check_sums.judge(list(check_sums.questions()), [True] * 29 + [False] * 91, [False] * 120)
        report, name = write_report(path, "sums", line)
        # With only 29 correct answers, the original cannot establish a passing score.
        self.assertTrue(report["passed"])
        self.assertEqual(report["inconclusive"], ["sums"])
        self.assertIn("inconclusive", report["verdict"])
        self.assertEqual(name, str(path))
        self.assertTrue(path.is_file())

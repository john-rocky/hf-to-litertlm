"""Score the right number when only the old file copied it."""
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402

from fast import check_answers as answers  # noqa: E402
from fast.check_stopped import Stopped  # noqa: E402

TASKS = (
    *(task for task, _ in answers.SENTENCES), answers.CHAT[0],
    "a number of 24 digits, 97 tokens", "a second number of 24 digits, 490 tokens", "a third number of 24 digits, 901 tokens",
)
NUMBERS = {n: (f"The serial number is {str(n) * 24}.\nThe serial number is", str(n) * 24) for n in (4, 5, 6)}


class SecondLook(unittest.TestCase):
    def compare(self, lost, *scores, old_on_cpu=False, still_wrong=()):
        """The old reply begins with a space for the first number only."""
        wrong = sorted((*lost, *still_wrong))
        mine = {task: (False, " wrong" if n == 5 else "wrong") if n in wrong else (True, "right") for n, task in enumerate(TASKS)}
        old = {TASKS[n]: (n in lost, (" " if n == 4 else "") + (NUMBERS[n][1] if n in NUMBERS else "right")) for n in wrong}
        mine[answers.NUMBERS] = {TASKS[n]: pair for n, pair in NUMBERS.items()}
        old[answers.NUMBERS] = {TASKS[n]: NUMBERS[n] for n in wrong if n in NUMBERS}
        if old_on_cpu:
            mine["chances"] = old["chances"] = (True, [-1.0])
        runs = [(mine, None, None), (old, None, None)]
        for result in scores:
            if isinstance(result, str):
                runs.append((None, result, None))
            else:
                runs.append(({TASKS[n]: (True, vector) for n, vector in result.items()}, None, None))

        backend, graphs, extra = ("gpu", (), answers.CHANCES) if old_on_cpu else ("cpu", None, "")
        expected = [mock.call("new", 1024, backend, 2, answers.ALL + extra, graphs), mock.call("old", 1024, "cpu", 2, "".join(map(str, wrong)) + extra, [])]
        if scores:
            wanted = {TASKS[n]: (NUMBERS[n][0], (" " if n == 4 else "") + NUMBERS[n][1]) for n in lost}
            expected.extend([mock.call("new", 1024, backend, 2, wanted, graphs), mock.call("old", 1024, "cpu", 2, wanted, [])][:len(scores)])
        with mock.patch.object(answers, "_ask", side_effect=runs) as ask:
            line = answers.compare_answers("old", "new", 1024, backend, 2, old_on_cpu=old_on_cpu)
        self.assertEqual(ask.call_args_list, expected)
        json.dumps(line.details, allow_nan=False)
        return line

    def test_one_wrong_digit_with_close_scores(self):
        line = self.compare((4,), {4: [-1.0] * 24 + [-0.79]}, {4: [-1.01] * 24 + [-0.48]}, still_wrong=(5,))
        self.assertTrue(line.passed, line.sentence)
        self.assertIn(f"the old file gets this one right: {TASKS[4]}", line.sentence)
        self.assertIn("but both files find the right number about as likely (logarithms 0.022 apart for the average token, 0.31 at most; limits 0.1 and 1)", line.sentence)
        first, second = line.details["tasks"][4:6]
        self.assertFalse(first["right"])
        self.assertAlmostEqual(first["apart"], (24 * 0.01 + 0.31) / 25)
        self.assertAlmostEqual(first["apart_at_most"], 0.31)
        self.assertEqual(first["limit"], answers.APART)
        self.assertNotIn("apart", second)

    def test_each_lost_number_has_to_be_close(self):
        for lost in ((5,), (4, 5), (5, 6)):
            with self.subTest(lost=lost):
                mine = {n: [-2.3 if n == 5 else -0.85] * (25 if n == 4 else 24) for n in lost}
                old = {n: [-0.8] * len(mine[n]) for n in lost}
                line = self.compare(lost, mine, old)
                self.assertFalse(line.passed, line.sentence)
                self.assertIn(f"the old file gets this one right: {TASKS[5]}", line.sentence)
                self.assertIn("and the two files do not find the right number as likely (logarithms 1.5 apart for the average token, 1.5 at most", line.sentence)
                checked = [task for task in line.details["tasks"] if "apart" in task]
                self.assertEqual([task["task"] for task in checked], [TASKS[n] for n in lost])
                for n, task in zip(lost, checked):
                    self.assertAlmostEqual(task["apart"], 1.5 if n == 5 else 0.05)
                    self.assertEqual(task["limit"], answers.APART)

    def test_two_close_numbers_pass_at_the_limit(self):
        line = self.compare((5, 6), {5: [-answers.APART], 6: [-0.02]}, {5: [0], 6: [0]})
        self.assertTrue(line.passed, line.sentence)
        self.assertEqual(line.sentence.count("both files find the right number about as likely"), 2)

    def test_a_fault_at_one_token(self):
        """The average is 0.05."""
        line = self.compare((4,), {4: [-1.0] * 24 + [-1.73]}, {4: [-1.0] * 24 + [-0.48]})
        self.assertFalse(line.passed, line.sentence)
        self.assertIn("logarithms 0.05 apart for the average token, 1.2 at most; limits 0.1 and 1)", line.sentence)

    def test_no_comparable_scores(self):
        for bad in ([float("nan")] * 24, [float("inf")] * 24, [-1.0], []):
            with self.subTest(bad=bad):
                line = self.compare((5,), {5: bad}, {5: [-1.0] * 24})
                self.assertFalse(line.passed, line.sentence)
                self.assertIn("(no scores that can be compared)", line.sentence)
                self.assertIsNone(line.details["tasks"][5]["apart"])

    def test_lost_sentences_and_chat_fail_without_scoring(self):
        for lost in ((0,), (3,), (3, 4)):
            with self.subTest(lost=lost):
                line = self.compare(lost)
                self.assertFalse(line.passed, line.sentence)
                self.assertTrue(line.sentence.endswith(f"the old file gets this one right: {TASKS[lost[0]]} (the new one says 'wrong')"))

    def test_scoring_error_or_stop(self):
        for error in ("INVALID_ARGUMENT: cannot score", Stopped("RESOURCE_EXHAUSTED: out of memory"), Stopped("DEADLINE_EXCEEDED: late"), Stopped("exit -9")):
            for path, results in (("new", (error,)), ("old", ({4: [-1.0] * 25}, error))):
                with self.subTest(error=error, path=path):
                    line = self.compare((4,), *results)
                    self.assertFalse(line.passed)
                    self.assertEqual(line.details.get("finished", True), not isinstance(error, Stopped))
                    self.assertIn(f"the old file gets this one right: {TASKS[4]}", line.sentence)
                    self.assertIn(f"{path} file", line.sentence)
                    self.assertIn(error, line.sentence)

    def test_the_old_file_on_a_cpu_uses_far(self):
        for distance, passed in ((0.3, True), (answers.FAR, True), (0.5, False)):
            with self.subTest(distance=distance):
                line = self.compare((5,), {5: [-distance]}, {5: [0]}, old_on_cpu=True)
                self.assertEqual(line.passed, passed, line.sentence)
                self.assertIn(f"logarithms {distance:g} apart for the average token, {distance:g} at most; limits 0.4 and 4)", line.sentence)
                self.assertEqual(line.details["tasks"][5]["limit"], answers.FAR)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_the_released_runtime_scores_each_token(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tiny.litertlm"
        tiny_file.write_tiny_file(path, cache=2048, prompts=(1024, 256, 64, 4))
        found, error, _ = answers._ask_once(path, 1024, "cpu", 2, "4", None)
        self.assertIsNone(error)
        task = answers.THROUGH + "prefill_1024"
        text, number = found[answers.NUMBERS][task]
        self.assertIn(number, text)
        wanted = {task: (text, number), "with a space": (text, " " + number)}
        first, error, _ = answers._ask_once(path, 1024, "cpu", 2, wanted, None)
        self.assertIsNone(error)
        again, error, _ = answers._ask_once(path, 1024, "cpu", 2, wanted, None)
        self.assertIsNone(error)
        self.assertEqual(first, again)
        self.assertEqual(len(first[task][1]), 24)
        self.assertEqual(len(first["with a space"][1]), 25)
        self.assertTrue(all(math.isfinite(value) for _, values in first.values() for value in values))


if __name__ == "__main__":
    unittest.main()

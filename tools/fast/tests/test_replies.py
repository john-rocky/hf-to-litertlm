"""The line "replies": which replies the original has to read, and what it has to say about them."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast import check_replies  # noqa: E402


class Replies(unittest.TestCase):
    def test_what_repeats_itself(self):
        plain = ("To find the total number of apples, we first look at how many Ada has. She starts with 45 and buys 12 more, which "
                 "gives 57. Then she gives 5 of them to Ben, so we take")
        for text, again in (
            (plain, False),
            ("**Step 1:** 45 + 12 = 57\n**Step 2:** 57 - 5 = 52\n\n**Answer:** Ada has 52 apples now.", False),
            ("First we add.\n\n" + "CD" * 60, True),
            ("We have " + "apples " * 20, True),
            (plain[:60] + " of the" * 30 + " and so", True),
            ("!" * 64, True),
            ("0" * 64, True),
            ("\n" * 64, True),
            ("The answer is 12. " * 8, True),
            ("0 0 0", False),
            (plain + " 5" * 14, True),  # a good beginning does not hide it
            (plain + "\n" * 12, False),
            (plain + " " * 24, False),
            (plain + "\n" + "-" * 30, False),
            (plain + " 0.33333333333333333333333", False),
            (plain + " 1,000,000,000,000,000,000", False),
            (plain + " 3" * 30, True),
            (plain + " and then Ada gives five more of them to Ben" * 3, True),
            ("| step | apples |\n|------|--------|\n| has  | 45     |\n| buys | 12     |\n| gives | 5     |\n| now  | 52     |", False),
        ):
            with self.subTest(text):
                self.assertEqual(check_replies.repeats(text), again)

    def test_the_questions_differ(self):
        asked = [check_replies.question(n) for n in range(check_replies.QUESTIONS)]
        self.assertEqual(len(set(asked)), len(asked))
        self.assertEqual(asked, [check_replies.question(n) for n in range(check_replies.QUESTIONS)])
        self.assertFalse(any("{" in q for q in asked))

    def line(self, chances, error=None, asked=150, beginning=(), again=()):
        def reply(n, text):
            return {"n": n, "text": text, "prompt": [1, 2], "tokens": [3], "ends": [9], "token_count": 4}

        found = [asked, [reply(n, text) for n, text in enumerate(again)]] + [reply(n, f"no {n}") for n in range(len(chances))]
        with (mock.patch("fast.check_original.in_own_process", return_value=(None if error else found, error)),
              mock.patch("fast.check_file.File"), mock.patch("fast.check_rounding.finer", return_value=", or more scales"),
              mock.patch("fast.check_text.Vocabulary", return_value=mock.Mock(beginning=list(beginning))),
              mock.patch.object(check_replies, "least_chance", side_effect=chances) as self.read):
            return check_replies.compare_replies("file", None, 1)

    def test_the_original_decides(self):
        self.assertTrue(self.line([]).passed)
        self.assertTrue(self.line([-2.0] * 20).passed)  # its own way to answer
        self.assertTrue(self.line([-25.0, -15.0]).passed)
        line = self.line([-25.0, -3.0, -21.0])
        self.assertFalse(line.passed)
        self.assertIn("of 150 short replies 0 repeat themselves (allowed: 5), and 2 of the 3 that the original read are not in its way", line.sentence)
        self.assertEqual(len(line.details["broken"]), 2)
        self.assertTrue(self.line([-2.0], again=["5 5 5"] * 5).passed)
        line = self.line([-2.0], again=["5 5 5"] * 6)
        self.assertFalse(line.passed)
        self.assertIn("'5 5 5'; '5 5 5'; '5 5 5'. Give talks like these with --text, or more scales", line.sentence)
        self.assertFalse(self.line([], "it crashed").passed)
        nothing = self.line([], asked=0)
        self.assertEqual((nothing.passed, nothing.details["shown"]), (True, False))

    def test_the_token_in_front_stands_there_once(self):
        for beginning, prompt in (([], [1, 2]), ([7], [7, 1, 2]), ([1], [1, 2])):
            self.line([-2.0], beginning=beginning)
            self.assertEqual(self.read.call_args.args[1], prompt)

    def with_counts(self, replies, beginning=(), ends=(9,)):
        found = [len(replies), []] + [
            {"n": n, "text": f"reply {n}", "prompt": prompt, "tokens": [3] * size, "ends": list(ends), "token_count": count}
            for n, (prompt, size, count) in enumerate(replies)
        ]
        with (mock.patch("fast.check_original.in_own_process", return_value=(found, None)),
              mock.patch("fast.check_file.File"),
              mock.patch("fast.check_text.Vocabulary", return_value=mock.Mock(beginning=list(beginning))),
              mock.patch.object(check_replies, "least_chance", return_value=-2.0) as read):
            return check_replies.compare_replies("file", None, 1), read.call_args_list

    def test_retaken_tokens_must_match_one_prompt_count_for_all_replies(self):
        for extra in (0, 1):
            with self.subTest(extra=extra):
                replies = [([1, 2], 2, 5 + extra), ([7, 1, 2], 2, 5 + extra), ([1, 2], 2, 6 - extra)]
                capped = [([1, 2], check_replies.WORDS - 2 + 2 * extra, 2 + extra + check_replies.WORDS)] * 3
                line, read = self.with_counts(replies + capped, [7])
                self.assertEqual([call.args[1] for call in read], [[7, 1, 2]] * 2)
                self.assertEqual(line.details["not_the_same_tokens"], 1)
                self.assertEqual(line.details["not_ended"], 3)
                self.assertIn("this part tells little", line.sentence)
                self.assertNotIn("0 ended", line.sentence)

    def test_long_and_short_replies_are_read(self):
        replies = [([1, 2], size, 3 + size) for size in reversed(range(check_replies.JUDGED + 6))]
        line, read = self.with_counts(replies)
        lengths = [len(call.args[2]) for call in read]
        self.assertEqual(len(lengths), check_replies.JUDGED)
        self.assertEqual((min(lengths), max(lengths)), (0, len(replies) - 1))
        self.assertLessEqual(max(b - a for a, b in zip(lengths, lengths[1:])), 2)
        self.assertEqual(line.details["ended_but_not_read"], 6)
        self.assertIn("6 more ended and are not read", line.sentence)
        self.assertNotIn("after 64 tokens", line.sentence)

    def test_the_least_likely_token(self):
        scores = np.log(np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5], [0.9, 0.09, 0.01]], "f4"))
        with mock.patch("fast.check_agreement.next_scores", return_value=scores) as asked:
            self.assertAlmostEqual(check_replies.least_chance(None, [0, 0], [0, 1], [], 1), np.log(0.1), places=5)
            self.assertAlmostEqual(check_replies.least_chance(None, [0, 0], [0, 1], [2], 1), np.log(0.01), places=5)  # the end is what surprises
            self.assertAlmostEqual(check_replies.least_chance(None, [0, 0], [0, 1], [0, 2], 1), np.log(0.1), places=5)
            self.assertAlmostEqual(check_replies.least_chance(None, [0, 0, 0, 0], [], [2], 1), np.log(0.01), places=5)  # an empty reply
        self.assertEqual(asked.call_args_list[0].args[1], [0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()

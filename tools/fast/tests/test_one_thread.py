"""A CPU that does not give the same bits twice when it works with several threads: a difference counts only if it is there with one thread
too. A pretended runtime; no download; under a second.

    python -m unittest tests.test_one_thread        or        python tests/test_one_thread.py"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast import run_inplace  # noqa: E402
from fast.errors import Refused  # noqa: E402

BIT = 2**-24


def answers(shift=0.0, text="Rome."):
    """What one run tells."""
    return [{"question": "What is the capital of Italy?", "tokens": 7, "prompt": 12, "answer": text}, {"question": "a long text", "graph": "", "tokens": 1, "prompt": 40, "answer": (-1.25 + shift).hex()}]


def states(sign, signature="prefill_4"):
    return [{"signature": signature, "outputs": {"kv_cache_k_0": sign}, "end": 4, "changed": 1, "finite": True, "made_up": []}]


class OneThread(unittest.TestCase):
    def compare(self, function, threads, runs):
        """`runs` gives {(file, threads): what the run tells}."""
        self.ran = []

        def lines_of(command, path, used, turned=()):
            self.ran.append((path, used))
            return runs[path, used]

        alike = lambda a, b: a == b
        alike.lost = ""
        with mock.patch.object(run_inplace, "lines_of", lines_of), mock.patch("fast.stop_list.returned", lambda old, new: alike):
            return function("old", "new", threads)

    def test_equal_with_several(self):
        for function, line in ((run_inplace.same_answers, answers()), (run_inplace.same_states, states("a"))):
            result = self.compare(function, 4, {("old", 4): line, ("new", 4): line})
            self.assertEqual((result["passed"], result["threads"], len(self.ran)), (True, 4, 2))
            self.assertNotIn("one thread", result["what"])

    def test_equal_with_one(self):
        """With several threads the scores are far apart, or a text is another one; with one thread all bits are the same."""
        for other in (answers(BIT), answers(0.045), answers(text="Milan.")):
            result = self.compare(run_inplace.same_answers, 4, {("old", 4): answers(), ("new", 4): other, ("old", 1): answers(), ("new", 1): answers()})
            self.assertEqual((result["passed"], result["threads"]), (True, 1))
            self.assertIn("compared with one thread, because with 4 this CPU does not give the same bits twice", result["what"])
        result = self.compare(run_inplace.same_states, 8, {("old", 8): states("a"), ("new", 8): states("b"), ("old", 1): states("c"), ("new", 1): states("c")})
        self.assertEqual((result["passed"], result["threads"]), (True, 1))
        self.assertIn("because with 8 this CPU", result["what"])

    def test_different_with_one(self):
        for other in (answers(BIT), answers(0.05), answers(text="Milan.")):
            with self.assertRaisesRegex(Refused, "gives another answer to"):
                self.compare(run_inplace.same_answers, 4, {("old", 4): answers(), ("new", 4): other, ("old", 1): answers(), ("new", 1): other})
            self.assertEqual(self.ran, [("old", 4), ("new", 4), ("old", 1), ("new", 1)])
        for other, why in ((states("b"), "gives other numbers"), (states("a", "prefill_8"), "the same graphs"), ([], "the same number of results")):
            with self.assertRaisesRegex(Refused, why):
                self.compare(run_inplace.same_states, 4, {("old", 4): states("a"), ("new", 4): other, ("old", 1): states("a"), ("new", 1): other})

    def test_asked_for_one(self):
        """Then there is nothing to try again."""
        with self.assertRaisesRegex(Refused, "gives another answer to"):
            self.compare(run_inplace.same_answers, 1, {("old", 1): answers(), ("new", 1): answers(BIT)})
        self.assertEqual(len(self.ran), 2)


if __name__ == "__main__":
    unittest.main()

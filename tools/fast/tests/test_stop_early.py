"""`ask --against` stops only where `compare` could not have said anything but BELOW. Run with python -m unittest tests.test_stop_early."""
import json
import random
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from fast import asking, questions, right, stop_early
from fast.beside import by_signs
from fast.errors import Unusable
from tests import test_asking

COUNT = 130  # 100 calculations with two digits, 30 with three


class Early(unittest.TestCase):
    reply = test_asking.Asking.reply

    def setUp(self):
        test_asking.Asking.setUp(self)
        self.rows = questions.questions(["sums"], COUNT)
        self.plan = [asking.for_replies(row) | test_asking.ask_prompt.record(row["question"], 20) for row in self.rows]
        self.wrong = set()

    @contextmanager
    def engine(self, path, settings):
        self.starts += 1

        def groups(start, order=None):
            return ([self.reply(index) | ({"text": "0"} if index in self.wrong else {})] for index in (order or range(COUNT))[start:])

        yield SimpleNamespace(ready={"ready": self.plan, **questions.digests(self.rows), "dated": False}, gpu=None, groups=groups)

    def ask(self, name, **options):
        with mock.patch.object(asking, "version", return_value="0.21.0"):
            rows = asking.ask(self.file, self.out.with_name(name), ["sums"], first=COUNT, cpu=True, **options)
        return self.out.with_name(name), rows

    def test_a_lost_file_stops(self):
        reference, _ = self.ask("reference")
        self.wrong, self.calls, report = set(range(100, 112)), [], {}
        path, rows = self.ask("new", against=reference, report=report)
        self.assertEqual(self.calls, list(range(100, 106)))  # six losses and no win give p 0.03
        self.assertEqual((len(rows), report["stopped"], report["of"]), (6, 6, COUNT))
        self.assertIn("sums lost 6 answers", json.loads(path.read_text().splitlines()[-1])["why"])
        with self.assertRaisesRegex(Unusable, "ends after 6 questions"):
            right.load(path)

    def test_a_good_file_is_asked_everything(self):
        """The order differs and the digests do not, so `compare` takes the pair."""
        reference, _ = self.ask("reference")
        self.wrong, self.calls = {3, 104}, []
        path, rows = self.ask("new", against=reference)
        self.assertEqual(self.calls, [*range(100, COUNT), *range(100)])
        before, now = right.load(reference), right.load(path)
        self.assertEqual(before[0]["prompts_sha256"], now[0]["prompts_sha256"])
        found, paired = right._check(before, now, dict(look_at=[], prompt_differences=0, prompt_token_differences=0, asked_first={}))
        self.assertEqual((found, len(paired), sum(b["right"] for _, b in paired)), ([], COUNT, COUNT - 2))

    def test_a_runtime_that_fails_again_and_again(self):
        """In a choice of forms single errors count as wrong replies. With more than one in a hundred the form has lost, and nothing is gained by 2,000 more."""
        import os

        reference, _ = self.ask("reference")
        real = self.reply
        self.reply = lambda index: real(index) | ({"text": "", "error": "no reply"} if index >= 100 else {})
        with mock.patch.dict(os.environ, FAST_ASK_DAY="2027-01-01"):
            path, rows = self.ask("new", against=reference)
            self.assertEqual(len(rows), asking.BREAKS + 1)
            self.assertIn("The runtime failed on 4 of 4 replies", json.loads(path.read_text().splitlines()[-1])["why"])
            self.reply = lambda index: real(index) | {"text": "", "error": "no reply"}
            with self.assertRaisesRegex(Unusable, "The runtime failed on 4 of 4 replies"):
                self.ask("alone")

    def test_wrong_answers_of_the_reference_keep_it_going(self):
        self.wrong = set(range(20))
        reference, _ = self.ask("reference")
        self.wrong, self.calls = set(range(100, 112)), []
        _, rows = self.ask("new", against=reference)
        self.assertEqual(len(rows), COUNT)  # twenty wins could still come, and they did

    def test_resume(self):
        reference, _ = self.ask("reference")
        self.wrong, self.error = set(range(100, 112)), None
        real = self.reply

        def stop(index):
            if index == 103:
                raise KeyboardInterrupt
            return real(index)

        with mock.patch.object(self, "reply", stop), self.assertRaises(KeyboardInterrupt):
            self.ask("new", against=reference)
        self.calls = []
        _, rows = self.ask("new", against=reference)
        self.assertEqual((self.calls, len(rows)), ([103, 104, 105], 6))

    def test_a_stop_just_before_the_last_line(self):
        reference, _ = self.ask("reference")
        self.wrong, save = set(range(100, 112)), asking._save

        def killed(stream, row):
            if "stopped" in row:
                raise KeyboardInterrupt
            save(stream, row)

        with mock.patch.object(asking, "_save", killed), self.assertRaises(KeyboardInterrupt):
            self.ask("new", against=reference)
        self.calls = []
        path, rows = self.ask("new", against=reference)
        self.assertEqual((self.calls, len(rows)), ([], 6))
        self.assertEqual([set(json.loads(line)) for line in path.read_text().splitlines()[7:]], [{"stopped", "of", "why"}])

    def test_durable_stop(self):
        reference, _ = self.ask("reference")
        self.wrong = set(range(100, 112))
        path, _ = self.ask("new", against=reference)
        before = path.read_bytes()
        path.rename(path.with_suffix(".part"))
        self.calls.clear()
        self.ask("new", against=reference)
        self.assertEqual((self.calls, path.read_bytes()), ([], before))

    def test_wrong_backend(self):
        reference, _ = self.ask("reference")
        head, *rest = reference.read_text().splitlines()
        reference.write_text("\n".join([json.dumps(json.loads(head) | {"backend": "gpu"}), *rest]))
        self.wrong = set(range(100, 112))
        path, rows = self.ask("new", against=reference)
        self.assertEqual(len(rows), COUNT)
        self.assertEqual(right.verdict(right.load(reference), right.load(path))["word"], "VOID")

    def test_no_visible_answer(self):
        reference, _ = self.ask("reference")
        self.cut = self.wrong = set(range(COUNT))
        path, rows = self.ask("new", against=reference)
        self.assertEqual(len(rows), COUNT)
        self.assertEqual(right.verdict(right.load(reference), right.load(path))["word"], "VOID")

    def test_other_questions(self):
        reference, _ = self.ask("reference")
        with self.assertRaisesRegex(Unusable, "the same sets"), mock.patch.object(asking, "version", return_value="0.21.0"):
            asking.ask(self.file, self.out, ["sums"], first=4, cpu=True, against=reference)
        self.assertRaisesRegex(Unusable, "packaged", asking.ask, "some/model", self.out, ["sums"], against=reference)


class Rule(unittest.TestCase):
    def test_no_file_stops_that_could_still_pass(self):
        """At the stop the best possible rest is BELOW, and one question earlier it was not."""
        draw, stops = random.Random(5), 0
        for _ in range(300):
            good, bad, size = draw.choice((.6, .9, .99)), draw.choice((.5, .85, .95, .99)), 200
            old = [{"set": "sums", "id": f"sums-{i}", "right": draw.random() < good} for i in range(size)]
            new = [row | {"right": draw.random() < (bad if row["right"] else .3)} for row in old]
            with mock.patch.object(stop_early, "load", return_value=({"sets": ["sums"], "first": None}, old)):
                watch = stop_early.Against("x", ["sums"], None)
            stop = next((i for i, row in enumerate(new) if watch.sees(row)), None)

            def best(n):
                rest = [*new[:n], *(row | {"right": True} for row in old[n:])]
                gaps = [b["right"] - a["right"] for a, b in zip(old, rest)]
                return sum(gaps) < 0 and by_signs(gaps) < right.CHANCE

            if stop is None:
                self.assertFalse(best(size))
            else:
                stops += 1
                self.assertTrue(best(stop + 1))
                self.assertFalse(best(stop))
        self.assertGreater(stops, 50)

    def test_pooled_wording(self):
        old = [{"set": name, "id": f"{name}-{i}", "right": name == "sums"} for name in ("sums", "sums2") for i in range(6)]
        sets = ["sums", "sums2"]
        with mock.patch.object(stop_early, "load", return_value=({"sets": sets, "first": 6}, old)):
            watch = stop_early.Against("x", sets, 6)
        for row in old:
            self.assertIsNone(watch.sees(row | {"right": not row["right"]}))

    def test_three_digits_first(self):
        plan = questions.questions(["sums", "only"])
        found = [plan[i] for i in stop_early.order(plan)]
        self.assertEqual({row["kind"] for row in found[:500]}, {"three digits"})
        self.assertEqual(sorted(row["id"] for row in found), sorted(row["id"] for row in plan))
        self.assertEqual([row["id"] for row in found[500:503]], ["sums-1", "sums-2", "sums-3"])

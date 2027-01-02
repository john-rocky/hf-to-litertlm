"""The commands pieces, read and compare: which pieces a set has, that a reading holds the chance of the right token, and what a pair of readings says
side by side. No download; about half a minute.

    python -m unittest tests.test_reading        or        python tests/test_reading.py"""
import contextlib
import io
import itertools
import json
import math
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import run_model, tensors, write_original  # noqa: E402

from fast import beside, check_texts, next_steps, pieces, reading  # noqa: E402
from fast.errors import Unusable  # noqa: E402
from fast.find_model import find_model  # noqa: E402
from fast.read_hf import read_model  # noqa: E402


def a_reading(kinds=("en", "de"), count=20, tokens=60, seed=1, change=None, **more):
    """A made-up reading. change(kind, n) = what is added to the scores of the n-th piece of a kind."""
    random, found = np.random.default_rng(seed), []
    for kind in kinds:
        for n in range(count):
            scores = -random.uniform(3.5, 6, tokens)
            if change is not None:
                scores = scores + change(kind, n)
            found.append({"id": f"{kind}.{seed}.{n}", "kind": kind, "front": [5, f"front {kind} {n}"], "rest": [tokens, f"rest {seed} {kind} {n}"], "scores": scores.round(5).tolist()})
    return {"format": 1, "file": "a.litertlm", "bytes": 1, "sha256": "a" if change is None else "b", "bits": 4.0, "runtime": "LiteRT-LM 0.21.0", "backend": "gpu",
            "floats": "as the runtime chooses", "gpu": {"name": "a GPU", "software": False}, "pieces_sha256": f"set {seed} {' '.join(kinds)} {count}", "set": seed, "pieces": found} | more


def your_own(seed, change=None):
    return a_reading(seed=seed, change=change, set=None)


def small(kind, n):  # as far apart as two files that nobody can tell apart
    return 0.04 * np.random.default_rng([n, len(kind), ord(kind[0])]).normal(0, 1, 60)


def end(low, by=-4.0, high=0):
    """`low` tokens at the end of the first German piece lie lower, `high` in its middle higher."""

    def change(kind, n):
        gaps = small(kind, n)
        if (kind, n) == ("de", 0):
            gaps[60 - low :] = by
            gaps[10 : 10 + high] = 3.4
        return gaps

    return change


def lower_kind(by):
    return lambda kind, n: small(kind, n) - (by if kind == "de" else 0)


class Compare(unittest.TestCase):
    def word(self, change, told=(), stronger=False, **more):
        found = beside.verdict([(a_reading(**more), a_reading(change=change) | more)], told, stronger)
        return found["word"], found

    def test_what_one_set_says(self):
        for change, wanted in (
            (small, "CLEAR"), (end(9), "CLEAR"), (end(12), "LOST"), (end(12, high=3), "CLEAR"), (end(13, high=3), "LOST"),
            (end(12, by=-2.9), "CLEAR"), (end(60, by=-1.1), "LOST"), (end(60, by=-1e6), "LOST"), (lower_kind(0.05), "OPEN"), (lower_kind(0.02), "CLEAR"),
        ):
            with self.subTest(wanted=wanted, change=change):
                word, found = self.word(change)
                self.assertEqual(word, wanted, beside.in_words(found, [(a_reading(), a_reading(change=change))]))

    def test_a_lost_piece_is_named(self):
        found = self.word(end(12))[1]
        self.assertIn("loses the thread in de.1.0", found["why"])
        text = "\n".join(beside.in_words(found, [(a_reading(), a_reading(change=end(12)))]))
        self.assertIn("12 of 60 tokens far lower and 0 far higher  LOST", text)
        kept = a_reading(), a_reading(change=end(12, high=3))
        self.assertIn("12 of 60 tokens far lower and 3 far higher  not lost: no more than 4 far lower for each far higher", "\n".join(beside.in_words(beside.verdict([kept]), [kept])))

    def test_more_sets(self):
        """A kind counts as lower only when two sets say so, and one that looked lower is clear when the next set does not. Whatever the order of the
        words, the sets come in theirs."""
        first = a_reading(), a_reading(change=lower_kind(0.05))
        self.assertEqual(beside.verdict([first])["next_set"], 2)
        for gaps, wanted in (((0.05, 0.05), "BELOW"), ((0.05, 0), "CLEAR"), ((0, 0.05), "OPEN"), ((0, 0.05, 0), "CLEAR"), ((0.05, 0, 0.05), "BELOW")):
            pairs = [(a_reading(seed=n), a_reading(seed=n, change=lower_kind(by))) for n, by in enumerate(gaps, 1)]
            with self.subTest(gaps=gaps):
                self.assertEqual(beside.verdict(pairs)["word"], wanted)
                self.assertEqual(beside.verdict(pairs[::-1])["word"], wanted)
        self.assertEqual(beside.verdict([first, (a_reading(seed=2, kinds=("en",)), a_reading(seed=2, kinds=("en",), change=small))])["word"], "OPEN")
        second = a_reading(seed=2), a_reading(seed=2, change=small)
        few = a_reading(seed=2, count=19), a_reading(seed=2, count=19, change=small)
        self.assertEqual(beside.verdict([first, few])["word"], "OPEN")  # 19 pieces do not answer for a kind that looked lower
        for pairs, words in (
            ([first, first], "set 1 is there twice"), ([second], "set 1 is missing"), ([first, second, (a_reading(seed=4), a_reading(seed=4, change=small))], "set 3 is missing"),
            ([first, (second[0], second[1] | {"sha256": "c"})], "the new file differ in their sha256"),
            ([first, tuple(x | {"gpu": {"name": "another GPU"}} for x in second)], "the reference differ in their gpu"),
            ([first, tuple(x | {"in_front": "the beginning of a chat"} for x in second)], "the reference differ in their in_front"),
        ):
            with self.subTest(words=words):
                self.assertIn(words, beside.verdict(pairs)["why"])

    def test_pieces_of_your_own(self):
        """A list of one's own has no number, whatever its ids look like: here they are those of the sets. It comes behind them, and only another list
        answers it. A text counts once."""
        first, second = (a_reading(), a_reading(change=small)), (a_reading(seed=2), a_reading(seed=2, change=small))
        lower, even = ((your_own(n), your_own(n, by)) for n, by in ((5, lower_kind(0.05)), (6, small)))
        for pairs, wanted in (([even], "CLEAR"), ([lower], "OPEN"), ([lower, even], "CLEAR"), ([even, lower], "OPEN"), ([lower, first], "OPEN"), ([first, lower, second], "OPEN"), ([first, lower, even], "CLEAR")):
            with self.subTest(wanted=wanted, n=len(pairs)):
                found = beside.verdict(pairs)
                self.assertEqual(found["word"], wanted)
                self.assertEqual("de looked lower in the last set: read more text of your own of that kind with both files" in found["why"], wanted == "OPEN")
        two = beside.verdict([(a_reading(), a_reading(change=lower_kind(0.05))), tuple(your_own(5, change) for change in (None, lambda kind, n: small(kind, n) - (0.05 if kind == "en" else 0)))])
        self.assertIn("en looked lower in the last set: read more text of your own of that kind", two["why"])
        two = beside.verdict([tuple(your_own(5, change) for change in (None, lambda kind, n: small(kind, n) - 0.05))])
        self.assertIn("en, de looked lower in the last set: read more text of your own of those kinds", two["why"])
        for x in (twins := [your_own(8), your_own(8), your_own(9), your_own(9)]):  # two lists with the same ids, and no difference anywhere
            for n, p in enumerate(x["pieces"]):
                p["id"] = str(n)
        self.assertEqual(beside.verdict([tuple(twins[:2]), tuple(twins[2:])])["word"], "CLEAR")
        self.assertIn("do not name the same set", beside.verdict([(a_reading(set=None), a_reading(change=small))])["why"])
        self.assertIn("set 1 is missing", beside.verdict([even, second])["why"])  # a list of one's own does not stand in for it
        self.assertEqual([s["number"] for s in beside.verdict([even, second, first])["sets"]], [1, 2, None])
        for other in (first, even):  # in one list, and in two
            again = your_own(7), your_own(7, small)
            for x in again:
                x["pieces"][3] |= {k: (x if other is first else other[0])["pieces"][5][k] for k in ("front", "rest")}
            found = beside.verdict([again] if other is first else [other, again])
            self.assertEqual((found["word"], found["sets"]), ("VOID", []))
            self.assertIn("the same tokens stand in more than one piece (en.7.3, en.7.5)" if other is first else "in more than one piece (en.6.5, en.7.3)", found["why"])

    def test_a_bound_is_a_bound(self):
        """What stands on one is not beyond it, however the floats of the scores come out; and gains and losses that are equal are no difference."""
        def pair(gaps):
            found = a_reading(kinds=("en",), count=len(gaps)), a_reading(kinds=("en",), count=len(gaps), sha256="b")
            for one, other, more in zip(found[0]["pieces"], found[1]["pieces"], gaps):
                one["rest"] = other["rest"] = [len(more), one["rest"][1]]
                one["scores"], other["scores"] = [-7.999] * len(more), [-7.999 + gap for gap in more]
            return beside.verdict([found])

        for by, wanted in ((0, "OPEN"), (0.00001, "LOST")):
            self.assertEqual(pair([[-1.0] * 20 + [-1.0 - by]])["word"], wanted)
            self.assertEqual(pair([[0.0] * 21 + [-3.0 - by] * 10])["word"], wanted)
            self.assertEqual(pair([[0.0] * 45 + [-3.1] * 12 + [3.0 + 0.00001 - by] * 3])["word"], wanted)
        for by, wanted in ((0, "CLEAR"), (0.00001, "OPEN")):
            self.assertEqual(pair([[-0.03, -0.03]] * 19 + [[-0.03, -0.03 - by]])["word"], wanted)
            self.assertEqual(pair([[-0.03]] * 19 + [[-0.03] * 499 + [-0.03 - by]])["word"], wanted)
        for by, wanted in ((0, 0), (0.00001, 6)):
            self.assertEqual(len(pair([[-0.3] * 20 + [-0.3 - by]] * 6)["heavy"]["lower"]), wanted)
        long = lambda by, tokens: [by] * (tokens - 1) + [by + math.copysign(0.00001, by)]  # means that differ in the eleventh decimal are no tie
        apart = pair([long(0.7, 2046), *[long(-0.7, 2045)] * 3, *[[-0.9]] * 3, *[[0.0]] * 13])
        self.assertEqual((apart["word"], apart["sets"][0]["kinds"]["en"]["by_size"]), ("OPEN", 0.03125))
        self.assertEqual(pair([[-0.001]] * 14 + [[-0.85]] + [[0.03]] * 5 + [[0.1, -0.1]])["word"], "OPEN")
        self.assertEqual(pair([[-0.001]] * 13 + [[-0.8]] + [[0.03]] * 5 + [[0.1, -0.2, 0.1]])["word"], "CLEAR")

    def test_the_chance_near_its_bound(self):
        """Up to 30 pieces it is counted, not drawn; behind that a case too near to call looks lower. The order of the pieces changes nothing."""
        lower = [-0.03613, -0.18647, -0.21352, -0.229, -0.1192, -0.19406, -0.17076, -0.29002, -0.15023, -0.27453, -0.28889, -0.25742]
        higher = [0.07841, 0.04923, 0.07782, 0.06935, 0.07981, 0.07518, 0.04196, 0.09078, 0.07141, 0.04282, 0.07954, 0.05187, 0.08013]
        by_size = lambda gaps: beside.by_size([Fraction(round(g * 100_000), 100_000) for g in gaps])
        for gaps, wanted in ((lower + higher, 0.04996115), ([round(x * 0.9947, 5) for x in lower] + higher, 0.05086648)):
            self.assertAlmostEqual(by_size(gaps), wanted, places=8)
            self.assertAlmostEqual(by_size(gaps[::-1]), wanted, places=8)
        self.assertEqual(by_size([-0.1] * 20 + [0.1] * 10 + [0.0] * 19), beside.by_signs([-1] * 20 + [1] * 10))
        self.assertEqual(beside.by_size([-1] * 5 + [Fraction(1, 2), -Fraction(1, 2) - Fraction(1, 10**30)]), 4 / 128)  # nearly a tie is no tie
        self.assertEqual(beside.by_size([Fraction(-1, 3), Fraction(-1, 3), Fraction(2, 3), Fraction(-1)]), 0.625)  # thirds that add up to 0 are 0
        drawn, exact = by_size([-0.1] * 60 + [0.1] * 40), beside.by_signs([-1] * 60 + [1] * 40)
        self.assertTrue(exact - 0.0045 < drawn < exact, (drawn, exact))
        self.assertGreater(by_size([0.01, -0.01] * 2000), 0.9)  # and not all signs of 4,000 pieces at once

    def test_what_the_last_line_leaves_open(self):
        both = lambda kind, n: end(12)(kind, n) - (0.05 if kind == "en" else 0)
        self.assertIn("loses the thread in de.1.0; besides, en looked lower in the last set: read set 2", self.word(both)[1]["why"])
        self.assertIn("read more text of your own of that kind", beside.verdict([(a_reading(seed=n), a_reading(seed=n, change=lower_kind(0.05) if n == 4 else small)) for n in (1, 2, 3, 4)])["why"])
        few = beside.verdict([(a_reading(count=19), a_reading(count=19, change=small))])
        self.assertEqual(few["word"], "OPEN")
        judged = "no piece is lost, and no kind was judged: read 20 pieces or more of a kind that is not behind --told"
        self.assertEqual(f"{judged}; not judged: en (19 of 20 pieces), de (19 of 20 pieces)", few["why"])
        self.assertEqual(f"{judged}; not judged: en (--told), de (--told)", self.word(small, told=["en", "de"])[1]["why"])
        few = beside.verdict([tuple(a_reading(count=1, change=change, floats="fp32, asked for") for change in (None, small))])
        self.assertIn(f"{judged}; these are 32-bit floats, which --fp32 asked for: read every set again without it, with both files; not judged: en (1 of", few["why"])
        mixed = a_reading(change=small)
        reference = a_reading()
        for x in (mixed, reference):
            x["pieces"].append(x["pieces"][0] | {"id": "fr.1.0", "kind": "fr", "rest": [60, "French"]})
        found = beside.verdict([(reference, mixed)])
        self.assertEqual((found["word"], found["why"]), ("CLEAR", "no piece is lost, and no kind that was judged is below or open; not judged: fr (1 of 20 pieces)"))

    def test_kinds_that_are_only_told(self):
        self.assertEqual(self.word(lower_kind(0.05), told=["de"])[0], "CLEAR")
        for bits in (2.0, 8.0):  # the bits of the reference settle nothing by themselves
            self.assertEqual(beside.verdict([(a_reading(bits=bits), a_reading(change=lower_kind(0.05), bits=2.0))])["word"], "OPEN")
        word, found = self.word(lower_kind(0.05), stronger=True)
        self.assertEqual((word, found["why"]), ("CLEAR", "no piece is lost; the kinds are only told"))
        self.assertEqual(self.word(end(12), stronger=True)[0], "LOST")

    def test_how_each_side_was_read(self):
        """The last line says for which runtime and floats a clear word holds. 32-bit floats that --fp32 asked for clear nothing."""
        for more, word, words in (
            ({}, "CLEAR", "holds for a.litertlm, read by LiteRT-LM 0.21.0 on a GPU, floats: as the runtime chooses."),
            (dict(backend="plain", floats="fp32", runtime="the plain decoder of fast.py 1", gpu=None), "CLEAR", "read by the plain decoder of fast.py 1 in 32-bit floats. It speaks for the numbers of the file"),
            (dict(floats="fp32, asked for"), "OPEN", "which --fp32 asked for: read every set again without it, with both files"),
        ):
            pair = a_reading(**more), a_reading(change=small, **more)
            found = beside.verdict([pair])
            with self.subTest(words=words):
                self.assertEqual(found["word"], word)
                self.assertIn(words, "\n".join(beside.in_words(found, [pair])))
        self.assertEqual(self.word(end(12), floats="fp32, asked for")[0], "LOST")

    def test_heavy_pieces(self):
        """They are counted over all sets, and change no word."""
        def lower(some):
            return lambda kind, n: np.full(60, -0.4 if n in some and kind == "en" else 0.4 if n in some and kind == "de" and n < 1 else 0.0)

        for some, tail in ((range(9), True), (range(3), False)):
            pairs = [(a_reading(seed=n), a_reading(seed=n, change=lower(some))) for n in (1, 2)]
            found = beside.verdict(pairs)
            text = "\n".join(beside.in_words(found, pairs))
            with self.subTest(tail=tail):
                self.assertEqual((len(found["heavy"]["lower"]), len(found["heavy"]["higher"]), found["heavy"]["tail"]), (2 * len(some), 2, tail))
                self.assertEqual("a heavy tail" in text, tail)

    def test_readings_that_can_not_be_compared(self):
        def with_piece(**more):
            new = a_reading(change=small)
            new["pieces"][7] |= more
            return new

        far = lambda kind, n: 2.5 * np.where(np.arange(60) % 2, 1, -1)
        for new, words in (
            (with_piece(rest=[60, "other tokens"]), "60 tokens in the new file and 60 in the reference, and they are other tokens"),
            (with_piece(front=[6, "x"]), "the text that is given in the piece en.1.7 is 6 tokens in the new file and 5"),
            (with_piece(kind="fr"), "is fr in one of them and en in the other"),
            (with_piece(scores=[-1.0] * 59 + [0.0005]), "gives the piece en.1.7 a score that is no logarithm"),
            (with_piece(scores=[-1.0] * 59 + [float("nan")]), "gives the piece en.1.7 a score that is no logarithm"),
            (with_piece(scores=[-1.0] * 59 + [-1e300]), "gives the piece en.1.7 a score that is no logarithm"),
            (with_piece(id="en.1.99"), "they hold other pieces"), (a_reading(change=small, set=None), "do not name the same set"),
            (with_piece(scores=[-1.0] * 59), "gives the piece en.1.7 a score that is no logarithm"),
            (a_reading(change=small, runtime=None, floats=None), "does not say its runtime, floats"),
            (a_reading(change=small, runtime="LiteRT-LM 0.20.0"), "the reference was read by LiteRT-LM 0.21.0 on a GPU, floats: as the runtime chooses, the new file by LiteRT-LM 0.20.0 on a GPU"),
            (a_reading(change=small, backend="cpu", gpu=None), "the new file by LiteRT-LM 0.21.0 on a CPU"),
            (a_reading(change=small, gpu={"name": "another"}), "they were read on other GPUs: a GPU and another"),
            (a_reading(change=small, gpu=None), "a GPU and one without a name"),
            (a_reading(change=small, floats="fp32, asked for"), "one of them was read with --fp32"),
            (a_reading(change=small, count=19), "they read other pieces"),
            (a_reading(change=far), "2.5 a token apart in the middle piece"),
        ):
            with self.subTest(words=words):
                found = beside.verdict([(a_reading(), new)])
                self.assertEqual(found["word"], "VOID")
                self.assertIn(words, found["why"])

    def test_chances(self):
        self.assertAlmostEqual(beside.by_signs([-1.0] * 5), 2 / 32)
        self.assertEqual(beside.by_signs([]), 1.0)
        self.assertAlmostEqual(beside.by_size([-1, -2, -4]), 2 / 8)
        self.assertAlmostEqual(beside.by_size([-1, 2, -4]), 6 / 8)  # as far as -3 or farther: 7, 5, 3 and their opposites
        gaps = np.random.default_rng(3).normal(-0.4, 1, 24)
        self.assertAlmostEqual(beside.by_size([Fraction(g) for g in gaps]), float((np.abs((np.random.default_rng(4).integers(0, 2, (200_000, 24)) * 2 - 1) @ np.abs(gaps[:24])) >= abs(gaps[:24].sum())).mean()), delta=0.01)

    def test_the_command(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(Path(folder, f"{n}.json")) for n in range(3)]
            for path, x in zip(paths, (a_reading(), a_reading(change=small), a_reading(change=lower_kind(0.05)))):
                Path(path).write_text(json.dumps(x))
            for new, code, word in ((paths[1], 0, "CLEAR"), (paths[2], 3, "OPEN")):
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    self.assertEqual(beside._run(Namespace(readings=[paths[0], new], told=[], stronger=False, json=None)), code)
                self.assertIn(f"\n{word} ", said.getvalue())
            report = Path(folder, "report.json")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(beside._run(Namespace(readings=paths[:2], told=["de"], stronger=False, json=str(report))), 0)
            told = json.loads(report.read_text())
            self.assertEqual((told["exit"], told["word"], told["told"], told["new"]["sha256"], told["sets"][0]["number"], told["bounds"]["far"]), (0, "CLEAR", ["de"], "b", 1, 3.0))
            Path(paths[1]).write_text(json.dumps(a_reading(change=small, pieces_sha256="others")))
            report.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(beside._run(Namespace(readings=paths[:2], told=[], stronger=False, json=str(report))), 2)
            told = json.loads(report.read_text())
            self.assertEqual((told["word"], told["sets"], told["pieces_sha256"]), ("VOID", [], [{"reference": "set 1 en de 20", "new": "others"}]))
            for number in (0, 5, "1", True):
                Path(paths[1]).write_text(json.dumps(a_reading(set=number)))
                with self.subTest(number=number), self.assertRaisesRegex(Unusable, "names a set that the command pieces does not have"):
                    beside._run(Namespace(readings=paths[:2], told=[], stronger=False, json=None))
            Path(paths[1]).write_text(json.dumps({key: value for key, value in a_reading().items() if key != "set"}))
            with self.assertRaisesRegex(Unusable, "does not say from which set its pieces are"):
                beside._run(Namespace(readings=paths[:2], told=[], stronger=False, json=None))
            whole = a_reading(change=small)
            for n, (change, words) in enumerate((
                (lambda p: p.pop("rest"), "piece number 1 is not whole"), (lambda p: p.update(scores=["0"] * 60), "piece number 1 is not whole"), (lambda p: p.update(scores=[False] * 60), "piece number 1 is not whole"),
                (lambda p: p.update(scores=[None] * 60), "piece number 1 is not whole"), (lambda p: p.update(rest=[0, "x"], scores=[]), "piece number 1 is not whole"), (lambda p: p.update(id="en.1.1"), "two pieces with one id"),
            )):
                broken = json.loads(json.dumps(whole))
                change(broken["pieces"][0])
                Path(folder, f"broken{n}.json").write_text(json.dumps(broken))
                with self.subTest(words=words, n=n), self.assertRaisesRegex(Unusable, words):
                    beside._run(Namespace(readings=[paths[0], str(Path(folder, f"broken{n}.json"))], told=[], stronger=False, json=str(Path(folder, "none.json"))))
            self.assertFalse(Path(folder, "none.json").exists())
            for readings, words in (([paths[0]], "a pair of readings for every set"), ([paths[0], folder], "can not be read"), ([paths[0], __file__], "no reading of the command read")):
                with self.subTest(words=words), self.assertRaisesRegex(Unusable, words):
                    beside._run(Namespace(readings=readings, told=[], stronger=False, json=None))


class Pieces(unittest.TestCase):
    def test_a_file_gives_every_set_a_piece_of_its_own(self):
        code = "\n\n".join(f"def f{n}(x):\n    return x + {n}" for n in range(400))
        book = "Title: A Book\n\n*** START OF THIS PROJECT GUTENBERG EBOOK ***\n\n" + "\n\n".join(f"Sentence {n} of the\nbook is wrapped." for n in range(400)) + "\n\n*** END OF THIS PROJECT\nlicence"
        for kind, text, begins in (("c", code, "def f"), ("novel", book, "Sentence ")):
            found = pieces.of_a_file(text.replace("\n", "\r\n"), kind)
            self.assertEqual(len({given for given, _ in found}), 4)
            for given, rest in found:
                self.assertTrue(given.startswith(begins) and rest[0].isspace(), given)
                self.assertTrue(250 <= len(given) <= 290 and 1000 <= len(given + rest) <= 1040)
                if kind == "novel":
                    self.assertNotIn("the\nbook", given + rest)
                    self.assertNotIn("PROJECT", given + rest)
            whole = [given + rest for given, rest in found]
            self.assertFalse(any(set(one.split("\n\n")[1:-1]) & set(other.split("\n\n")) for one, other in itertools.combinations(whole, 2)))
        for short in ("a" * 2000 + "\n\n" + "b" * 2000, "x", "a\n\nb", code[:4200]):
            self.assertIsNone(pieces.of_a_file(short, "c"))
        self.assertIsNone(pieces.of_a_file(code, "novel"))

    def test_a_set_is_whole_or_not_there(self):
        """Twenty pieces of every kind, no text under two names, and no file behind work that failed."""
        line = lambda d, n, k: {"domain": "news", "document_id": f"{d} {n}", "source": f"{d} {n} {k} " + "word " * 170, "target": f"{d} {n} {k} " + "Wort " * 170}
        many, few = ([line(d, n, 0) for d in "ab" for n in range(count)] for count in (40, 39))
        with tempfile.TemporaryDirectory() as folder:
            for lines, kinds, number, words in (
                (many, ["de"], 4, None), ([*many, line("c", 1, 0) | {"target": "x"}], ["de"], 1, None), (few, ["de"], 4, "the sources give 19 whole pieces of de to set 4, and 20 are needed"),
                ([line("z", 0, 0) | {"target": "x"}, *many], ["en", "de"], 1, "the sources give 19 whole pieces of de to set 1"), (many, ["de", "en", "de_DE"], 1, "de and de_DE are the same text"),
                (many, [], 1, "names no kind"), (many, ["xx"], 1, "there is no text in xx; the kinds are "),
            ):
                out = Path(folder, "set.json")
                with self.subTest(words=words, kinds=kinds), mock.patch.object(pieces, "language", return_value=lines), contextlib.redirect_stdout(io.StringIO()):
                    if words is None:
                        self.assertEqual(pieces._run(Namespace(out=str(out), kinds=kinds, number=number)), 0)
                        found, itself = pieces.load(out)
                        self.assertEqual((itself, len(found), found[3]["id"], pieces.digest(found[::-1])), (number, 20, f"de.{number}.3", pieces.digest(found)))
                        out.unlink()
                    else:
                        with self.assertRaisesRegex(Unusable, words):
                            pieces._run(Namespace(out=str(out), kinds=kinds, number=number))
                        self.assertFalse(out.exists())

    def test_a_language_without_spaces_is_cut_all_the_same(self):
        self.assertEqual(pieces.parts("\u3042" * 100, 100), ("\u3042" * 25, "\u3042" * 75))

    def test_the_same_paragraphs_in_every_language(self):
        lines = [{"domain": d, "document_id": f"{d} {n}", "source": f"{d} {n} {k} " + "word " * 60, "target": f"{d} {n} {k} " + "Wort " * 70}
                 for d in ("canary", "news", "social", "literary") for n in range(2) for k in range(7)]
        english, german = (pieces.of_a_language(lines, side) for side in ("source", "target"))
        self.assertEqual(len(english), 2 * 2 * 2)  # two whole pieces a document; what is left over is not used
        for one, other in zip(english, german):
            numbers = [[" ".join(p.split()[:3]) for p in (given + rest).split("\n\n")] for given, rest in (one, other)]
            self.assertEqual(numbers[0], numbers[1])
            self.assertEqual(len(numbers[0]), 3)

    def test_another_file_than_the_one_of_the_list_is_refused(self):
        with mock.patch("time.sleep"), mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(b"other")), self.assertRaisesRegex(Unusable, "not the file of that commit"):
            pieces.fetch("owner/name", "0" * 40, "a.c", "0" * 64)

    def test_the_list_of_sources(self):
        known = pieces.sources()
        for kind, files in known["files"].items():
            self.assertEqual(len(files), pieces.PIECES, kind)
            self.assertTrue(all(len(commit) == 40 and len(sha256) == 64 for _, commit, _, sha256 in files))
        self.assertEqual([pieces.file_of(name, known) for name in ("en", "de", "pt", "pt_PT", "zh")], ["en", "de_DE", "pt_BR", "pt_PT", "zh_CN"])

    def test_pieces_of_your_own(self):
        mine = [{"id": "1", "kind": "poem", "given": "a", "rest": " b"}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "mine.json")
            path.write_text(json.dumps(mine))
            self.assertEqual(pieces.load(path), (mine, None))
            path.write_text(json.dumps({"set": 7, "pieces": mine}))
            self.assertEqual(pieces.load(path), (mine, None))
            for wrong in (mine * 2, [], [{"id": "1"}], {"pieces": 3}, "text"):
                path.write_text(json.dumps(wrong))
                with self.subTest(wrong=wrong), self.assertRaisesRegex(Unusable, "no list of pieces"):
                    pieces.load(path)


class Read(unittest.TestCase):
    def test_options_between_file_names(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        reading.add_read_command(parser.add_subparsers())
        args = parser.parse_args(["read", "file", "--cpu", "pieces", "--front", "some text", "out"])
        self.assertEqual((args.file, args.pieces, args.out, args.cpu, args.front), ("file", "pieces", "out", True, "some text"))
        self.assertIsNone(parser.parse_args(["read", "replies"]).out)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["read", "file", "pieces"])

    def test_only_a_complete_result_gets_the_name(self):
        from fast.new_file import whole_or_none

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "reading.json")
            script = """
import os, sys
from fast.new_file import whole_or_none
with whole_or_none(sys.argv[1]) as out:
    out.write('{"set":')
    out.flush()
    os._exit(7)
"""
            done = subprocess.run([sys.executable, "-c", script, path], cwd=HERE.parent)
            self.assertEqual(done.returncode, 7)
            self.assertFalse(path.exists())
            with self.assertRaises(Unusable):
                with whole_or_none(path) as first:
                    first.write("late")
                    self.assertFalse(path.exists())
                    with whole_or_none(path) as second:
                        second.write("first")
            self.assertEqual(path.read_text(), "first")
            with self.assertRaises(Unusable), whole_or_none(path):
                self.fail("opened an existing file")

    def test_kernel_failure_during_a_successful_read(self):
        piece = dict(id="1", kind="en", given="a", rest="b")
        messages = ("Error while parsing WGSL", "[Invalid ShaderModule", "[Invalid ComputePipeline", "Shape mismatch", "Validation error")
        for index, message in enumerate(messages):
            stage = index % 3
            @contextlib.contextmanager
            def worker(command, stderr, **kwargs):
                def diagnostic(index):
                    if index == stage:
                        stderr.write(message.encode())
                        stderr.flush()

                def lines():
                    diagnostic(0)
                    yield '{"opened": true}'
                    self.assertNotEqual(stage, 0)
                    diagnostic(1)
                    yield '{"id":"1","front":[1,"a"],"rest":[1,"b"],"scores":[-1]}'
                    self.assertEqual(stage, 2)

                yield mock.Mock(stdout=lines(), wait=lambda: 0)
                diagnostic(2)

            with (self.subTest(stage=stage), mock.patch("fast.check_answers._own_process", worker),
                  self.assertRaisesRegex(Unusable, "went on after an error")):
                reading.read(__file__, [piece])

    def test_open_room(self):
        from tiny_file import write_tiny_file

        with tempfile.TemporaryDirectory() as folder:
            model, path = Path(folder, "m.litertlm"), Path(folder, "pieces.json")
            write_tiny_file(model, cache=521, asked=512)
            data = [dict(id="long", kind="test", given="a", rest="b")]
            path.write_text(json.dumps(data))
            with mock.patch("fast.check_original.in_own_process", return_value=([[False, [1] * 512, [2]]], None)), self.assertRaisesRegex(Unusable, "room for 512"):
                reading.read_plainly(model, data)
            with mock.patch("litert_lm.Engine") as opening, self.assertRaisesRegex(SystemExit, "room for 512"):
                engine = opening.return_value.__enter__.return_value
                engine.bos_token_id = 1
                engine.tokenize.side_effect = [[2] * 511, [3]]
                reading._main(str(model), path, "cpu", "0", "1", folder)
            self.assertEqual(opening.call_args.kwargs["max_num_tokens"], 512)

    def test_worker_reports_each_real_opening(self):
        engine = mock.MagicMock(bos_token_id=None)
        engine.tokenize.return_value = [1]
        session = engine.create_session.return_value.__enter__.return_value
        session.get_benchmark_info.return_value.last_prefill_token_count = 1
        session.run_text_scoring.side_effect = [mock.Mock(token_scores=[[v]]) for v in (-1, -2, -3, -1, -2)]
        data = [dict(id=i, given="a", rest="b") for i in (1, 2)]
        with (tempfile.TemporaryDirectory() as folder, mock.patch("litert_lm.Engine") as opening,
              contextlib.redirect_stdout(io.StringIO()) as output):
            path = Path(folder, "pieces.json")
            path.write_text(json.dumps(data))
            opening.return_value.__enter__.return_value = engine
            reading._main("m.litertlm", path, "cpu", "0", "1", folder)
        self.assertEqual(opening.call_count, 3)
        events = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual([next(iter(row)) for row in events], ["opened", "new_engine", "opened", "id", "opened", "id"])

    def test_file_changes_between_pieces_or_during_shutdown(self):
        data = [dict(id=i, kind="en", given="a", rest="b") for i in (1, 2)]
        for stage in ("opening", "closing"):
            @contextlib.contextmanager
            def worker(*args, **kwargs):
                def lines():
                    yield '{"opened":true}'
                    yield '{"new_engine":true}'
                    for i in (1, 2):
                        if stage == "opening" and i == 2:
                            model.write_bytes(b"another file")
                        yield '{"opened":true}'
                        self.assertFalse(stage == "opening" and i == 2)
                        yield json.dumps(dict(id=i, front=[1, "a"], rest=[1, "b"], scores=[-i]))
                yield mock.Mock(stdout=lines(), wait=lambda: 0)
                if stage == "closing":
                    model.unlink()

            with (self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder,
                  mock.patch("fast.check_answers._own_process", worker)):
                model = Path(folder, "m.litertlm")
                model.write_bytes(b"model")
                with self.assertRaisesRegex(Unusable, "changed or became unreadable.*did not finish"):
                    reading.read(model, data, cpu=True)

    def test_model_changes_during_plain_tokenization(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder, "m.litertlm")
            model.write_bytes(b"model")

            def cut(*args, **kwargs):
                model.write_bytes(b"new model")
                return [(False, [1], [2])], None

            with mock.patch("fast.check_original.in_own_process", cut), self.assertRaisesRegex(Unusable, "changed"):
                reading.read_plainly(model, [dict(id=1, kind="en", given="a", rest="b")])

    def test_disappearing_file_has_the_same_message(self):
        from fast import asking

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "m.litertlm")
            path.write_bytes(b"model")
            for target in ("fast.pack.digest_of", "fast.reading.os.stat"):
                with self.subTest(target=target), mock.patch(target, side_effect=FileNotFoundError()):
                    with mock.patch.object(Path, "is_file", return_value=True), self.assertRaises(Unusable) as ask:
                        asking.about(path, True)
                    with self.assertRaises(Unusable) as read:
                        reading.read(path, [], cpu=True)
                    self.assertIn("changed or became unreadable", str(ask.exception))
                    self.assertEqual(str(ask.exception), str(read.exception))

    def test_log_split_inside_adapter_name(self):
        @contextlib.contextmanager
        def worker(command, stderr, **kwargs):
            stderr.write(b"Selected adapter: G\xc3")
            stderr.flush()
            yield mock.Mock(stdout=['{"opened":true}'], wait=lambda: 0)
            stderr.write(b"\x89, arch=test, adapterType=GPU\n")

        with mock.patch("fast.check_answers._own_process", worker):
            self.assertEqual(reading.read(__file__, [])["gpu"]["name"], "GÉ")

    def test_log_reads_only_new_diagnostics_and_detects_split_messages(self):
        from fast.check_answers import broken_kernel

        @contextlib.contextmanager
        def worker(command, stderr, **kwargs):
            def lines():
                for i in range(20):
                    stderr.write(b"x" * 256)
                    stderr.flush()
                    yield '{"opened":true}'
                stderr.write(b"[Invalid Compute")
                stderr.flush()
                yield '{"opened":true}'
                stderr.write(b"Pipeline")
                stderr.flush()
                yield '{"opened":true}'
                self.fail("missed a split kernel diagnostic")
            yield mock.Mock(stdout=lines())

        with (mock.patch("fast.check_answers._own_process", worker),
              mock.patch("fast.check_answers.broken_kernel", wraps=broken_kernel) as check):
            with self.assertRaisesRegex(Unusable, "went on after an error"):
                reading.read(__file__, [], cpu=True)
            self.assertEqual(check.call_count, 22)
            self.assertLessEqual(max(len(call.args[0]) for call in check.call_args_list), 256 + 64)

    def test_publication_and_input_errors_are_distinct(self):
        from fast.new_file import whole_or_none

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder, "reading.json")
            with (mock.patch.object(pieces, "make", side_effect=PermissionError(13, "denied", "piece_sources.json")),
                  self.assertRaisesRegex(Unusable, "piece_sources.json") as error):
                pieces._run(Namespace(out=out, kinds=["en"], number=1))
            self.assertNotIn(str(out), str(error.exception))
            self.assertFalse(out.exists())
            with mock.patch.object(tempfile.TemporaryDirectory, "cleanup", side_effect=PermissionError(13, "denied")):
                with whole_or_none(out) as stream:
                    stream.write("whole")
            self.assertEqual(out.read_text(), "whole")

    def test_stored_rotation_scores(self):
        from dataclasses import replace
        from fast.reference import rotations

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool:
            original = read_model(write_original(Path(folder), "llama"), 256)
            c = original.config
            tables = dict(zip(("cos", "sin"), rotations(c, None, np.arange(c.cache))[1]))

            def rows(name):
                if name in tables:
                    return tables[name]
                return original.weights[name].rows(0, original.weights[name].shape[0])

            def scores(model):
                return check_texts.chances(model, rows, lambda tokens: rows("embed")[tokens], [[1, 2, 3]], pool, lambda text: None)

            stored = replace(original, config=replace(c, tables=True))
            np.testing.assert_allclose(scores(stored), scores(original), atol=1e-6)
            tables["sin"][:] = 0
            self.assertFalse(np.allclose(scores(stored), scores(original)))

    def test_operators_in_front(self):
        with mock.patch("fast.rewrite.opened", return_value=Namespace(front=object(), config=Namespace())), self.assertRaisesRegex(Unusable, "before the layers"):
            reading.of_the_file("model.litertlm")

    def test_the_chance_of_the_right_token(self):
        """The released runtime on a CPU beside the plain decoder: every score belongs to the token that stands there. The runtime rounds the inputs of a
        product to 8 bits, so the two are near each other and not equal; with the scores moved by one token they are far apart."""
        with tempfile.TemporaryDirectory() as folder:
            original = Path(folder, "original")
            original.mkdir()
            write_original(original, "llama")
            tokenizer = json.loads((original / "tokenizer.json").read_text())
            (original / "tokenizer.json").write_text(json.dumps(tokenizer | {"pre_tokenizer": {"type": "WhitespaceSplit"}}))
            new = Path(folder, "new.litertlm")
            self.assertEqual(run_model(original, new, "--bits", "8", "--context", "256", "--no-test")[0], 0)
            model = read_model(original, 256)
            random = np.random.default_rng(7)
            texts = [random.integers(3, model.config.vocab, n).tolist() for n in (40, 30, 56)]
            mine = [{"id": str(n), "kind": "en", "given": " ".join(f"word{t - 3}" for t in x[:12]), "rest": " ".join(f"word{t - 3}" for t in x[12:])} for n, x in enumerate(texts)]
            found = reading.read(str(new), mine, cpu=True, threads=2)
            own = found["pieces"][0]["front"][0] - 12  # the start token of the file, when it names one
            front = [] if not own else [next(t for t in range(model.config.vocab) if reading.of_tokens([t, *texts[0][:12]]) == found["pieces"][0]["front"])]
            rows = lambda name: model.weights[name].rows(0, model.weights[name].shape[0])
            look_up = lambda tokens: np.concatenate([model.weights["embed"].rows(t, 1) for t in tokens])
            with ThreadPoolExecutor(2) as pool:
                wanted = check_texts.chances(model, rows, look_up, [front + x for x in texts], pool, lambda text: None)
            for x, itself in zip(*(reading.read_plainly(str(new), mine, model, 2)["pieces"] for model in (None, str(original)))):
                right = np.array(wanted[int(x["id"])][len(front) + 11 :])
                self.assertLess(np.abs(right - itself["scores"]).max(), 1e-4)
                self.assertLess(np.abs(right - x["scores"]).mean(), 0.05)
                self.assertEqual((x["front"], x["rest"]), (itself["front"], itself["rest"]))
            for x, y in zip(*(how(str(new), mine[:1], *more, front="word5 word6 ")["pieces"] for how, more in ((reading.read, (True,)), (reading.read_plainly, ())))):
                self.assertEqual((x["front"], x["front"][0]), (y["front"], found["pieces"][0]["front"][0] + 2))
                self.assertEqual(x["rest"], found["pieces"][0]["rest"])
            for x, right, tokens in zip(found["pieces"], wanted, texts):
                right = np.array(right[len(front) + 11 :])
                self.assertEqual(x["rest"], reading.of_tokens(tokens[12:]))
                self.assertLess(np.abs(right - x["scores"]).mean(), 0.05)
                self.assertGreater(np.abs(right[1:] - x["scores"][:-1]).mean(), 0.5)
            self.assertEqual((found["backend"], found["gpu"], found["bits"]), ("cpu", None, 8.0))
            # On some CPUs the runtime gives a piece other last digits when it reads it again. Then every piece gets a new engine.
            self.assertIs(type(found["new_engine_for_every_piece"]), bool)
            self.refusals(folder, new, original, mine, front and next(word for word, n in tokenizer["model"]["vocab"].items() if n == front[0]))

    def test_numbers_of_the_file_alone(self):
        """With --plain, --original gives settings only: an original with other numbers changes no score."""
        for kind in ("llama", "qwen3_moe", "bailing_hybrid", "dory2"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                own, other, new = (Path(folder, name) for name in ("own", "other", "new.litertlm"))
                weights = tensors(kind)
                changed = {name: x if x.dtype.kind != "f" or x.size < 2 else (x.reshape(-1)[::-1].reshape(x.shape) * .9).astype(x.dtype) for name, x in weights.items()}
                for place, numbers in ((own, weights), (other, changed)):
                    place.mkdir()
                    write_original(place, kind, numbers)
                    path = place / "tokenizer.json"
                    path.write_text(json.dumps(json.loads(path.read_text()) | {"pre_tokenizer": {"type": "WhitespaceSplit"}}))
                done, _ = run_model(own, new, "--bits", "8", "--context", "256", "--no-test")
                self.assertEqual(done, 0)
                mine = [dict(id="1", kind="t", given="word5 word9 word7", rest=" word8 word6 word11 word5")]
                a, b, c = (reading.read_plainly(str(new), mine, str(m), 2, "", numbers)["pieces"][0]["scores"] for m, numbers in ((own, True), (other, True), (other, False)))
                self.assertEqual(a, b)
                self.assertGreater(np.abs(np.subtract(a, c)).max(), 1e-3)

    def refusals(self, folder, new, original, mine, start):
        """What can not be read ends with one sentence, and leaves no file."""
        text, out = Path(folder, "pieces.json"), Path(folder, "reading.json")
        for plain, itself in ((False, None), (True, None), (True, str(original))):
            words = Namespace(file=str(new), pieces=str(text), out=str(out), cpu=not plain, fp32=False, plain=plain and not itself, author=itself, threads=2, front="")
            for change, said in (({"rest": "word5 " * 300}, "exit|room for 256"), (start and {"given": f"{start} word5"}, "begins with the start token of the model")):
                if change:
                    text.write_text(json.dumps([mine[0] | change]))
                    with self.subTest(plain=plain, itself=bool(itself), said=said), self.assertRaisesRegex(Unusable, said), contextlib.redirect_stderr(io.StringIO()):
                        reading._run(words)
                    self.assertFalse(out.exists())
            text.write_text(json.dumps(mine[:1]))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(reading._run(words), 0)
            self.assertEqual((len(json.loads(out.read_text())["pieces"]), json.loads(out.read_text())["set"]), (1, None))
            out.unlink()
        for change, said in (({"rest": "word5 \0 word6"}, "piece .* holds a character with the number 0"), ({"id": "another"}, "are the same text")):
            text.write_text(json.dumps([mine[0], mine[0] | {"id": "x"} | change]))
            with self.subTest(said=said), self.assertRaisesRegex(Unusable, said):
                pieces.load(text)
        text.write_text(json.dumps(mine[:1]))
        named = Path(folder, "a reading.json")
        for more in (["--cpu"], ["--plain"], ["--original", str(original)]):  # through the command itself, where other options have the same names
            done = subprocess.run([sys.executable, "-B", str(HERE.parent / "fast.py"), "read", str(new), str(text), str(named), *more, "--threads", "2"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn(f"uv run fast.py compare REFERENCE '{named}'", done.stdout)
            named.unlink()
        self.assertEqual(next_steps.quoted("-out.json"), "./-out.json")
        first = reading.identity(find_model(str(original)))
        (original / "config.json").write_text((original / "config.json").read_text() + "\n")
        self.assertNotEqual(first, reading.identity(find_model(str(original))))


if __name__ == "__main__":
    unittest.main()

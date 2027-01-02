"""Comparison of complete files of replies and independent checks of the paired thresholds."""
import io
import json
import math
import sys
import tempfile
import unittest
from argparse import ArgumentParser, Namespace
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import ask_engine, ask_prompt, asking, beside, paired, questions, right  # noqa: E402
from fast.errors import Unusable  # noqa: E402
from test_asking_files import help_of  # noqa: E402
from test_right import sample, save  # noqa: E402


def exact(losses, wins):
    """Sum every mass no more likely than the observed one under a fair split."""
    m = losses + wins
    observed = math.comb(m, losses)
    return sum(k for k in (math.comb(m, i) for i in range(m + 1)) if k <= observed) / (1 << m)


@lru_cache(None)
def boundaries(n, rate):
    # For each possible number of discordances, find the least loss count
    # that triggers BELOW. Walk the smaller tail in integer arithmetic.
    least = []
    for m in range(n + 1):
        mass, tail = 1, 0
        for w in range(m // 2 + 1):
            tail += mass
            if 40 * tail >= 1 << m:
                break
            mass = mass * (m - w) // (w + 1)
        else:
            raise AssertionError(m)
        first = m - w + 1
        if rate and n >= 300:
            first = min(first, (m + 3 * n // 100) // 2 + 1)
        least.append(first)
    return np.array(least)


def pair(count=400):
    def run(file):
        head, rows = sample("sums", count)
        head.update(file=file, sha256=file[0] * 64, runtime="LiteRT-LM 0.21.0", backend="cpu", threads=1,
                    system="Linux", think=False, questions_sha256="e" * 64, first=count, bits=8, bytes=1000, floats="32 bits")
        return head, rows
    return run("a.litertlm"), run("b.litertlm")


def both_wordings(count=400, suffix=""):
    runs = pair(count)
    for head, rows in runs:
        head["sets"] = ["sums" + suffix, "only" + suffix]
        rows[:] = [row for name in head["sets"] for row in sample(name, count)[1]]
        head.update(questions.digests(questions.questions(head["sets"], count)))
    return runs


def command(old, new=None, report=None, **kwargs):
    with tempfile.TemporaryDirectory() as place, redirect_stdout(io.StringIO()) as out:
        a, b = Path(place, "a"), Path(place, "b")
        save(a, old)
        if new is None:
            b = a
        else:
            save(b, new)
        code = beside._run(Namespace(readings=[a, b], stronger=False, told=None, json=report, **kwargs))
    return code, out.getvalue()


class Comparison(unittest.TestCase):
    def test_finished_replies_by_themselves(self):
        """A cut reply counts as wrong. The line tells a file that writes more from one that answers worse."""
        (old_head, old), (head, new) = sample("problems", 300), sample("problems", 300)
        for row in new[:20]:
            row.update(cut=True, right=False, said=None, tokens=1024, text="and so on")
        code, said = command((old_head, old), (head, new))
        self.assertIn("BELOW on right -20", said)
        self.assertIn("both replies were finished on 280 questions: right 280 and 280 there, p 1. That leaves out replies that were cut or failed, and is no verdict", said)
        for row in new[20:40]:
            row.update(right=False, said="0", text="0")
        self.assertIn("both replies were finished on 280 questions: right 280 and 260 there, p 1.90735e-06. That leaves out", command((old_head, old), (head, new))[1])
        for row in new:
            row.update(cut=False)
        code, said = command((old_head, old), (head, new))
        self.assertIn("BELOW on right -40", said)
        self.assertNotIn("both replies were finished", said)
        for row in new[:20]:
            row.update(cut=True)
        for row in new[40], new[41], old[42]:  # a runtime error ended these
            row.update(right=False, said=None, tokens=None, text="", error="INTERNAL")
        self.assertIn("both replies were finished on 277 questions: right 277 and 257 there, p 1.90735e-06. That leaves out", command((old_head, old), (head, new))[1])
        self.assertEqual(self.compare_pairs([(old_head, old), (head, new)])[0]["sets"]["problems"]["finished"]["questions"], 277)

    def test_examples_from_the_scored_pair(self):
        archive, matched = pair(1), pair(1)
        for (head, rows), sets in zip(archive, (questions.DEFAULTS, questions.SHORT)):
            head.update(sets=list(sets), set_sha256=dict.fromkeys(sets, "c" * 64))
            for name in sets[1:]:
                rows.extend(sample(name, 1)[1])
        archive[0][1][-1]["text"] = "Turn around. " * 4
        for head, rows in matched:
            head["sets"] = ["long"]
            rows[:] = sample("long", 1)[1]
            rows[0]["text"] = "We arrived."
        result, text = self.compare_pairs(archive, matched)
        self.assertEqual(result["sets"]["long"]["only_reference_repeated"], 0)
        self.assertNotIn("only reference, long-1", text)
        matched[1][1][0]["text"] = "Come back. " * 4
        result, text = self.compare_pairs(archive, matched)
        self.assertEqual(result["sets"]["long"]["only_new_repeated"], 1)
        self.assertEqual(text.count("only new, long-1"), 1)

    def test_old_defaults_on_either_side(self):
        old, new = both_wordings(1000)
        for (head, rows), sets in ((old, questions.SHORT), (new, questions.DEFAULTS)):
            head.update(sets=list(sets), questions_sha256="b" * 64 if "long" in sets else "a" * 64,
                        set_sha256=dict.fromkeys(sets, "c" * 64))
            for name in sets[2:]:
                rows.extend(sample(name, questions.SIZES[name])[1])
        for a, b in ((old, new), (new, old), (old, old)):
            result, text = self.compare_pairs((a, b))
            self.assertEqual(result["word"], "CLEAR")
            self.assertEqual(set(result["sets"]), set(questions.SHORT))
            self.assertIn("long was not compared", text)
            self.assertIn("only", text.split("long was not compared")[1].splitlines()[0])
        old[0]["set_sha256"]["problems"] = "0" * 64
        self.assertEqual(right.verdict(old, new)["word"], "VOID")
        old[0].pop("set_sha256")
        self.assertEqual(right.verdict(new, old)["word"], "CLEAR")
        old[1][0]["prompt_sha256"] = "0" * 64
        self.assertEqual(right.verdict(old, new)["word"], "VOID")

    def test_template_notes_across_batches(self):
        first, second = both_wordings(1000), both_wordings(1000, "2")
        for pair in (second, first):
            for (head, _), text in zip(pair, ("one", "two")):
                head["template_prompts"] = {"second turn": text}
            found = right.verdict(*first, more=[second])
            self.assertEqual(sum("second turn differs" in note for note in found["look_at"]), 1)

    def test_both_wordings_from_the_start_are_needed_for_clear(self):
        for runs in (pair(1000), both_wordings(1000, "2")):
            with self.subTest(sets=runs[0][0]["sets"]):
                result, text = self.compare_pairs(runs)
                self.assertEqual(result["word"], "OPEN")
                self.assertIn("--sets sums,only", text)
        first, second = both_wordings(1000), both_wordings(1000, "2")
        for head, rows in second:
            head["sets"].pop()
            head.update(questions.digests(questions.questions(head["sets"])))
            rows[:] = rows[:1000]
        result, text = self.compare_pairs(first, second)
        self.assertEqual(result["word"], "OPEN")
        self.assertIn("--sets sums2,only2", text)

    def test_cut_counts_are_separate_from_the_accuracy_test(self):
        old, new = both_wordings(1000)
        for row in old[1][:12] + new[1][:12]:
            row.update(text="0")
        for row in new[1][:12]:
            row["cut"] = True
        code, text = command(old, new)
        self.assertEqual(code, 0)
        self.assertIn("cut +12", text)

    def test_pinned_original_in_both_pairs(self):
        first, second = both_wordings(20), both_wordings(20, "2")
        for old, new in (first, second):
            old[0].update(runtime=right.AUTHOR, sha256=None, revision="a" * 40)
        self.assertEqual(self.compare_pairs(first, second)[0]["word"], "OPEN")
        second[0][0]["revision"] = "b" * 40
        self.assertEqual(self.compare_pairs(first, second)[0]["word"], "VOID")

    def test_sums_with_other_wording_tied(self):
        # The bounds come from inverting the score test, the p values from exact fair-coin tails.
        for n, wins, losses, p, low, high, word in (
            (1000, 3, 11, .057373047, -1.69464657, -.07736819, "CLEAR"),
            (1000, 0, 6, .03125, -1.30281683, -.21502809, "BELOW"),
            (1000, 40, 60, .056887934, -4.01061573, -.04074236, "OPEN"),
            (1000, 100, 131, .048163053, -6.09338410, -.12190209, "BELOW"),
            (1000, 0, 0, 1, -.38267585, .38267585, "CLEAR"),
            (100, 0, 0, 1, -3.69934988, 3.69934988, "OPEN"),
            (1000, 10, 0, .001953125, .54407544, 1.83094690, "CLEAR"),
        ):
            with self.subTest(n=n, wins=wins, losses=losses):
                old, new = both_wordings(n)
                for row in old[1][:wins] + new[1][wins:wins + losses]:
                    row.update(right=False)
                result = right.verdict(old, new)
                self.assertEqual(result["word"], word)
                found = result["sets"]["sums"]
                self.assertEqual(found["word"], word)
                self.assertAlmostEqual(found["p"], p)
                self.assertAlmostEqual(found["interval95"][0], low)
                self.assertAlmostEqual(found["interval95"][1], high)
                self.assertNotIn("missed_points", found)

    def test_equal_lower_end_and_unrounded_neighbors(self):
        old, new = both_wordings(1000)
        cap = -paired.interval(1000, 0, 0)[0]
        for points, code in ((cap, 3), (cap - .000001, 3), (cap + .000001, 0)):
            self.assertEqual(command(old, new, most_lost=beside._loss_points(str(points)))[0], code)

    def test_gain_in_one_wording_cannot_hide_a_loss(self):
        old, new = both_wordings(1000)
        for row in old[1][:10] + new[1][1000:1006]:
            row.update(right=False)
        result = right.verdict(old, new)
        self.assertEqual(result["word"], "BELOW")
        self.assertEqual(result["sets"]["only"]["word"], "BELOW")
        self.assertGreater(result["both"]["new_right"], result["both"]["reference_right"])

    def compare_pairs(self, *pairs):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as text:
            paths, report = [], Path(folder, "report")
            for pair_runs in pairs:
                for run in pair_runs:
                    paths.append(Path(folder, str(len(paths))))
                    save(paths[-1], run)
            code = beside._run(Namespace(readings=paths, stronger=False, told=None, json=report, show=1))
            result = json.loads(report.read_text())
            self.assertEqual(code, result["exit"])
            return result, text.getvalue()

    def test_two_thousand_in_either_order(self):
        first, second = both_wordings(1000), both_wordings(1000, "2")
        for row in first[1][1][:22] + second[0][1][:10]:
            row.update(text="0")
        self.assertEqual(command(*first)[0], 1)
        result, text = self.compare_pairs(first, second)
        self.assertEqual((result, text), self.compare_pairs(second, first))
        self.assertEqual(result["word"], "CLEAR")
        self.assertEqual(result["bounds"]["sums_points"], 2)
        self.assertEqual(list(result["sets"]), ["sums", "only"])
        sums = result["sets"]["sums"]
        self.assertEqual((sums["questions"], sums["only_new_right"], sums["only_reference_right"]), (2000, 10, 22))
        self.assertAlmostEqual(sums["p"], .05010246)
        self.assertAlmostEqual(sums["interval95"][0], -1.21321985)
        self.assertAlmostEqual(sums["interval95"][1], -.04853205)
        self.assertEqual(sums["kinds"]["products"]["reference_right"], 500)
        self.assertIn("only new, sums2-1,", text)
        both = result["both"]
        self.assertEqual((both["calculations"], both["calculations_up"], both["calculations_down"]), (2000, 10, 22))
        self.assertEqual(both["p"], sums["p"])

    def test_errors_in_one_thousand(self):
        first = both_wordings(1000)
        for row in first[0][1][:60] + first[1][1][60:120]:
            row.update(right=False)
        self.assertEqual(right.verdict(*first)["word"], "OPEN")
        for side, word in ((1, "BELOW"), (0, "VOID")):
            for count, expected in ((10, "CLEAR"), (19, word)):
                with self.subTest(side=side, count=count):
                    second = both_wordings(1000, "2")
                    for run in second:
                        for row in run[1][:count]:
                            row.update(right=False)
                    for row in second[side][1][:count]:
                        row.update(tokens=None, text="")
                    result = right.verdict(*first, more=[second])
                    self.assertEqual(result["word"], expected)
                    self.assertEqual(result["sets"]["sums"]["questions"], 2000)

    def test_final_open(self):
        first, second = both_wordings(1000), both_wordings(1000, "2")
        for row in first[0][1][:40] + first[1][1][40:100]:
            row.update(text="0")
        code, text = command(*first)
        self.assertEqual(code, 3)
        self.assertEqual(self.compare_pairs(first)[0]["next_sets"], ["sums2", "only2"])
        self.assertIn("--sets sums2,only2", text)
        self.assertIn("compare REFERENCE NEW REFERENCE2 NEW2", text)
        result, text = self.compare_pairs(first, second)
        self.assertEqual(result["word"], "OPEN")
        self.assertIn("Keep the reference", text)
        self.assertNotIn("next_sets", result)
        self.assertIn(result["next"], text)
        self.assertNotIn("--sets sums2,only2", text)

    def test_reject_repeated_sets_and_changed_runs(self):
        first = both_wordings(5)
        result, text = self.compare_pairs(first, first)
        self.assertEqual(result["word"], "VOID")
        self.assertIn("sums occurs twice", text)
        for key, value in (("sha256", "c" * 64), ("sha256", None), ("think", True), ("template", "different"),
                           ("tokens", 128), ("threads", 2), ("runtime", "other"), ("floats", "16 bits")):
            for side in range(2):
                with self.subTest(key=key, side=side):
                    second = both_wordings(5, "2")
                    second[side][0][key] = value
                    result, text = self.compare_pairs(second, first)
                    self.assertEqual(result["word"], "VOID")
                    self.assertIn(key, result["why"])
                    self.assertIn(key, text)

    def test_two_thousands_in_one_pair(self):
        first, second = both_wordings(1000), both_wordings(1000, "2")
        for (head, rows), (later, more) in zip(first, second):
            head["sets"].extend(later["sets"])
            head.update(questions.digests(questions.questions(head["sets"])))
            rows.extend(more)
        result, _ = self.compare_pairs(first)
        self.assertEqual(result["word"], "CLEAR")
        self.assertEqual(result["both"]["calculations"], 2000)
        self.assertEqual([s["questions"] for s in result["sets"].values()], [2000, 2000])

    def test_second_thousand_alone(self):
        old, new = both_wordings(1000, "2")
        for row in old[1][:40] + new[1][40:100]:
            row.update(text="0")
        result, text = self.compare_pairs((old, new))
        self.assertEqual(result["word"], "OPEN")
        self.assertEqual(result["sets"]["sums2"]["questions"], 1000)
        self.assertEqual(result["sets"]["only2"]["word"], "CLEAR")
        self.assertEqual(result["both"]["calculations"], 1000)
        self.assertNotIn("next 1,000", text)

    def test_effective_long_cap(self):
        short = both_wordings(1000)
        long = []
        for head, rows in short:
            head["tokens"] = 3000
            replies = sample("long", 40)[1]
            for row in replies:
                row.update(text="A short story.", said=None)
            long.append((head | dict(sets=["long"], tokens=None, set_sha256={"long": "a" * 64}), replies))
        for first, second in ((short, long), (long, short)):
            self.assertEqual(right.verdict(*first, more=[second])["word"], "CLEAR")
        for head, rows in long:
            head["tokens"] = 512
        self.assertEqual(right.verdict(*short, more=[long])["word"], "VOID")

    def test_settings_match_across_pairs_even_when_each_pair_agrees(self):
        first = both_wordings(5)
        for key, value in (("think", True), ("runtime", "other"), ("threads", 2), ("tokens", 80),
                           ("backend", "gpu"), ("embedded_template", "a" * 64), ("sha256", None)):
            second = both_wordings(5, "2")
            for head, rows in second:
                head[key] = value
            result, _ = self.compare_pairs(first, second)
            self.assertEqual(result["word"], "VOID")
            self.assertIn(key, result["why"])

    def test_reordered_sets_with_matching_digests(self):
        old, new = both_wordings(1000)
        head, rows = new
        head["sets"].reverse()
        rows[:] = rows[1000:] + rows[:1000]
        head.update(questions.digests(questions.questions(head["sets"])))
        self.assertNotEqual(old[0]["questions_sha256"], head["questions_sha256"])
        self.assertEqual(command(old, new)[0], 0)
        head.pop("set_sha256")
        self.assertEqual(command(old, new)[0], 2)

    def with_copies(self, *rooms):
        old, new = both_wordings(1000)
        for (head, rows), room in zip((old, new), rooms):
            head["sets"].append("copies")
            copies = list(questions.copies(lambda text: len(text.split()), room))
            head.update(questions.digests(questions.questions("sums,only") + copies))
            rows.extend(sample("copies", 57)[1])
        return old, new

    def test_different_copies_keep_clear_open(self):
        old, new = self.with_copies(2048, 4096)
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertEqual(text.count("   CLEAR"), 2)
        self.assertRegex(text, "copies +VOID.*questions differ")
        self.assertIn("without the copies", text)
        self.assertTrue(text.endswith("OPEN\n"))

    def test_different_copies_do_not_hide_a_loss(self):
        old, new = self.with_copies(2048, 4096)
        for row in new[1][:60]:
            row.update(text="0")
        code, text = command(old, new)
        self.assertEqual(code, 1)
        self.assertTrue(text.endswith("BELOW\n"))

    def test_a_slightly_smaller_room_gets_the_same_copies(self):
        old, new = self.with_copies(4096, 4032)
        code, text = command(old, new)
        self.assertEqual((code, text.count("   CLEAR")), (0, 3), text)

    def test_only_different_copies_are_void(self):
        old, new = pair(400)
        for (head, rows), room in zip((old, new), (2048, 4096)):
            head["sets"].append("copies")
            copies = list(questions.copies(lambda text: len(text.split()), room))
            head.update(questions.digests(questions.questions("sums", 400) + copies))
            rows.extend(sample("copies", 57)[1])
        new[1][-1].update(limit=1, cut=True)
        result = right.verdict(old, new)
        self.assertEqual(result["sets"]["copies"]["word"], "VOID")
        self.assertEqual(result["sets"]["sums"]["word"], "OPEN")
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertRegex(text, "copies +VOID.*questions differ")
        new[1][0].update(text="0")
        self.assertEqual(command(old, new, most_lost=0)[0], 3)
        new[0]["set_sha256"]["sums"] = "0" * 64
        self.assertEqual(command(old, new)[0], 2)

    def test_most_lost_can_tighten_a_short_run(self):
        old, new = both_wordings(32)
        new[1][0].update(text="0")
        self.assertEqual(command(old, new)[0], 3)
        self.assertEqual(command(old, new, most_lost=3.125)[0], 3)
        code, text = command(old, new, most_lost=3.124)
        self.assertEqual(code, 3)
        self.assertIn("--most-lost 3.124", text)
        self.assertEqual(command(old, new, most_lost=16)[0], 3)

    def test_most_lost_cli_and_report(self):
        parser = ArgumentParser()
        beside.add_compare_command(parser.add_subparsers())
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as text:
            before, after, report = (Path(folder, name) for name in ("before", "after", "report"))
            old, new = pair(32)
            new[1][0].update(text="0")
            save(before, old)
            save(after, new)
            args = ["compare", str(before), str(after), "--most-lost"]
            for value in ("-0.1", "100.1", "nan", "inf", "word"):
                with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parser.parse_args([*args, value])
            self.assertEqual(parser.parse_args([*args, "100"]).most_lost, 100)
            self.assertEqual(parser.parse_args([*args, "0"]).most_lost, 0)
            self.assertEqual(beside._run(parser.parse_args([*args, "3.124", "--json", str(report)])), 3)
            bounds = json.loads(report.read_text())["bounds"]
            self.assertEqual(bounds["most_lost"], 3.124)
            self.assertEqual(bounds["sums_points"], 3.124)
            self.assertIn("95%", bounds["sums_rule"])
            self.assertIn("3.124 percentage points", text.getvalue())
            before.write_text("{}")
            after.write_text("{}")
            with self.assertRaisesRegex(Unusable, "Leave out --most-lost"):
                beside._run(parser.parse_args([*args, "0"]))

    def test_most_lost_never_overrides_the_default_rules(self):
        old, new = pair()
        for row in new[1][:6]:
            row.update(text="0")
        self.assertEqual(command(old, new)[0], 1)
        self.assertEqual(command(old, new, most_lost=100)[0], 1)

    def test_full_list_and_explicit_prefix_are_distinct(self):
        old, _ = pair(400)
        _, new = pair(1000)
        new[0]["first"] = None
        self.assertEqual(command(old, new)[0], 2)
        self.assertIn("only the first 400 of sums", command(old, old)[1])
        with self.assertRaisesRegex(Unusable, "lacks sums-401"):
            command((old[0] | {"first": None}, old[1]), new)

    def test_exact_two_sided(self):
        for losses, wins in product(range(61), repeat=2):
            self.assertEqual(beside.by_signs([-1] * losses + [1] * wins + [0] * 3), exact(losses, wins), (losses, wins))

    def test_boundaries(self):
        for n, rate in product((100, 400, 800), (False, True)):
            for m, k in enumerate(boundaries(n, rate)):
                for losses in (int(k) - 1, int(k)):
                    if losses <= m:
                        gap = 2 * losses - m
                        p = beside.by_signs([-1] * losses + [1] * (m - losses))
                        warning = gap > 0 and (p < right.CHANCE or rate and n >= right.ENOUGH and 100 * gap > right.LOSS * n)
                        self.assertEqual(warning, losses >= k)
                        found = dict(questions=n, p=p, reference_right=losses, new_right=m - losses,
                                     reference_cut=0, new_cut=0, reference_broken=0, new_broken=0)
                        self.assertEqual(bool(list(right.rules(found, right.LOSS if rate else None, right.ENOUGH))), warning)

    def test_missing_and_mismatched(self):
        old, new = pair(12)
        for key in right.WAYS:
            with self.subTest(key=key):
                self.assertEqual(command(old, (new[0] | {key: "changed"}, new[1]))[0], 2)
        for change in ({"answer": "4"}, {"id": "sums-99"}):
            with self.assertRaises(Unusable):
                command(old, (new[0], [new[1][0] | change, *new[1][1:]]))
        with self.assertRaises(Unusable):
            command(old, (new[0], new[1][:-1]))
        new[1].reverse()
        self.assertEqual(command(old, new)[0], 3)
        new[1][0].update(prompt_sha256="b" * 64)
        new[1][1].update(prompt_tokens=21)
        new[0].update(day="2026-12-29", dated=True)
        self.assertEqual(command(old, new)[1].count("look at"), 3)

    def test_same_file(self):
        with self.assertRaisesRegex(Unusable, "different files"):
            command(pair()[0])

    def test_same_model_in_two_runs(self):
        old, new = pair()
        new[0]["sha256"] = old[0]["sha256"]
        self.assertIn("look at", command(old, new)[1])

    def test_template_change_even_if_prompt_matches(self):
        old, new = pair()
        new[0]["template"] = "c" * 64
        self.assertIn("look at", command(old, new)[1])

    def test_undated_day_change(self):
        old, new = pair()
        new[0]["day"] = "2026-12-29"
        self.assertIn("look at", command(old, new)[1])

    def test_missing_gpu_identity(self):
        old, new = both_wordings()
        for h, _ in (old, new):
            h.update(backend="gpu", gpu=None)
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertIn("look at", text)

    def test_different_precision_is_reported(self):
        old, new = pair()
        new[0]["floats"] = "16 bits"
        self.assertIn("look at", command(old, new)[1])

    def test_same_effective_limit(self):
        old, new = both_wordings()
        for row in old[1] + new[1]:
            row.pop("limit")
        new[0]["tokens"] = 1024
        self.assertEqual(ask_prompt.allowance(old[1][0], None), ask_prompt.allowance(new[1][0], 1024))
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertEqual(text.count("limits were not saved"), 1)

    def test_different_effective_limits(self):
        old, new = both_wordings()
        engines = SimpleNamespace(bos_token_id=None, tokenize=lambda text: list(range(20)))
        for room, (_, rows) in zip((100, 200), (old, new)):
            chat = Mock()
            chat.render_message_to_string.return_value = "same prompt Q"
            chat.send_message.return_value = SimpleNamespace(channels={}, contents="2", tool_calls=[], finish_reason="stop")
            chat.get_benchmark_info.return_value.last_decode_token_count = 1
            reply = ask_engine.answer(engines, lambda: nullcontext(chat), rows[0] | {"question": "Q"}, room, None)
            self.assertEqual(chat.send_message.call_args.kwargs["max_output_tokens"], room - 20)
            rows[0].update(reply)
            self.assertEqual(reply["limit"], room - 20)
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertIn("Reply limits differed", text)

    def test_stale_grades(self):
        old, new = pair()
        for row in new[1]:
            row.update(text="3", said="3")
        code, text = command(old, new)
        self.assertEqual(code, 1)
        self.assertIn("400 new replies had different grades", text)

    def test_incomplete_both_sides(self):
        old, new = pair()
        old[0]["first"] = new[0]["first"] = None
        with self.assertRaises(Unusable):
            command((old[0], old[1][:-1]), (new[0], new[1][:-1]))

    def test_all_crashed(self):
        old, new = pair()
        for _, rows in (old, new):
            for row in rows:
                row.update(text="", tokens=None, right=False, said=None, broken=True)
        code, text = command(old, new)
        self.assertEqual(code, 2)
        self.assertIn("No successful decodes on REFERENCE and NEW", text)

    def test_disagreement_in_one_kind(self):
        old, new = pair()
        for row in new[1][:100] + old[1][100:200]:
            row.update(right=False, said="3", text="3")
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertIn("look at   sums, two digits lost 100", text)

    def test_kind_mark_is_descriptive_and_strict(self):
        for loss in (4, 5):
            with self.subTest(loss=loss), tempfile.TemporaryDirectory() as folder:
                old, new = both_wordings(300)
                for row in new[1][:loss] + old[1][100:106]:
                    row.update(text="0")
                report = Path(folder, "report")
                code, text = command(old, new, report=report)
                result = json.loads(report.read_text())["sets"]["sums"]
                self.assertEqual((code, result["word"]), (3, "OPEN"))
                self.assertGreater(result["new_right"], result["reference_right"])
                marked = loss == 5
                self.assertIs(result["kinds"]["two digits"]["look"], marked)
                self.assertIs(result["kinds"]["three digits"]["look"], False)
                self.assertEqual(f"two digits 100 and {100 - loss} *" in text, marked)
                self.assertEqual("Ask fresh questions of this kind before the file goes out." in text, marked)

    def test_both_cannot_decide_below_on_its_own(self):
        old, new = both_wordings(8)
        for row in new[1][:3] + new[1][11:14]:
            row.update(text="0")
        new[1].reverse()
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder, "report")
            code, text = command(old, new, report=report)
            found = json.loads(report.read_text())
        self.assertEqual(code, 3)
        self.assertEqual([row["word"] for row in found["sets"].values()], ["OPEN", "OPEN"])
        both = found["both"]
        self.assertEqual((both["questions"], both["reference_right"], both["new_right"]), (16, 16, 10))
        self.assertEqual((both["calculations"], both["calculations_up"], both["calculations_down"], both["p"]), (8, 0, 6, 2 / 64))
        self.assertIn("both      right 16 and 10 out of 16 answers, calculations up 0, down 6, p 0.03125   information only", text)

    def test_both_signs_and_right_totals_must_agree(self):
        old, new = both_wordings(44)
        for row in old[1][:15] + old[1][44:59] + new[1][15:29] + new[1][73:88]:
            row.update(text="0", right=False)
        for reference, candidate, counts in ((old, new, (15, 29)), (new, old, (29, 15))):
            found = right.verdict(reference, candidate)
            both = found["both"]
            self.assertEqual((both["calculations_up"], both["calculations_down"]), counts)
            self.assertEqual(both["new_right"] - both["reference_right"], 1 if counts[0] < counts[1] else -1)
            self.assertEqual(both["p"], exact(*counts))
            self.assertLess(both["p"], right.CHANCE)
            self.assertFalse(both["below"])
            self.assertEqual(found["word"], "OPEN")

    def test_most_lost_does_not_apply_to_both(self):
        old, new = both_wordings(32)
        new[1][0].update(text="0")
        with tempfile.TemporaryDirectory() as folder:
            for cap in ("1.5625", "1.5624"):
                report = Path(folder, cap)
                code, _ = command(old, new, report=report, most_lost=beside._loss_points(cap))
                both = json.loads(report.read_text())["both"]
                self.assertEqual(code, 3)
                self.assertEqual((both["questions"], both["reference_right"], both["new_right"]), (64, 64, 63))
                self.assertTrue(both["information_only"])
                self.assertFalse(both["below"])
                self.assertEqual(both["rules"], [])

    def test_interval_disclosure(self):
        old, new = pair()
        for row in new[1][:46] + old[1][46:80]:
            row.update(right=False, text="3", said="3")
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertNotIn("power", text.lower())
        self.assertIn("-3.00 points (paired 95% interval -7.46 to +1.41)", text)
        lo, hi = paired.interval(400, 34, 46)
        self.assertLess(lo, -3)
        self.assertGreater(hi, 0)

    def test_correct_markdown_equations_cause_below(self):
        old, new = pair()
        for (head, rows), bare in ((old, True), (new, False)):
            problems = questions.questions("sums", head["first"])
            head["questions_sha256"] = questions.digest(problems)
            for row, q in zip(rows, problems, strict=True):
                expression = q["question"].split("?")[0].removeprefix("What is ")
                text = q["answer"] if bare or q["kind"] != "products" else "#### " + expression + " = " + q["answer"]
                row.update(asking._judged(ask_prompt.for_replies(q), dict(text=text, cut=False)))
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertIn("400 questions, right 400 and 400", text)
        self.assertIn("   OPEN", text)

    def test_compare_help(self):
        help_text = help_of(beside.add_compare_command)
        self.assertNotIn(";", help_text)
        self.assertIn("Judge at most three files of one model by these questions. The best of many scores too well.", help_text)
        self.assertIn("--fp32 turns CLEAR into OPEN", help_text)
        self.assertIn("an accuracy loss over 3 percentage points", help_text)
        with self.assertRaisesRegex(Unusable, "two reply files.*pair of readings"):
            beside._run(Namespace(readings=["one"]))
        for detail in ("300", "57", "0.5%", "3%", "paired", "95%", "-2 points", "sums2,only2", "broken", "replies only"):
            with self.subTest(detail=detail):
                self.assertIn(detail, help_text)

    def test_ignored_cpu_setting_on_gpu(self):
        old, new = both_wordings()
        for i, (head, _) in enumerate((old, new), 1):
            head.update(backend="gpu", gpu={"name": "same GPU", "software": False}, threads=i)
        self.assertEqual(command(old, new)[0], 3)

    def test_why_below(self):
        old, new = sample("problems", 300), sample("problems", 300)
        for row in new[1][:3]:
            row.update(broken=True, right=False, text="", said=None)
        code, text = command(old, new)
        self.assertEqual(code, 1)
        self.assertIn("0.5%", text)

    def test_what_show_prints(self):
        old, new = pair(2)
        new[1][0].update(text="X" * 80 + "3", right=False, said="3")
        text = command(old, new, show=1)[1]
        self.assertIn("X" * 80, text)
        self.assertIn("…", text)

    def test_reaching_the_smaller_limit(self):
        old, new = both_wordings()
        old[1][0]["limit"] = 16
        self.assertEqual(command(old, new)[0], 3)
        new[1][0]["tokens"] = 16
        self.assertEqual(command(old, new)[0], 2)

    def test_error_rate(self):
        old, new = pair()
        for row in new[1][:4]:
            row["tokens"] = None
        self.assertNotIn("runtime errors on", command(old, new)[1])
        new[1][4]["tokens"] = None
        self.assertIn("runtime errors on 5 of 400", command(old, new)[1])

    def test_known_questions_in_every_set(self):
        for name, count in questions.SIZES.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                path = Path(folder, "answers")
                header, rows = sample(name, count)
                header.update(first=None)
                save(path, (header, rows))
                self.assertEqual(len(right.load(path)[1]), count)
                rows[-1]["answer"] = "0"
                save(path, (header, rows))
                with self.assertRaises(Unusable):
                    right.load(path)

    def test_one_void_set_leaves_the_others_visible(self):
        old, new = pair()
        for head, rows in (old, new):
            head["sets"].append("copies")
            rows.extend(sample("copies", 57)[1])
        for row in old[1][-57:]:
            row["tokens"] = None
        code, text = command(old, new)
        self.assertEqual(code, 2)
        self.assertIn("No successful decodes on REFERENCE", text)
        self.assertIn("   OPEN", text)

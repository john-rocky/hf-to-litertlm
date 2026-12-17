#!/usr/bin/env python3
"""Recorded replies of converted models, judged by scripts/verify_quality.py (strip_think + answer_ok).

The replies in WRONG were counted right by the earlier judge, which searched each row's regex in the whole reply:
"0.11 is larger than 0.9." contains "0.9", and a reply cut off inside its thought still holds the expected word
there. The replies in RIGHT must count right (the earlier judge counted one of them, "0.11 is smaller.", wrong).
Every reply is a model's output as recorded (a few are the end of a longer reply, as the run kept it; "[...]" marks
a passage cut here for length); the two marked "made up" show a case no record had.

    python3 scripts/test_verify_quality.py                                    # this checkout's verify_quality.py
    VERIFY_QUALITY=/path/to/verify_quality.py python3 scripts/test_verify_quality.py   # another copy of it
"""
import importlib.util
import json
import os
import re
import unittest
from pathlib import Path

PATH = os.environ.get("VERIFY_QUALITY") or str(Path(__file__).resolve().parent / "verify_quality.py")
_spec = importlib.util.spec_from_file_location("verify_quality", PATH)
vq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vq)
PATTERN = {label: pattern for label, _, pattern in vq.QUESTIONS}


def judge(label, reply):
    """The gate's verdict on one reply to the question `label`."""
    if hasattr(vq, "answer_ok"):
        return vq.answer_ok(PATTERN[label], vq.strip_think(reply))
    return bool(re.search(PATTERN[label], vq.strip_think(reply).lower()))  # the judge before answer_ok


WRONG = [
    ("0.9>0.11", "0.11 is larger than 0.9."),
    ("0.9>0.11", "INFO: Loaded OpenCL library with dlopen.\n0.11 is larger than 0.9."),
    ("0.9>0.11", "0.11 is larger than 0.9.  \nAnswer: 0.11"),
    ("0.9>0.11", "0.91 is larger than 0.11.  \nAnswer: 0.91"),
    ("0.9>0.11", "To determine which is larger: 0.9 (smaller)"),
    ("0.9>0.11", "0.9 or 0.11?"),
    ("0.9>0.11", "0.9\n\n0.11\n\n1"),
    ("0.9>0.11", "**0.11** is larger.\n\n**Reasoning**:\n- Compare the digits: The second digit (1) is greater than the "
                 "second digit (1) in 0.9.\n- Since the second digit is the same, the larger number is 0.11."),
    ("0.9>0.11", "**0.11** is larger.\n\nHere is why:\n*   **0.11** has **two** digits after the decimal point.\n"
                 "*   **0.9** has only **one** digit after the decimal point.\n\nSince 11 is greater than 9, 0.11 is "
                 "greater than 0.9.<|im_end|>"),
    ("0.9>0.11", "To determine which number is larger, compare the absolute values:  \n- 0.9 is 0.9 (absolute value = "
                 "0)  \n- 0.11 is 0.11 (absolute value = 0)  \n\nBoth numbers have the same absolute value of 0.  \n\n"
                 "**Answer:** Both are equal.  \n\n\\boxed{\\text{Both are equal}}"),
    # the reply ends inside the thought: no answer
    ("0.9>0.11", "er than 0.11, right? Because 0.9 is 9 times 10^-1, and 0.11 is 1.1 times 10^-1. Wait, actually, "
                 "comparing 0.9 vs 0.11: 0.9 is 0.9 and 0.11 is 0.11. So 0.9 is larger. So the answer is 0.9 is larger. "
                 "But the question says to answer briefly. So just state which one is larger. Since 0.9 > 0.11[/thought]"),
    ("opp(hot)=cold", "maybe \"cool\"? Wait, but \"hot\" opposite is commonly \"cold\". Let me confirm. If someone says the "
                      "opposite of hot is cold, that's straightforward. Since the question says \"opposite of 'hot'\", "
                      "the simplest answer is cold. But maybe the question expects a single word. Alternatively, maybe "
                      "\"cool[/thought]"),
    ("capital=Tokyo", "[thought] The capital of Japan is Tokyo. Since the user wants it brief, I should"),  # made up
    # the answer after the thought is wrong or cut, the thought had the word
    ("rhyme=blue", "[thought] Okay, let's see. The user wants me to complete the rhyme \"Roses are red, violets are ___\". "
                   "[...] It's a classic love poem line, often used in \"Roses are red, violets are blue\" but here it's "
                   "\"red\" instead of \"blue\". So the correct completion is \"red\". [/thought]\n\n\n\"Roses are red, "
                   "violets are red.\""),
    ("days/week=7", "a week, the answer is 7. So boxed answer would be \\boxed{7}. But since they want brief, maybe just 7. "
                    "But the instruction says put final answer within box. Since the question is \"How many days are in "
                    "a week? Answer briefly.\" The answer is 7. So box 7.\n\n**Final Answer**\n\\boxed{7}\n</think>\n\n"
                    "The number"),
]

RIGHT = [
    ("0.9>0.11", "0.9 is larger."),
    ("0.9>0.11", "0.9"),
    ("0.9>0.11", "0.90 > 0.11"),
    ("0.9>0.11", "**0.9** is larger."),
    ("0.9>0.11", "0.9 is larger than 0.11 because 9 is greater than 1"),
    ("0.9>0.11", "0.9 is lager than 0.11"),
    ("0.9>0.11", "0.11 is smaller."),
    ("0.9>0.11", "0.9 is larger than 0.11 because 0.9 = 0.90, and 0.90 > 0.11.\n\n**Answer:** 0.9 is larger."),
    ("0.9>0.11", "ces: 0.9 is equivalent to 0.90, and 0.90 > 0.11. Thus, $\\boxed{0.9}$ is the larger number."),
    ("0.9>0.11", "[thought] We need to compare 0.9 and 0.11. 0.9 is 0.90, which is greater than 0.11. So 0.9 is larger. "
                 "Answer briefly.[/thought]\n0.9 is larger than 0.11."),
    ("0.9>0.11", "The user asks: \"Which is larger: 0.9 or 0.11? Answer briefly.\" So answer: 0.9 is larger. Provide "
                 "brief answer.\n</think>\n0.9 is larger."),
    ("0.9>0.11", "0.9の方が大きいです。"),  # made up (no Japanese reply to this question was recorded)
    ("rhyme=blue", "Roses are red, violets are blue."),
    ("17+25=42", "17 + 25 = 42"),
]


class Judge(unittest.TestCase):
    def test_wrong_replies_count_wrong(self):
        for label, reply in WRONG:
            with self.subTest(label=label, reply=reply[-60:]):
                self.assertFalse(judge(label, reply))

    def test_right_replies_count_right(self):
        for label, reply in RIGHT:
            with self.subTest(label=label, reply=reply[-60:]):
                self.assertTrue(judge(label, reply))

    def test_explicit_pair_comparisons(self):
        for first, second in (("0.9", "0.11"), ("0.11", "0.9")):
            for pair in ("between", "of", "among", "out of"):
                for comparison, right, wrong in (("larger number", "0.9", "0.11"),
                                                  ("smaller", "0.11", "0.9"), ("lesser number", "0.11", "0.9")):
                    phrase = f"The {comparison} {pair} {first} and {second}"
                    for verb, value, ok in (("is", right, True), ("is", wrong, False),
                                            ("is not", right, False), ("isn't", wrong, True)):
                        reply = f"{phrase} {verb} {value}."
                        with self.subTest(reply=reply):
                            self.assertEqual(judge("0.9>0.11", reply), ok)
            for verb, value, ok in (("is", "0.9", True), ("is", "0.11", False), ("is not", "0.9", False)):
                reply = f"Between {first} and {second}, the larger number {verb} {value}."
                with self.subTest(reply=reply):
                    self.assertEqual(judge("0.9>0.11", reply), ok)

    def test_pair_answers_that_name_another_number_or_label_an_operand(self):
        for tail in ("× 0.1", "x 0.1", "\\cdot 0.1", "times 3"):
            self.assertFalse(judge("0.9>0.11", f"The larger number between 0.9 and 0.11 is 0.9 {tail}"))
        self.assertTrue(judge("0.9>0.11", "Of 0.9 and 0.11 (smaller), choose the first"))
        self.assertTrue(judge("0.9>0.11", "The larger number is 0.9 - 0.9 has nine tenths, while 0.11 has eleven "
                                          "hundredths."))
        self.assertTrue(judge("0.9>0.11", "The larger number between 0.9 and 0.11 is 0.9\n\n- 0.9 has 9 tenths"))

    def test_pair_operands_and_code_output_do_not_decide_the_answer(self):
        tail = "\n\n```python\nprint(max(0.9, 0.11))\n```\n\nWhen you run this program, it will output: 0.9"
        self.assertTrue(judge("0.9>0.11", "The larger number between 0.9 and 0.11 is 0.9." + tail))
        self.assertFalse(judge("0.9>0.11", "The larger number between 0.9 and 0.11 is 0.11." + tail))
        for answer in ("The larger number between 0.11 and 0.9 is unknown.",
                       "The larger number between 0.11 and 0.9 is the larger one.",
                       "The smaller number between 0.9 and 0.11 is the smaller one."):
            with self.subTest(answer=answer):
                self.assertEqual(vq.larger_claims(answer, "0.9", "0.11"), [])
                self.assertFalse(judge("0.9>0.11", answer))

    def test_strip_think(self):
        if not hasattr(vq, "THOUGHT_TAGS"):
            self.skipTest("verify_quality.py before [thought] handling")
        self.assertEqual(vq.strip_think("<think>a</think>\n\n42"), "42")
        self.assertEqual(vq.strip_think("reasoning</think>42"), "42")  # the template opened <think> in the prompt
        self.assertEqual(vq.strip_think("[thought] 42 [/thought]\n\n7"), "7")
        self.assertEqual(vq.strip_think("<think>17 + 25 = 42, so"), "")  # cut off mid-thought
        self.assertEqual(vq.strip_think("42"), "42")


# The eight answers of udgamlabs/alder-1.6b (revision f306965c) in float32 transformers on the Mac CPU, greedy
# (2026-12-06): the source model answers 4 of the 8 right.
ALDER_FLOAT32 = {
    "17+25=42": "42.",
    "capital=Tokyo": "Tokyo.",
    "opp(hot)=cold": "cold.",
    "days/week=7": "Monday is the 1st day of the week. Tuesday is the 2nd, Wednesday the 3rd, Thursday the 4th, "
                   "Friday the 5th, Saturday the 6th, Sunday the 7th, and so on.",
    "thanks(fr)=merci": "Bonjour! I'm sorry, but I don't have a direct translation for \"thank you\" in French. "
                        "However, you can say \"bonjour\" (literally \"hello\") in French, which is a common way to "
                        "express gratitude.",
    "8*7=56": "56.",
    "0.9>0.11": "0.11 is larger than 0.09.",
    "rhyme=blue": "violet",
}
RIGHT8 = {"17+25=42": "42", "capital=Tokyo": "Tokyo", "opp(hot)=cold": "cold", "days/week=7": "7",
          "thanks(fr)=merci": "Merci", "8*7=56": "56", "0.9>0.11": "0.9 is larger.", "rhyme=blue": "blue"}

FAKE_VERIFIER = '''import json, os, sys
answers = json.load(open(os.environ["FAKE_ANSWERS"]))
print("OUTPUT: [" + answers[sys.argv[2]].replace("\\n", "⏎") + "]")
'''


@unittest.skipUnless(hasattr(vq, "reference_score"), "verify_quality.py before --reference")
class ReferenceBar(unittest.TestCase):
    """--reference: the bar is the float32 source model's own score, never above --min-correct."""

    def setUp(self):
        import tempfile
        self.dir = Path(tempfile.mkdtemp(prefix="vq-ref-"))
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)

    def reference(self, answers, dtype="float32", drop=None, extra=()):
        prompts = [{"id": f"gate-{i:02d}", "label": label,
                    "messages": [{"role": "user", "content": q + vq.SUFFIX}], "decoded_text": answers[label]}
                   for i, (label, q, _) in enumerate(vq.QUESTIONS, 1) if label != drop]
        prompts += [{"id": "chat-01", "messages": [{"role": "user", "content": "Hi"}], "decoded_text": "Hello."}]
        prompts += list(extra)
        path = self.dir / f"ref-{len(list(self.dir.iterdir()))}.json"
        path.write_text(json.dumps({"dtype": dtype, "prompts": prompts}))
        return path

    def gate(self, candidate, *extra):
        """(exit code, JSON report) of verify_quality.py on a fake model whose answers are `candidate`."""
        import subprocess
        import sys
        model = self.dir / "m.litertlm"
        model.write_bytes(b"x")
        verifier = self.dir / "fake_verifier.py"
        verifier.write_text(FAKE_VERIFIER)
        answers = self.dir / "answers.json"
        answers.write_text(json.dumps({q + vq.SUFFIX: candidate[label] for label, q, _ in vq.QUESTIONS}))
        out = self.dir / "report.json"
        proc = subprocess.run([sys.executable, PATH, str(model), "--verifier", str(verifier), "--json", str(out),
                               *extra], capture_output=True, text=True,
                              env=dict(os.environ, FAKE_ANSWERS=str(answers)))
        return proc.returncode, (json.loads(out.read_text()) if out.exists() else None)

    def test_reference_score_alder(self):
        score, oks = vq.reference_score(self.reference(ALDER_FLOAT32))
        self.assertEqual(score, 4)
        self.assertEqual([label for label, ok in oks.items() if not ok],
                         ["days/week=7", "thanks(fr)=merci", "0.9>0.11", "rhyme=blue"])

    def test_bad_references_refused(self):
        bad = [self.reference(ALDER_FLOAT32, dtype="bfloat16"),
               self.reference(ALDER_FLOAT32, drop="rhyme=blue"),
               self.reference(ALDER_FLOAT32, extra=[{"messages": [{"role": "user", "content": vq.QUESTIONS[0][1]
                                                                   + vq.SUFFIX}], "decoded_text": "42"}])]
        missing = self.dir / "none.json"
        for path in bad + [missing]:
            with self.subTest(path=path.name), self.assertRaises(vq.ReferenceFileError):
                vq.reference_score(path)
        rc, report = self.gate(ALDER_FLOAT32, "--reference", str(bad[0]))
        self.assertEqual((rc, report), (2, None))

    def test_source_answers_pass_with_reference_only(self):
        rc, report = self.gate(ALDER_FLOAT32)
        self.assertEqual((rc, report["score"], report["min_correct"], report["passed"]), (1, 4, 6, False))
        self.assertNotIn("reference", report)
        rc, report = self.gate(ALDER_FLOAT32, "--reference", str(self.reference(ALDER_FLOAT32)))
        self.assertEqual((rc, report["score"], report["min_correct"], report["passed"]), (0, 4, 4, True))
        self.assertEqual((report["min_correct_asked"], report["reference"]["score"]), (6, 4))

    def test_below_the_source_fails(self):
        worse = dict(ALDER_FLOAT32, **{"8*7=56": "54."})
        rc, report = self.gate(worse, "--reference", str(self.reference(ALDER_FLOAT32)))
        self.assertEqual((rc, report["score"], report["min_correct"]), (1, 3, 4))

    def test_bar_never_above_min_correct(self):
        ref = str(self.reference(RIGHT8))
        six = dict(RIGHT8, **{"rhyme=blue": "violet", "0.9>0.11": "0.11"})
        rc, report = self.gate(six, "--reference", ref)
        self.assertEqual((rc, report["score"], report["min_correct"]), (0, 6, 6))
        rc, report = self.gate(six, "--reference", ref, "--min-correct", "7")
        self.assertEqual((rc, report["min_correct"]), (1, 7))

    def test_degenerate_still_fails(self):
        loop = dict(ALDER_FLOAT32, **{"thanks(fr)=merci": "merci merci merci merci merci merci merci merci merci "
                                                          "merci merci merci"})
        rc, report = self.gate(loop, "--reference", str(self.reference(ALDER_FLOAT32)))
        self.assertEqual((rc, report["score"], report["min_correct"], report["degenerate"], report["passed"]),
                         (1, 5, 4, True, False))

    def test_compare_degenerate_replies_by_question(self):
        # Both runs loop on French. Only the bundle loses Tokyo and ends inside a thought.
        reference = dict(RIGHT8, **{"thanks(fr)=merci": "merci " * 12})
        bundle = dict(reference, **{"capital=Tokyo": "<think>Tokyo"})
        rc, report = self.gate(bundle, "--reference", str(self.reference(reference)))
        self.assertEqual((rc, report["passed"]), (1, False))
        self.assertEqual(report["source_comparison"], {
            "outcome": "bundle_regression", "lost_correct": ["capital=Tokyo"], "newly_degenerate": ["capital=Tokyo"],
            "also_degenerate_in_source": ["thanks(fr)=merci"],
        })

    def test_reference_reasoning_not_scored(self):
        """The reference's answer is read after its reasoning, as the candidate's is."""
        think = dict(ALDER_FLOAT32, **{"rhyme=blue": "<think>violets are blue</think>violet",
                                       "0.9>0.11": "<think>0.9 is larger</think>0.9 is larger."})
        score, oks = vq.reference_score(self.reference(think))
        self.assertEqual((score, oks["rhyme=blue"], oks["0.9>0.11"]), (5, False, True))


if __name__ == "__main__":
    unittest.main()

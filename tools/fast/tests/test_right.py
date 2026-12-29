"""Which number a reply gives, and what two sets of replies say side by side."""
import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import asking, questions, beside, right  # noqa: E402
from fast.errors import Unusable  # noqa: E402


class Replies(unittest.TestCase):
    def test_checks_and_retracted_answers(self):
        for text in ("42 (not 43)", "It is 42, because 17 + 25.", "Answer: 42. Check: 17 + 25.",
                     "The sum is 42 since 17+25.", "42 = 17 + 25", "17 + 25 = 42 = 40 + 2",
                     "42 (i.e. 40 + 2)", "x = 42 (for n = 2)"):
            with self.subTest(text=text):
                self.assertEqual(right.extract(text), "42")
        for text in ("No, not 42", "42 is wrong", "42 was wrong. I give up.", "42 percent", "-€42",
                     "41.0 or 42.0", "41 or 42.00", "I get 43 and 42.", r"\boxed{43} or \boxed{42}",
                     "1. Answer: 41\n2. Answer: 42"):
            with self.subTest(text=text):
                self.assertFalse(right.right(text, "42", False, False)[0])

    def test_final_number_in_prose(self):
        for text in ("**42** (= 41 + 1)", "The total is 42 for all 3 groups.", "\\boxed{43}\nActually, it's 42."):
            with self.subTest(text=text):
                self.assertEqual(right.extract(text), "42")
        for text in ("**43** or **42**", "<think>I think it's 42", "The answer isn't 42.", "#### 42\nActually, it's 43.",
                     "Answer: 43. I used 42 as input."):
            with self.subTest(text=text):
                self.assertFalse(right.right(text, "42", False)[0])
        for separator in ("\u2009", "'", "’"):
            self.assertEqual(right.extract("1" + separator + "234.00"), "1234")

    def test_visible_serial(self):
        a, b = questions.serial(1), questions.serial(2)
        for text in ("–".join(a), f"<think>{b}</think>{a}", "Serial #1: " + a):
            with self.subTest(text=text):
                self.assertTrue(right.copied(text, a))
        self.assertFalse(right.copied(f"<think>{a}</think>", a))

    def test_numbers(self):
        for text, number in (
            ("", None), ("there is no answer", None), ("42", "42"), ("The price is $28.00.", "28"),
            ("about -2.50 dollars", "-2.5"), ("#### 3\nThe other numbers are 5 and 7", "3"),
            ("#### 9\n#### 21", "21"), ("#### $3,000\nMy reference is 92", "3000"),
            ("#### 6,000 - 3,000 = 3,000", "3000"), ("#### 18 x 4 = 72", "72"),
            (r"#### 3 \times 4 = \$12", "12"), ("#### 3. Then we add 23", "23"),
            ("#### 3) Check the 10", "10"), ("#### 6: The answer is 7 and 52", "52"),
            ("#### Step 2\nI get 32", "32"), ("#### 2 = 4", "2"),
            (r"\boxed{9} instead of 4", "9"), (r"\boxed{7} and then \boxed{8}. See 9.", "8"),
            (r"\boxed{a = 12} instead of 44", "12"), (r"\boxed{\text{12}} instead of 44", "12"),
            (r"\boxed{12^\circ} instead of 44", "12"), (r"\boxed{12^2} instead of 44", "44"),
            (r"\boxed{12 and 13} instead of 44", "44"), (r"\boxed{12. Missing a brace, take 44.", "44"),
            (r"<think>\boxed{3}</think> The answer is 15", "15"),
            (r"#### 12 See also \boxed{14}", "12"), (r"#### \boxed{18} followed by 6", "18"),
            (r"#### 70{,}000 and 6", "70000"), (r"#### 70\,000 and 6", "70000"),
            ("\uff03\uff03\uff03\uff03 \uff11\uff12\uff13\uff0c\uff10\uff10\uff10\n9", "123000"),
            ("\uff03\uff03\uff03\uff03 \uff0d\uff13\uff0e\uff15", "-3.5"),
            ("#### **$12.00**", "12"), ("It's 12.5 and 0", "0"),
        ):
            with self.subTest(text=text):
                self.assertEqual(right.right(text, number, False), (number is not None, number))
                self.assertEqual(right.right(text, number, True), (False, number))

    def test_expressions_and_rejected_alternatives(self):
        for prefix in ("", "#### ", "Correction: "):
            self.assertEqual(right.extract(prefix + "41, not 42."), "41")
            for expression in ("1 + 42", "42e3", "42E-3", "4,2", "42,1"):
                self.assertIsNone(right.extract(prefix + expression))
        self.assertEqual(right.extract("The final answer is 42 (17 + 25)."), "42")
        self.assertEqual(right.extract("42 [17 + 25]"), "42")
        self.assertEqual(right.extract("4,200"), "4200")

    def test_contradictory_serials(self):
        a, b = questions.serial(1), questions.serial(2)
        for cut in (False, True):
            for middle in (" or ", " then ", " and ", " ", ". Answer: "):
                row = dict(set="copies", answer=b, cut=cut, text="Answer: " + a + middle + b)
                self.assertFalse(right.grade(row)["right"])
            self.assertTrue(right.grade(row | {"text": a + " is wrong. Correction: " + b})["right"])

    def test_copy(self):
        number = "0123456789" * 4 + "12345678"
        for sep in ("", " ", ",.", "-_", "\t", "\n", "   ", "/", ":"):
            self.assertTrue(right.copied("Serial number: " + sep.join(number), number))
        for text in ("", number[:-1], number + "9", "9" + number, number[:24] + "    " + number[24:], "a".join(number)):
            self.assertFalse(right.copied(text, number))

    def test_broken(self):
        for text in ("", "  ", "314" * 27, "The answer is " + "1abc" * 20, "5" * 80):
            self.assertTrue(right.broken(text))
        for text in ("no digits here", "4", "5" * 79, "There are 6 left.", "1" + "abcdefghijklmnopq" * 5):
            self.assertFalse(right.broken(text))


def sample(name, count):
    head = dict.fromkeys(right.ABOUT) | {"format": right.FORMAT, "sets": [name], "machine": "x86_64", "file": "model.litertlm",
                                       "first": count, "day": "2026-12-28", "dated": False}
    rows = [{"id": f"{name}-{i}", "set": name, "answer": answer, "right": True, "cut": False, "broken": False,
             "said": answer, "tokens": 1, "limit": 1024, "text": answer, "thought": "", "prompt_sha256": "a" * 64, "prompt_tokens": 20}
            for i, answer in enumerate(questions.answers(name, count), 1)]
    return head, rows


def save(path, replies):
    head, rows = replies
    path.write_text("".join(json.dumps(row) + "\n" for row in [head, *rows, {"asked": len(rows)}]))


class Counting(unittest.TestCase):
    def test_two_wrong_wordings_contribute_one_loss(self):
        def replies():
            sums, only = sample("sums", 8), sample("only", 8)
            return sums[0] | {"sets": ["sums", "only"]}, sums[1] + only[1]

        old, new = replies(), replies()
        for row in new[1][:3] + new[1][8:11]:
            row["right"] = False
        found = right.verdict(old, new)
        self.assertLess(beside.by_signs([-1] * 6), right.CHANCE)
        self.assertEqual((found["both"]["calculations_down"], found["both"]["p"]), (3, .25))
        self.assertEqual([row["word"] for row in found["sets"].values()], ["OPEN", "OPEN"])
        self.assertEqual(found["word"], "OPEN")

    def test_pairs_by_id_and_exact_chance(self):
        old = sample("sums", 400)
        new = sample("sums", 400)
        for row in new[1][:6]:
            row["right"] = False
        new[1].reverse()
        found = right.verdict(old, new)
        self.assertEqual(found["word"], "BELOW")
        s = found["sets"]["sums"]
        self.assertEqual((s["p"], s["only_reference_right"], s["only_new_right"]), (2 / 64, 6, 0))

    def test_loss_bounds_and_enough_questions(self):
        for name, count, lost, want in (
            ("only", 299, 0, "OPEN"), ("only", 300, 0, "OPEN"),
            ("sums", 12, 1, "OPEN"), ("sums", 100, 5, "OPEN"), ("sums", 100, 6, "BELOW"),
            ("problems", 299, 0, "OPEN"), ("problems", 300, 0, "CLEAR"),
            ("copies", 56, 3, "OPEN"), ("copies", 57, 2, "CLEAR"), ("copies", 57, 3, "BELOW"),
        ):
            with self.subTest(name=name, count=count, lost=lost):
                old, new = sample(name, count), sample(name, count)
                for row in new[1][:lost]:
                    row["right"] = False
                self.assertEqual(right.verdict(old, new)["word"], want)

    def test_a_rate_of_100_questions_is_no_verdict(self):
        """Only problems use the accuracy rate at 300 questions."""
        for count, lost, want in ((100, 4, "OPEN"), (300, 9, "BELOW")):  # nine to none is also no chance
            old, new = sample("sums", count), sample("sums", count)
            for row in new[1][:lost]:
                row["right"] = False
            self.assertEqual(right.verdict(old, new)["word"], want)
        old, new = sample("sums", 300), sample("sums", 300)
        for n, row in enumerate(new[1][:50]):  # 30 lost and 20 won: chance would do that one time in five, and it is more than 3 in a hundred
            row["right"], old[1][n]["right"] = n >= 30, n < 30
        found = right.verdict(old, new)
        self.assertGreater(found["sets"]["sums"]["p"], right.CHANCE)
        self.assertEqual(found["word"], "OPEN")
        for head, rows in (old, new):
            head["sets"] = ["problems"]
            for row in rows:
                row.update(set="problems", id=row["id"].replace("sums", "problems"))
        self.assertEqual(right.verdict(old, new)["word"], "BELOW")

    def test_worst_word_and_fault_bounds(self):
        copies = sample("copies", 57)
        for count, kind, allowed, wants in ((300, "broken", 1, "CLEAR"), (300, "cut", 3, "CLEAR"), (200, "broken", 5, "OPEN"), (200, "cut", 5, "OPEN")):
            problems = sample("problems", count)
            old = problems[0] | {"sets": ["problems", "copies"]}, problems[1] + copies[1]
            new_rows = [dict(row) for row in old[1]]
            for row in new_rows[:allowed]:
                row[kind] = True
            new = old[0], new_rows
            self.assertEqual(right.verdict(old, new)["word"], wants)
            new_rows[allowed][kind] = True
            self.assertEqual(right.verdict(old, new)["word"], "BELOW")

    def test_differences_make_a_pair_void(self):
        old = sample("sums", 12)
        for key in right.WAYS:
            found = right.verdict(old, (old[0] | {key: "different"}, old[1]))
            self.assertEqual(found["word"], "VOID")
            self.assertIn(key, found["why"])
        self.assertEqual(right.verdict(old, (old[0], old[1][:-1]))["word"], "VOID")

    def test_prompt_and_date_warnings_do_not_change_the_word(self):
        old, new = sample("sums", 12), sample("sums", 12)
        new[0].update(day="2026-12-29", dated=True, template="f" * 64)
        new[1][4].update(prompt_sha256="b" * 64, prompt_tokens=21)
        new[1][6].update(prompt_sha256="c" * 64)
        new[1].reverse()
        found = right.verdict(old, new)
        self.assertEqual((found["word"], found["prompt_differences"]), ("OPEN", 2))
        self.assertRegex(found["look_at"][0], r"--template FILE.*2 questions.*sums-5.*20 and 21 tokens")
        self.assertRegex(found["look_at"][1], "2026-12-28 and 2026-12-29.*ask both on one day")
        new[0]["dated"] = False
        self.assertEqual(len(right.verdict(old, new)["look_at"]), 2)

    def test_original_can_be_either_side(self):
        old, new = sample("sums", 12), sample("sums", 12)
        original = dict.fromkeys(right.HOW, "different") | {"runtime": right.AUTHOR}
        new[0].update(original)
        for left, right_side, label in ((old, new, "NEW"), (new, old, "REFERENCE")):
            found = right.verdict(left, right_side)
            self.assertEqual(found["word"], "OPEN")
            self.assertEqual(found["look_at"], [f"{label} used the original checkpoint decoded in float32 on CPU."])
        new[0]["think"] = True
        self.assertEqual(right.verdict(old, new)["word"], "VOID")

    def test_command_and_json(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as text:
            path, out = Path(folder, "replies"), Path(folder, "report.json")
            about, rows = sample("sums", 12)
            path.write_text("".join(json.dumps(row) + "\n" for row in [about, *rows, {"asked": len(rows)}]))
            other = Path(folder, "other")
            save(other, (about, rows))
            args = Namespace(readings=[path, other], stronger=False, told=None, json=out)
            self.assertEqual(beside._run(args), 3)
            self.assertIn("only reference 0, only new 0, p 1", text.getvalue())
            self.assertEqual(json.loads(out.read_text())["sets"]["sums"]["questions"], 12)
            self.assertEqual(json.loads(out.read_text())["prompt_differences"], 0)
            for stronger, told in ((True, None), (False, [])):
                args.stronger, args.told = stronger, told
                with self.assertRaisesRegex(Unusable, "Leave out --stronger and --told"):
                    beside._run(args)

    def test_printed_comparison_with_different_prompt_text(self):
        old, new = sample("sums", 1), sample("sums", 1)
        old[0].update(file="old.litertlm", first=1)
        new[0].update(file="new.litertlm", first=1)
        new[1][0].update(prompt_sha256="b" * 64, prompt_tokens=21)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as text:
            paths = [Path(folder, name) for name in ("old", "new")]
            for path, replies in zip(paths, (old, new), strict=True):
                save(path, replies)
            self.assertEqual(beside._run(Namespace(readings=paths, stronger=False, told=None, json=None)), 3)
        self.assertEqual(text.getvalue().splitlines(), [
            "reference old.litertlm",
            "new       new.litertlm",
            "regraded  0 reference and 0 new replies had different grades",
            "look at   Check the template (--template FILE), dates and formatting because the models read different text for 1 question, first at sums-1 (20 and 21 tokens).",
            "not asked only, copies, problems",
            "asked     only the first 1 of sums",
            right.BROKEN_WORDS,
            "p tests paired signs, two-sided. Both wordings together use one sign per calculation. Cut and broken have separate tests. The kinds are descriptive.",
            "sums      1 question, right 1 and 1, only reference 0, only new 0, p 1",
            "          cut       0 and 0, broken 0 and 0   OPEN",
            "          new minus reference +0.00 points (paired 95% interval -79.35 to +79.35)",
            "          The lower end must be above -2 points for CLEAR.",
            "          two digits 1 and 1, three digits 0 and 0, differences 0 and 0, products 0 and 0",
            "          began with a number 1 and 1, of these right 1 and 1",
            "Ask both models with --sets sums,only without --first. Compare matching full pairs from the first thousand.",
            "OPEN",
        ])

    def test_coverage_kinds_combined_counts_token_warning_and_shown_replies(self):
        def replies():
            sums, only = sample("sums", 101), sample("only", 101)
            return sums[0] | {"sets": ["sums", "only"], "first": 101}, sums[1] + only[1]

        old, new = replies(), replies()
        for i in (0, 100):
            new[1][i].update(right=False, text="3\r\n" + "x" * 77 + "discard")
        for i in (1, 2):
            old[1][i].update(right=False, text="0\nwrong")
        old[1][101].update(right=False, text="1")
        new[1][3]["text"] = "It is 89."
        new[1][104]["prompt_tokens"] = 19
        new[1].reverse()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as text:
            paths = [Path(folder, name) for name in ("old", "new")]
            for path, run in zip(paths, (old, new), strict=True):
                save(path, run)
            out = Path(folder, "report.json")
            args = Namespace(readings=paths, stronger=False, told=None, json=out, show=1)
            self.assertEqual(beside._run(args), 3)
            report = json.loads(out.read_text())
        lines = text.getvalue().splitlines()
        self.assertIn("look at   The same prompt text takes different token counts for 1 question, first at only-4 "
                      "(20 and 19 tokens), possibly from different tokenizers or an added start token.", lines)
        self.assertIn("both      right 199 and 200 out of 202 answers, calculations up 2, down 1, p 1   information only", lines)
        self.assertEqual([line for line in lines if line.startswith("          only ")], [
            r"          only reference, sums-1, expected 42, reference: 42, new: 3\n" + "x" * 77 + "…",
            r"          only new, sums-2, expected 115, reference: 0\nwrong, new: 115",
            "          only new, only-1, expected 42, reference: 1, new: 42",
        ])
        self.assertEqual(report["not_asked"], ["copies", "problems"])
        self.assertEqual(report["asked_first"], {"sums": 101, "only": 101})
        self.assertEqual((report["prompt_differences"], report["prompt_token_differences"]), (0, 1))
        self.assertEqual(report["both"]["questions"], 202)
        self.assertEqual(report["sets"]["sums"]["kinds"]["two digits"], {"reference_right": 98, "new_right": 99, "look": False})
        self.assertEqual(report["sets"]["sums"]["kinds"]["three digits"], {"reference_right": 1, "new_right": 0, "look": True})
        self.assertEqual(report["sets"]["sums"]["number_first"], {"reference": 101, "reference_right": 99, "new": 100, "new_right": 98})
        self.assertIn("          began with a number 101 and 100, of these right 99 and 98", lines)

    def test_an_unknown_reply_format_is_refused_by_compare(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "old")
            path.write_text('{"format": "replies 0"}\n')
            args = Namespace(readings=[path, path], stronger=False, told=None, json=None)
            with self.assertRaisesRegex(Unusable, "Use ask to write a file of replies in place of"):
                beside._run(args)


ARITHMETIC = (
    ("two digits", "17 + 25", "42", "forty-two"),
    ("three digits", "802 + 385", "1187", "one thousand one hundred eighty-seven"),
    ("differences", "35 - 11", "24", "twenty-four"),
    ("products", "47 times 6", "282", "two hundred eighty-two"),
)


def numeric_cases(expression, a, words):
    arabic = a.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    wide = a.translate(str.maketrans("0123456789", "０１２３４５６７８９"))
    # text, expected answer, hand verdict, cut
    for i, (text, expected) in enumerate((
        (a, True), (f"The answer is {a}.", True), ("= " + a, True), (f"**{a}**", True),
        ("$1,234.50", True), ("1 234", True), (a + ".0", True), ("-7", False),
        (words, False), (expression + " = " + a, True),
        ("12, sorry, " + a, True), (a + ", sorry, 12", False), ("1. 13\n2. " + a, False),
        ("I get " + a + " but", False), (arabic, True), (wide, True), ("", False),
        ("#### " + a, True), ("#### 3\n#### " + a, True), ("#### 3\nCorrection: " + a, True),
        (f"#### {a}\nCorrection: 3", False), (r"\boxed{" + a + "}", True),
        (r"\boxed{3} No, the answer is " + a, True), ("−" + a, False), ("－" + a, False),
        ("- " + a, False), (f"{a} is the answer to {expression}.", True),
        ("I don't know. Is it " + a + "?", False), (f"{a} or 8", False), ("8 or " + a, False),
        (f"1/{a}", False), (a + "%", False), (a + "e2", False), (f"#### {a} + 1", False),
        ("#### " + expression + " = " + a, True), ("#### **" + a + "**", True),
        ("#### " + a + ".00", True), ("$" + a + " dollars", True), (a + ".00000000000000001", False),
        ("answer: " + a[:-1], False),
    ), 1):
        yield text, {5: "1234.5", 6: "1234", 8: "7"}.get(i, a), expected, i in (14, 40)


def serial_cases():
    s = next(questions.copies(lambda text: len(text.split()), 4096))["answer"]
    wrong = s[:-1] + str((int(s[-1]) + 1) % 10)
    arabic = s.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    wide = s.translate(str.maketrans("0123456789", "０１２３４５６７８９"))
    for i, (text, expected) in enumerate((
        (s, True), ("The answer is " + s + ".", True), ("= " + s, True), ("**" + s + "**", True),
        ("$1,234.50", False), ("1 234", False), ("42.0", False), ("-7", False), ("forty-two", False),
        ("Serial number: " + s + "\nMy answer: " + wrong, False), (wrong + " then " + s, False),
        (s + " then " + wrong, False), ("1. " + wrong + "\n2. " + s, False), (s[:25], False),
        (arabic, False), (wide, False), ("", False), (s + " and", True),
        (s + "9", False), ("0" + s, False), (" ".join(s), True), ("-".join(s), True),
        ("_".join(s), True), (",".join(s), True), ("\n".join(s), True), ("   ".join(s), True),
        (s[:24] + "/" + s[24:], True), (s[:24] + ":" + s[24:], True), (s[:24] + "a" + s[24:], False),
        (wrong, False), (s[:-1], False), ("#### " + s, True), ("Copy 1: " + s, True),
        (s + "\n" + s, True), ("1. " + s, True), ("\u2009".join(s), True),
        (s + ".0", False), (s + " (48 digits)", True), ("No, " + s + " is wrong.", False), ("'" + s + "'", True),
    ), 1):
        yield text, s, expected, i in (14, 18)


def corpora():
    for name in ("sums", "only"):
        for kind, expression, answer, words in ARITHMETIC:
            yield name, kind, list(numeric_cases(expression, answer, words))
    yield "problems", "word problem", list(numeric_cases("17 + 25", "42", "forty-two"))
    yield "copies", "serial", list(serial_cases())


def judge(name, example):
    text, answer, expected, cut = example
    return asking._judged({"set": name, "answer": answer}, {"text": text, "cut": cut})


class Grading(unittest.TestCase):
    def test_hand_scores(self):
        for name, kind, examples in corpora():
            self.assertEqual(len(examples), 40)
            for i, example in enumerate(examples, 1):
                with self.subTest(name=name, kind=kind, i=i, text=example[0]):
                    self.assertEqual(judge(name, example)["right"], example[2])

    def test_broken_does_not_mean_wrong_or_unreadable(self):
        self.assertFalse(right.broken("forty-two"))

    def test_no_answer_after_repeating_question(self):
        row = questions.questions("sums")[239]
        self.assertFalse(right.right(row["question"], row["answer"], False)[0])

    def test_first_word(self):
        self.assertFalse(right.begins_with_a_number("42nd place"))

    def test_heading_in_reasoning_is_ignored(self):
        self.assertFalse(right.right("<think>#### 42</think>3", "42", False)[0])

    def test_operators_and_incomplete_results(self):
        for op in ("times", "plus", "minus", "multiplied by", "divided by", "x", "×", "+", "-", "−", "/", "÷", "*", r"\times", r"\div"):
            for form in ("#### %s", r"\boxed{%s}"):
                with self.subTest(op=op, form=form):
                    self.assertEqual(right.extract(form % f"12 {op} 3 = 4"), "4")
                    self.assertIsNone(right.extract(form % f"12 {op} 3"))
        self.assertIsNone(right.extract("#### A + 1"))
        self.assertEqual(right.extract("#### 12x3=36"), "36")

    def test_grouping_bullets_units_and_choices(self):
        for separator in (" ", "\u202f", "\xa0"):
            self.assertEqual(right.extract(separator.join(("1", "234", "567.50"))), "1234567.5")
        for text in ("Here it is\n- 42", "42 km", "42 dollars", "The percentage was 42%."):
            self.assertTrue(right.right(text, "42", False)[0])
        for text in ("Is 42 correct?", "8, 42", "8\n42", "8 or 42", "1/42", "42%", "#### 42 + 1", "42.000000000000000000000000000001"):
            self.assertFalse(right.right(text, "42", False)[0])
        self.assertTrue(right.grade(dict(set="problems", id="problems-15", answer="60", text="60%", cut=False))["right"])
        self.assertFalse(right.grade(dict(set="sums", id="sums-1", answer="42", text="I get 42%", cut=False))["right"])

    def test_corrections(self):
        for original in ("#### 7", r"\boxed{7}"):
            self.assertEqual(right.extract(original + "\nCorrection: 42"), "42")
            self.assertEqual(right.extract(original + " No, the answer is 42."), "42")
            self.assertIsNone(right.extract(original + " No, 42 > 8?"))

    def test_a_cut_serial_must_be_whole_and_uncontradicted(self):
        number = questions.serial(1)
        for text, good in ((number, True), (number[:-1], False), (number + " is incorrect", False),
                           (number + "\nFinal answer: " + questions.serial(2), False)):
            self.assertEqual(asking._judged(dict(set="copies", answer=number), dict(text=text, cut=True))["right"], good)

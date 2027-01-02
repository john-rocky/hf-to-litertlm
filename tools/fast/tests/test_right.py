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
from fast import asking, questions, beside, recall, right  # noqa: E402
from fast.errors import Unusable  # noqa: E402


class Replies(unittest.TestCase):
    def test_numeric_notation_and_stated_results(self):
        for text, number in (
            ("I get 0, not **42**.", "0"), ("**42** because 17 + 25.", "42"),
            ("#### 42. Explanation:\n17 + 25", "42"), ("#### 42. I used 17 and 25.\nDone.", "42"),
            ("#### 42. I checked twice.\n#### 43", "43"), (r"#### 42^\circ", "42"),
            ("#### 42\n#### +43", "43"), ("#### 43\n#### +42", "42"), ("42\nAnswer: 42", "42"), ("41\nAnswer: 42", "42"),
            ("Answer: 41\nAnswer: 42", "42"), ("- Answer: 41\n- Answer: 42", None), ("* Answer: +41\n* Answer: +42", None),
            ("42 is the sum of 17 and 25.", "42"), ("31 is the difference of 60 and 30.", "31"), ("42 is the product of 7 and 6.", "42"),
            ("42 is the quotient of 84 and 2.", "42"), ("Step 1. The total is the sum of the prices. I get 42.", "42"),
            ("#### 1. Find the price\nThe answer is 42.", "42"), ("#### 1. Find the price\nI used 25.", "1"),
            ("#### 1. Find the price\n\\boxed{42}", "42"), ("#### 42: Explanation\n#### 43", "43"),
            ("#### 1. Cost of the pens\n5 x 3 = 15\n#### 2. Cost of the ink\n9 x 3 = 27\n\nThe answer is 42.", "42"),
            ("#### 1. **Pens**\n5 x 3 = 15\n#### 2. **All of it**\n15 + 27 = 42", "42"), ("#### 2. Pens\n#### 42", "42"),
            ("The answer is 42%.\n\n#### 42", "42"), ("#### 42\n\nSo the answer is 420.", "42"), ("I used 25.\n#### <number> 42", "42"), ("The answer is 7.\n#### <42>", "42"),
            (r"The answer is 42\frac{1}{2}", None), ("The answer is **42**/**43**", None),
            ("The answer is 42**2", None), (r"\boxed{\boxed{42} + 1 = 43}", "43"),
            ("The answer is 42%. I used 25.", None), ("The answer is 42^2", None),
            ("The answer is **42**/43", None), ("The answer is 42 1/2. I used 25.", None),
            (r"\boxed{\dfrac{1}{42}}", None), (r"\boxed{41\text{ to }42}", None),
            ("The answer is 42. The answer is: 43.", "43"), ('The answer to "What is 17 + 25?" is 42.', "42"),
            ("#### 1. Add the numbers\n#### 42", "42"), ("The answer is 42. I used 1/2.", "42"),
            ("42 m/s^2", "42"), ("−\xa042", "-42"),
            (".42", "0.42"), ("− $42", "-42"), ("− .42", "-0.42"), ("Result\n− 42", "-42"),
            ("1/42 is the answer to 17+25.", None), ("The answer is 43. I added 17 and 42.", "43"),
            ("The answer is 42. I added 17 and 25.", "42"), ("٤٢٫٠٠", "42"), ("42,00", "42"), ("42 m^2", "42"),
            ("The answer to 17 + 25 is **42**. I used 25.", "42"), ("١٬٢٣٤٫٥", "1234.5"),
            ("#### 42. I added 17 and 25.", "42"), (r"\boxed{42 cm^{2}}. I used 25.", "42"),
            ("42 is the answer to 17+25. The answer is 43.", "43"),
            ("The answer is 42. #### 42.00", "42"), ("The answer is 43. The answer is 42.", "42"),
            (r"The answer is 43. \boxed{42}", "42"), ("41–42", None), ("between 41 and 42", None),
            ("The answer is 41 to 42.", None), ("#### 41-42", None), (r"\boxed{1/42}", None),
            ("The answer is 1/42. I used 42.", None), (r"\frac{1}{42} is the answer to 17+25.", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(right.right(text, "42", False, False), (number == "42", number))
                if number is not None:
                    self.assertTrue(right.right(text, number, False, False)[0])

    def test_both_wordings_and_directions(self):
        from test_compare_replies import both_wordings

        old, new = both_wordings(1000)
        for form, correct in ((".{}", False), ("− ${}", False), ("1/{} is the answer to 17+25.", False),
                              ("The answer is {}%. I used 25.", False), ("The answer is {}^2", False),
                              ("The answer is **{}**/43", False), ("The answer is {} 1/2. I used 25.", False),
                              (r"\boxed{{\dfrac{{1}}{{{}}}}}", False), (r"\boxed{{41\text{{ to }}{}}}", False),
                              ("The answer is {}. The answer is: 0.", False), ('The answer to "What is 17 + 25?" is {}.', True),
                              ("#### 1. Add the numbers\n#### {}", True), ("The answer is {}. I used 1/2.", True),
                              ("{} m/s^2", True), ("−\xa0{}", False),
                              ("The answer is 0. I used {}.", False), ("The answer is {}. I used 0.", True),
                              ("{}٫٠٠", True), ("{},00", True), ("{} m^2", True)):
            rows = new[1][:30] + new[1][1000:1030]
            for row in rows:
                row["text"] = form.format(row["answer"])
            right.regrade(rows)
            with self.subTest(form=form):
                result = right.verdict(old, new)
                self.assertEqual(result["word"], "CLEAR" if correct else "BELOW")
                self.assertEqual([s["new_right"] for s in result["sets"].values()], [1000 if correct else 970] * 2)
                self.assertEqual(right.verdict(new, old)["word"], "CLEAR")

    def test_common_answer_forms(self):
        for n in (17, 42, 1234):
            for text in (f"#### {n}", rf"\boxed{{{n}}}", f"**{n}**", f"The answer is {n}.", f"{n} units",
                         f"1. Add.\n2. Check.\n#### {n}", f"#### 1. Add\n#### {n}", f"{n-1} + 1 = {n}",
                         f"{n} ({n-1} + 1)", f"{n:,}"):
                self.assertTrue(right.right(text, str(n), False, False)[0], text)
            self.assertTrue(right.right(f"-{n}", str(-n), False, False)[0])
            self.assertTrue(right.right(f"The answer is {n}%.", str(n), False, True)[0])

    def test_visible_outside_thoughts(self):
        for text in ("42<think>check</think>", "4<think>one</think>2<think>two</think>",
                     "hidden</think>42<think>unfinished", "4<think>outer<think>inner</think></think>2"):
            self.assertEqual(right.visible(text), "42")
        old, new = sample("sums", 10), sample("sums", 10)
        for row in new[1]:
            row["text"] += "<think>check</think>"
        self.assertEqual(right.regrade(new[1]), 0)
        self.assertEqual(right.verdict(old, new)["word"], "OPEN")

    def test_long_replies(self):
        from time import process_time

        for text, good in ((" " * 20000, False), ("4" * 20000, False), ("a1" * 10000, False),
                           ("4 (1+" + "1" * 19995, False),
                           (r"\boxed{" * 2857 + "4", True), ("4" + " " * 19999, True)):
            start = process_time()
            result = right.right(text, "4", False, False)
            self.assertLess(process_time() - start, .05)
            self.assertEqual(result[0], good)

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

    def test_retracted_answer(self):
        text = "The answer is 42. I was wrong. It is 43."
        self.assertEqual(right.right(text, "42", False), (False, "43"))
        self.assertEqual(right.right(text, "43", False), (True, "43"))
        self.assertEqual(right.extract("The answer is 42. I was wrong about the 43 items."), "42")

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
            (r"#### 3 \times 4 = \$12", "12"), ("#### 3. Then we add 23", "3"),
            ("#### 3) Check the 10", "10"), ("#### 6: The answer is 7 and 52", "6"),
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
    if name in recall.CHATS:
        for row in rows:
            row.update(limit=80, last_limit=80)
            row["history"] = [dict(text="earlier", thought="", tokens=2, limit=80, cut=False) for _ in recall.chat_of(row)["messages"][:-1]]
    return head, rows


def save(path, replies):
    head, rows = replies
    path.write_text("".join(json.dumps(row) + "\n" for row in [head, *rows, {"asked": len(rows)}]))


class Counting(unittest.TestCase):
    def test_partial_rounds_and_full_limits(self):
        from test_compare_replies import both_wordings

        for n in (188, 189, 300, 500, 1000, 1001):
            with self.subTest(n=n):
                first, second = both_wordings(n), both_wordings(n, "2")
                if n >= 1000:
                    for header, rows in second:
                        header["first"] = None
                one = right.verdict(*first)
                both = right.verdict(*first, more=[second])
                if n < 1000:
                    self.assertEqual((one["word"], both["word"]), ("OPEN", "OPEN"))
                    self.assertIn("--sets sums,only without --first", one["next"])
                    self.assertIn("--sets sums,only,sums2,only2 without --first", both["next"])
                else:
                    self.assertEqual((one["word"], both["word"]), ("CLEAR", "CLEAR"))
                    for i, (head, _) in enumerate(first + second):
                        head.update(backend="gpu", gpu={"name": "same GPU"}, threads=4 if i < 2 else 8)
                    self.assertEqual(right.verdict(*first, more=[second])["word"], "CLEAR")
        for name in ("problems", "copies"):
            half = sample(name, 20)
            self.assertIn(f"--sets {name} without --first", right.verdict(half, half)["next"])

    def test_one_limit_must_explain_all_prefixes(self):
        from test_compare_replies import both_wordings

        first = both_wordings(300)
        def other(name, limit):
            return [(head | {"sets": [name], "first": limit, "set_sha256": {name: "c" * 64}}, sample(name, limit)[1])
                    for head, _ in first]

        for name in ("copies", "problems"):
            for limit in (300, None):
                short = other(name, limit)
                self.assertEqual(right.verdict(*first, more=[short])["word"], "OPEN")
                self.assertEqual(right.verdict(*short, more=[first])["word"], "OPEN")
        for limit in (299, 301, 1000):
            second = both_wordings(limit, "2")
            for pairs in ([first, second], [other("copies", 300), first, second]):
                found = right.verdict(*pairs[0], more=pairs[1:])
                self.assertEqual(found["word"], "VOID")
                self.assertIn("first", found["why"])

    def test_complete_wrong_cut_serial_is_an_answer(self):
        old, new = sample("copies", 57), sample("copies", 57)
        for row in new[1]:
            row.update(cut=True, text="0" * 48)
        right.regrade(new[1])
        self.assertFalse(any(row["right"] for row in new[1]))
        self.assertEqual(right.verdict(old, new)["word"], "BELOW")

    def test_no_complete_answer_on_either_side(self):
        for name in (*questions.SHORT, "facts", "names"):
            n = questions.SIZES[name]
            old, new = sample(name, n), sample(name, n)
            for text, cut in (("1", True), ("  ", False), ("<think>42", False)):
                for row in new[1]:
                    row.update(text=text, cut=cut, thought="42")
                right.regrade(new[1])
                for sides in ((old, new), (new, old)):
                    with self.subTest(name=name, text=text):
                        self.assertEqual(right.verdict(*sides)["word"], "VOID")
            new[1][0].update(text="wrong")
            self.assertEqual(right.verdict(old, new)["word"], "BELOW")
        old, new = sample("copies", 57), sample("copies", 57)
        for row in old[1] + new[1]:
            row["cut"] = True
        self.assertEqual(right.verdict(old, new)["word"], "CLEAR")

    def test_empty_second_round_is_void(self):
        from test_compare_replies import both_wordings

        first, second = both_wordings(30), both_wordings(30, "2")
        for row in second[1][1][:30]:
            row.update(text="", thought="42")
        right.regrade(second[1][1])
        self.assertEqual(right.verdict(*first, more=[second])["word"], "VOID")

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

    def test_copy_limit_in_guide(self):
        guide = (HERE.parent / "SMALLER.md").read_text(encoding="utf-8")
        self.assertRegex(guide, r"first file .*limit.*more than 5%.*cop.*cut replies")

    def test_a_thought_at_the_limit_says_nothing_about_a_copy(self):
        for before, after, rights, want in ((2, 20, 57, "BELOW"), (3, 20, 57, "CLEAR"), (20, 54, 57, "CLEAR"), (20, 54, 50, "BELOW")):
            with self.subTest(before=before, after=after, rights=rights):
                old, new = sample("copies", 57), sample("copies", 57)
                for cut, (_, rows) in ((before, old), (after, new)):
                    for n, row in enumerate(rows):
                        row.update(cut=n < cut, tokens=160 if n < cut else 34, limit=160)
                for row in new[1][rights:]:
                    row["right"] = False
                found = right.verdict(old, new)
                self.assertEqual(found["word"], want)
                self.assertEqual(any("is not judged" in note for note in found["look_at"]), before > 2)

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
            "not asked only, copies, problems, long",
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
            "answers   NEW unknown device, OLD unknown device. 1 compared, 1 identical, 1 right in both",
            "skipped   remaining questions (--first), question sets x4 (not requested)",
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
        self.assertEqual(report["not_asked"], ["copies", "problems", "long"])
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

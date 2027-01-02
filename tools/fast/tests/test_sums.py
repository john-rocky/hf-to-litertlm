"""Short arithmetic, from the file's chat template to the verdict on paired answers."""
import hashlib
import json
import operator
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_sums as sums
from fast import check_texts, decoder, metadata, pack, quantize, read_hf
from fast.chat_template import Chat
from fast.check_advice import advised
from fast.check_file import File
from fast.check_products import Products
from fast.errors import Refused
from tests import tiny_file
from tests.test_expert_checks import FORM, byte_tokenizer
from tests.test_original import HIDDEN, TEMPLATE, tensors, write_original
from tests.test_tool_calls import JSON, template

CASES = list(sums.questions())
FAST = Path(__file__).resolve().parent.parent / "fast.py"


class Questions(unittest.TestCase):
    def test_fixed(self):
        self.assertEqual(hashlib.sha256(str(CASES).encode()).hexdigest(), "4f090016436697be68ce4342caeccf364b5c18aa72a5ec5f542a683aa0f15628")
        self.assertEqual(Counter(k for k, *_ in CASES), dict.fromkeys(sums.KINDS, 30))
        self.assertEqual(len({expr for _, expr, _ in CASES}), 120)
        for kind, expr, answer in CASES:
            left, sign, right = expr.split()
            a, b = int(left), int(right)
            self.assertEqual(str({"+": operator.add, "-": operator.sub, "*": operator.mul}[sign](a, b)), answer)
            if sign == "-":
                self.assertTrue(kind == "differences" and 0 < b < a <= 999)
            elif sign == "*":
                self.assertTrue(kind == "products" and 10 <= a <= 99 and 1 <= b <= 9)
            else:
                digits = {"two-digit sums": 2, "three-digit sums": 3}[kind]
                self.assertEqual((len(left), len(right)), (digits, digits))

    def test_templates(self):
        end = "{{ '<|start|>assistant\\n' + ('<think>\\n' if enable_thinking | default(true) else '<think></think>') }}"
        plain = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
        start = "<|start|>user\n{}<|end|>\n<|start|>assistant\n"
        for text, form, stop in [(TEMPLATE, start, "<|end|>"), (plain, "user: {}\nassistant:", "\n"),
                                 (template(JSON, end=end), start + "<think></think>", "<|end|>")]:
            chat = Chat(text, {})
            for wordings in sums.FORMS.values():
                for i, (before, answer, after) in enumerate(sums.talks(chat.template, CASES, wordings)):
                    _, expr, number = CASES[i]
                    begun = "" if wordings is sums.ALONE else expr + " = "
                    self.assertEqual((before, answer, after), (form.format(wordings[i % 4].format(expr)) + begun, number, stop))

    def test_long_default(self):
        long = "{% if messages[0].role != 'system' %}{{ 'long' * 300 }}{% endif %}" + TEMPLATE
        before, *_ = next(sums.talks(Chat(long, {}).template, CASES))
        self.assertIn("<|start|>system", before)
        self.assertNotIn("long", before)

    def test_no_template(self):
        for source in (sums.template_of(SimpleNamespace(sections=[])), "", "{{ missing() }}", "nothing"):
            for wordings in sums.FORMS.values():
                before, answer, end = next(sums.talks(source, CASES, wordings))
                self.assertEqual(before + answer + end, "17 + 26 = 43\n81 - 35 = 46\n91 + 24 = 115\n")

    def test_space_in_the_first_token(self):
        tokens, a, b = sums.cut(lambda text: re.findall(r" ?[0-9]+|.", text), [], ("5 + 9 = ", "14", "!"))
        self.assertEqual(tokens[a:b], [" 14"])
        self.assertEqual("".join(tokens), "5 + 9 = 14!")

    def test_number_tokens(self):
        def hundreds(text):
            return [int(t) if t.isdigit() else 1000 + ord(t) for t in re.findall(r"\d{1,3}|.", text, re.S)]

        for talk in sums.talks(None, CASES):
            for tokenize in (hundreds, list):
                tokens, a, b = sums.cut(tokenize, [-1], talk)
                self.assertEqual(tokens[:a], [-1, *tokenize(talk[0])])
                self.assertEqual(tokens[a:b], tokenize(talk[1]))
                self.assertEqual(tokens[b:], tokenize(talk[2]))
                self.assertTrue(sums.right([(tokens, a, b)], [tokens[a:b]])[0])
                for i in range(a, b):
                    wrong = tokens[a:b]
                    wrong[i - a] = -1
                    self.assertFalse(sums.right([(tokens, a, b)], [wrong])[0])


class Judgment(unittest.TestCase):
    def test_edges(self):
        for lost, won, count, passed in ((5, 0, 120, True), (6, 0, 120, True), (7, 0, 120, False), (6, 1, 90, True), (13, 3, 90, True),
                                         (40, 30, 70, True), (29, 0, 29, True), (30, 0, 30, False)):
            before = [i < count for i in range(120)]
            after = [lost <= i < count + won for i in range(120)]
            line = sums.judge(CASES, before, after)
            self.assertIs(line.passed, passed, line)
            self.assertIs(line.details.get("shown", True), count >= 30)
            self.assertEqual((line.details["lost"], line.details["won"]), (lost, won))

    def test_exchanged_digits(self):
        def picks(original, rows, look_up, texts, pool, tell, products=None, ranges=None, *, answers):
            found = [[0] * (len(texts[0]) - 1)]
            for i, (tokens, (a, b)) in enumerate(zip(texts[1:], answers, strict=True)):
                answer = tokens[a:b]
                if products and (i == 0 or i >= 90):
                    answer = [ord("9") - t + ord("0") for t in answer]
                found.append(answer)
            return found

        def tokenize(module, path, data):
            return [[1] * 50] + [sums.cut(lambda text: list(map(ord, text)), [], talk) for talk in json.loads(data)[1:]], None

        products = SimpleNamespace(file=SimpleNamespace(sections=[]))
        with (patch.object(check_texts, "chances", side_effect=picks) as read,
              patch("fast.check_original.in_own_process", side_effect=tokenize),
              patch("fast.check_file.File"), patch.object(check_texts, "tables", return_value=[None]),
              patch("fast.check_rounding.finer", return_value=", or take --scales 32"),
              patch.object(check_texts, "TEXTS") as source):
            source.read_text.return_value = '[["English", "a story"]]'
            lines = dict(check_texts.readings("file", None, products, 1, True, True))
        self.assertEqual(read.call_count, 2)
        self.assertTrue(lines["texts"].passed)
        line = advised("sums", lines["sums"], model=True)
        self.assertFalse(line.passed)
        self.assertEqual((line.details["original"], line.details["lost"], line.details["won"]), (120, 31, 0))
        _, expr, answer = CASES[90]
        for word in ("products", expr + " = " + answer, "--text", "--scales 32"):
            self.assertIn(word, line.sentence)
        plain = sums.judge(CASES, [True] * 120, [False] * 120)
        self.assertIn("--rounding text", advised("sums", plain, model=True).sentence)
        json.dumps(line.details, allow_nan=False)

    def test_the_original_chooses_the_form(self):
        one, other = [([1, 2], 1, 2)] * 120, [([1, 1, 2], 2, 3)] * 120
        original = SimpleNamespace(config=SimpleNamespace(cache=80, hidden=4, vocab=9, learned_positions=0))
        file = SimpleNamespace(sections=[], only_on_a_gpu=False, rounding="plain", decoder=SimpleNamespace(slots=lambda: 80))
        for rows, alone, whole, passes, asked in ((one + other, 30, 120, 2, "the number alone"), (one + other, 29, 120, 3, "the whole line"),
                                                  (one + other, 0, 0, 3, "the whole line"), (one + one, 0, 120, 2, "the number alone")):
            count = []

            def picks(original, rows, look_up, texts, pool, tell, products=None, ranges=None, *, answers):
                count.append(len(texts))
                right = 120 if products else (alone, whole)[len(count) - 1]
                return [[2] if i < right else [3] for i in range(len(texts))]

            with (self.subTest(alone=alone, whole=whole), patch("fast.check_original.in_own_process", return_value=(rows, None)),
                  patch.object(check_texts, "tables", return_value=[None]), patch.object(check_texts, "chances", side_effect=picks)):
                line = dict(check_texts.readings("new", original, SimpleNamespace(file=file), 1, False, True))["sums"]
                self.assertEqual(count, [120] * passes)
                self.assertEqual((line.passed, line.details["asked"], line.details["original"]), (True, asked, whole if asked == "the whole line" else alone))

    def test_bad_predictions(self):
        cut = [([1, 2], 1, 2)] * len(CASES)
        for faulty in ([], [-1]):
            result = sums.result(CASES, cut, [[2] for _ in CASES], [faulty for _ in CASES])
            self.assertIs(result.passed, False)


class NotRun(unittest.TestCase):
    """A question that does not fit gives no evidence about arithmetic."""

    def read(self, cut, limit, **settings):
        original = SimpleNamespace(config=SimpleNamespace(cache=limit, hidden=4, vocab=2, learned_positions=0))
        file = SimpleNamespace(sections=[], only_on_a_gpu=False, rounding="plain", decoder=SimpleNamespace(slots=lambda: limit))
        with (patch("fast.check_original.in_own_process", return_value=(cut * len(sums.FORMS), None)), patch.object(check_texts, "tables", return_value=[None]),
              patch.object(check_texts, "chances", **settings) as read):
            return dict(check_texts.readings("new", original, SimpleNamespace(file=file), 1, False, True))["sums"], read

    def test_no_room(self):
        for limit in (32, check_texts.LONGEST):
            with self.subTest(limit=limit):
                line, read = self.read([([1] * (limit + 1), 1, 2)] * 120, limit)
                read.assert_not_called()
                self.assertIsNone(line.passed)
                self.assertEqual((line.details["questions"], line.details["status"]), (0, "not run"))
                self.assertIn(f"exceed {limit} tokens", line.sentence)
                self.assertEqual(advised("sums", line, model=True), line)

    def test_no_answer(self):
        line, _ = self.read([([1, 2], 2, 2)] * 120, 80)
        self.assertIsNone(line.passed)
        self.assertIn("no answer token", line.sentence)

    def test_reader_stops(self):
        for error, outcome in ((Refused, None), (ValueError, False)):
            with self.subTest(error=error):
                line, _ = self.read([([1, 1], 1, 2)] * 120, 80, side_effect=error("reader reason"))
                self.assertIs(line.passed, outcome)
                self.assertIn("reader reason", line.sentence)

    def test_summary(self):
        weak = sums.judge(CASES, [False] * 120, [False] * 120)
        for line, key, words in ((weak, "inconclusive", "were inconclusive"), (sums.not_run("Too short."), "not_run", "did not run")):
            report = {"checks": [{"name": "sums", "sentence": line.sentence} | line.details]}
            self.assertIn(words, sums.summary(report))
            self.assertEqual(report[key], ["sums"])
        report = {"checks": [{"name": "weights", "sentence": "every matrix"}]}
        self.assertEqual(sums.summary(report), "")


class Scores(unittest.TestCase):
    def test_first_digit_and_end_of_turn(self):
        # The maximum is below one half. Each row predicts the next digit, then the wrong stop token.
        def read(config, weight, h, *args, **kwargs):
            yield weight("head").times(h)

        original = SimpleNamespace(config=SimpleNamespace(kv_heads=1, head_dim=1, layers=0, linear_heads=0), vectors={})
        tokens = [0, 1, 2, 3, 4]
        rows = np.eye(5, dtype="f4")
        with ThreadPoolExecutor(1) as pool, patch.object(check_texts, "decoder", read), patch.object(check_texts, "before_a_text"):
            for stop in (2, 4):
                picks = check_texts.chances(original, lambda name: rows, lambda ids: rows[[1, 2, 3, 0, 1]], [tokens], pool, lambda _: None, answers=[(1, stop)])
                self.assertEqual(picks, [tokens[1:stop]])

    def test_eight_bits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eight.litertlm"
            tiny_file.write_tiny_file(path)
            self.assertFalse(sums.four_bits(File(path)))

    def test_identical_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            path, author = identical(Path(folder))
            products = Products(File(path), author)
            line = dict(check_texts.readings(path, author, products, 1, False, True))["sums"]
            self.assertTrue(line.passed, line)
            self.assertEqual((line.details["lost"], line.details["won"]), (0, 0))
            self.assertGreater(line.details["tokens"], 120)


class Commands(unittest.TestCase):
    """The two commands that have the line, from a checkpoint to their report."""

    def call(self, *words):
        done = subprocess.run([sys.executable, str(FAST), *map(str, words)], capture_output=True, text=True)
        self.assertNotIn("Traceback", done.stdout + done.stderr)
        return done

    def test_model_and_test(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            checkpoint(folder)
            new, report = folder / "new.litertlm", folder / "report.json"
            done = self.call("model", folder, new, "--bits", 4, "--context", 256, "--no-gpu", "--json", report)
            said = json.loads(report.read_text())["test"]
            lines = {line["name"]: line for line in said["checks"]}
            self.assertIn("sums", lines, done.stdout + done.stderr)
            self.assertEqual(lines["sums"]["questions"], 120)
            self.assertEqual(said["inconclusive"], ["sums"])  # random numbers get no sum right
            self.assertIn("sums      inconclusive", done.stdout)
            self.assertIn("sums were inconclusive", done.stdout)
            file = new if new.exists() else folder / "new.failed.litertlm"
            for skip in ((), ("--no-sums",)):
                with self.subTest(skip=skip):
                    done = self.call("test", folder, file, "--no-gpu", "--json", *skip)
                    names = [line["name"] for line in json.loads(done.stdout)["checks"]]
                    self.assertEqual("sums" in names, not skip, done.stdout + done.stderr)


def checkpoint(folder):
    weights = tensors("llama")
    rng = np.random.default_rng(10)
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        weights[key] = rng.normal(0, .1, (259, HIDDEN)).astype("f4")
    write_original(folder, "llama", weights, vocab_size=259)
    byte_tokenizer(folder / "tokenizer.json")


def identical(folder):
    checkpoint(folder)
    author = read_hf.read_model(folder, 256)
    path = folder / "same.litertlm"
    graph = decoder.write_graph(author.config, FORM, lengths=(16, 4, 1))
    matrices = {name: quantize.Kept(w) for name, w in author.weights.items()}
    pack.write_file(path, graph, matrices | author.vectors, metadata.describe(folder, author.config)[0])
    return path, author


if __name__ == "__main__":
    unittest.main()

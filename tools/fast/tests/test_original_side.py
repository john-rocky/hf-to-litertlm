"""The original answers once for all files of one `choose`, and a file that loses the short sums is not looked at any further."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import check_original, original_side
from fast.check_advice import retry_options
from fast.check_file import Line


class OriginalSide(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "original"
        self.addCleanup(original_side.folder.reset, original_side.folder.set(self.folder))
        self.read = []

    def answers(self, texts, spans):
        self.read.append((texts, spans))
        plain = len(texts) - len(spans)
        return [[-.1 / t for t in row[1:]] for row in texts[:plain]] + [row[a:b] for row, (a, b) in zip(texts[plain:], spans)]

    def ask(self, *given):
        found = original_side.answered(self.answers, *given)
        self.assertEqual(found, self.answers(*given))
        self.read.pop()
        return found

    def test_once(self):
        sums = [[1, 2, 3, 4], [1, 2, 5, 6]], [(2, 4), (3, 4)]
        self.ask(*sums)
        self.ask(*sums)
        self.assertEqual(self.read, [sums])
        text = [7, 8, 9]
        self.ask([text, *sums[0]], sums[1])  # a file rounded by text reads texts and sums
        self.assertEqual(self.read[1:], [([text], [])])
        self.ask([text, *sums[0]], sums[1])
        self.assertEqual(len(self.read), 2)

    def test_span_and_repetition(self):
        row = [1, 2, 3]
        self.ask([row, row, row, row], [(1, 2), (1, 2), (2, 3)])
        self.assertEqual(self.read, [([row, row, row], [(1, 2), (2, 3)])])  # the same question twice is read once
        self.ask([row], [(1, 3)])
        self.assertEqual(self.read[1:], [([row], [(1, 3)])])

    def test_without_a_folder(self):
        original_side.folder.set(None)
        for _ in range(2):
            self.ask([[1, 2]], [])
        self.assertEqual(len(self.read), 2)
        self.assertFalse(self.folder.exists())


class SumsFirst(unittest.TestCase):
    def names(self, passed, first=True, no_sums=False, **config):
        file = SimpleNamespace(half_products=False, kv_scales=(), only_on_a_gpu=False, decoder=SimpleNamespace(signatures=()))
        original = SimpleNamespace(config=SimpleNamespace(**config), folder=Path("."))
        given = {}

        def others(path, chat, original, threads, by_text, no_sums, *rest):
            given["no_sums"] = no_sums
            yield "weights", Line(True, "")
            if not no_sums:
                yield "sums", Line(passed, "")

        with (patch.object(check_original, "readings", return_value=[("sums", Line(passed, ""))]) as reader, patch.object(check_original, "_lines", others),
              patch.object(check_original, "Products"), patch.object(check_original, "four_bits", return_value=True),
              patch.object(check_original.check_memory, "shortage", return_value=None), patch.object(check_original.cpu_budget, "checking")):
            found = [name for name, _ in check_original.checks("x", object(), original, 1, file=file, no_sums=no_sums, sums_first=first)]
        return found, reader.call_count

    def test_order(self):
        self.assertEqual(self.names(False), (["sums"], 1))
        self.assertEqual(self.names(True), (["sums", "weights"], 1))
        self.assertEqual(self.names(None), (["sums", "weights"], 1))  # too few usable questions say nothing
        self.assertEqual(self.names(True, first=False), (["weights", "sums"], 0))
        self.assertEqual(self.names(True, no_sums=True), (["weights"], 0))

    def test_models_without_a_plain_reader(self):
        for kind in ("hybrid", "inkling"):
            self.assertEqual(self.names(True, **{kind: True}), (["weights", "sums"], 0))


class Advice(unittest.TestCase):
    def test_the_two_options_of_choose_stay_out_of_it(self):
        a = SimpleNamespace(command="model", model="x", new="y", bits=4, sums_first=True, original_side=Path("o"), rounding="text", json=None)
        self.assertEqual(retry_options(a), ["--bits", "4", "--rounding", "text"])


if __name__ == "__main__":
    unittest.main()

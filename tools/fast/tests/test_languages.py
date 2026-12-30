"""The languages of a model's card, and what the text behind the rounding lacks of them.

    python -m unittest tests.test_languages        or        python tests/test_languages.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import run_model, write_original  # noqa: E402

from fast import find_model, languages, next_steps, pieces, text_inputs  # noqa: E402


class Languages(unittest.TestCase):
    def test_what_a_card_can_say(self):
        for said, codes in (("en", ["en"]), (["en", "zh-CN", "pt_BR", "pt", "EN"], ["en", "zh", "pt"]), (None, []), ([], []), (["multilingual", "no", False, "code"], ["no"]), ({"en": 1}, [])):
            with self.subTest(said=said):
                self.assertEqual(languages.of_a_card(said), codes)

    def test_a_card_in_a_folder(self):
        named = lambda folder: languages.of_a_card(languages.card_of(folder).get("language"))
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(named(folder), [])
            for text, codes in (("---\nlicense: mit\nlanguage:\n- en\n- ko\n---\n# Model\n", ["en", "ko"]), ("---\nlanguage: ar\n---\n", ["ar"]), ("# no front\n", []), ("---\nlanguage: [en\n---\n", [])):
                with self.subTest(text=text):
                    (Path(folder) / "README.md").write_text(text)
                    self.assertEqual(named(folder), codes)

    def test_what_the_sample_text_lacks(self):
        talks = text_inputs.read_talks(None)
        every = ["en", "ar", "zh", "ja", "ko", "ru", "hi", "pl", "vi", "he"]
        self.assertEqual(languages.lacking(every, talks), ["ar", "ko", "hi", "he"])
        more = text_inputs.read_talks(HERE.parent / "fast" / "sample_text_ko_ar.json")
        self.assertEqual(languages.lacking(every, more), ["hi", "he"])
        self.assertEqual(languages.lacking(["ko"], [["a", "\uac00" * 499]]), ["ko"])
        self.assertEqual(languages.lacking(["ko"], [["a", "\uac00" * 500]]), [])
        self.assertIn("names ko, and the text that is read has fewer than 500 letters of its script.", languages.warning(["ko"]))
        self.assertIn("names hi, ar and ko, and the text that is read has fewer than 500 letters of each of their scripts.", languages.warning(["hi", "ar", "ko"]))

    def test_only_the_talks_that_are_read_count(self):
        """The Korean talk stands at the end. There is no room for it in the first case; in the second, talks are taken from everywhere."""
        words, talks = [["a", "b"]] * 5 + [["a", "\uac00" * 600]], [[1] * 40] * 6
        with mock.patch.multiple(text_inputs, LONG=32, PIECES=5):
            for most, numbers, missing in ((None, [0, 1, 2, 3], ["ko"]), (5, [0, 5, 2, 4], []), (30, [0, 1, 2, 3, 4, 5], [])):
                with self.subTest(most=most):
                    self.assertEqual(text_inputs.chosen(talks, most), numbers)
                    self.assertEqual(languages.lacking(["ko"], [words[n] for n in numbers]), missing)

    def test_kinds(self):
        self.assertEqual(languages.kinds(["de", "ko", "xx"]), (["de", "ko", "novel", "python", "c"], True))
        self.assertEqual(languages.kinds(["xx"]), (["en", "novel", "python", "c"], False))
        for codes, words, more in ((["de", "ko"], "--kinds de,ko,novel,python,c", False), ([], "--kinds en,novel,python,c", True)):
            said = "\n".join(next_steps.read_it("new.litertlm", *languages.kinds(codes)))
            self.assertEqual((words in said, "No language was found" in said), (True, more))
        for kind in languages.kinds(sorted(languages.LETTERS))[0]:
            pieces.sources()["files"].get(kind) or pieces.file_of(kind, pieces.sources())

    def test_a_name_on_the_hub(self):
        for card, codes in ((SimpleNamespace(to_dict=lambda: {"language": ["en", "ko"]}), ["en", "ko"]), (None, [])):
            with mock.patch("huggingface_hub.HfApi") as server, mock.patch.object(find_model, "download", return_value=Path(".")):
                server().model_info.return_value = SimpleNamespace(siblings=[], sha="0123abcd", last_modified=None, card_data=card)
                self.assertEqual(find_model.ask_server("owner/model").languages, codes)

    def test_the_command_says_it(self):
        with tempfile.TemporaryDirectory() as folder:
            original = Path(folder) / "original"
            original.mkdir()
            write_original(original, "llama")
            (original / "README.md").write_text("---\nlanguage: [en, ko, ar]\n---\n")
            for more, said in (((), True), (("--rounding", "text"), True)):
                with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
                    code, told = run_model(original, Path(folder) / f"new{len(more)}.litertlm", "--bits", "4", *more, "--context", "256", "--no-test")
                self.assertEqual(code, 0, told)
                self.assertEqual(("The model's card names ko and ar, and the text that is read has fewer than 500 letters of each of their scripts." in told, "--kinds en,ko,ar,novel,python,c" in told), (bool(more),) * 2)


if __name__ == "__main__":
    unittest.main()

"""Commands on a decoder whose physical layers and visits differ."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from draft_fixture import command
from test_original import run_model, write_original

from fast import plain_replies
from fast.errors import Refused
from fast.read_hf import read_model
from fast.record import Config


class Commands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.source = cls.folder / "source"
        cls.source.mkdir()
        write_original(cls.source, "dory2")
        cls.old = cls.folder / "three.litertlm"
        code, text = run_model(cls.source, cls.old, "--bits", 4, "--context", 64, "--passes", 3, "--threads", 1)
        if code:
            raise AssertionError(text)
        cls.told = text
        cls.pieces = cls.folder / "pieces.json"
        cls.pieces.write_text(json.dumps([dict(id="1", kind="word", given="word1", rest="word2")]))

    def refused(self, *words):
        out = self.folder / "new.litertlm"
        done = command(self.folder, *(out if word is None else word for word in words))
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertRegex(done.stderr, r"^[^.\n]*dory2(?:[^.\n]|\.\d)*\.$")
        self.assertNotRegex(done.stdout, "what      |template  |working   |reading   |proof     |drafter   ")
        self.assertFalse(out.exists())

    def test_draft_before_finding_the_drafter(self):
        self.refused("draft", self.old, self.folder / "missing", None)

    def test_layers_before_finding_the_model(self):
        self.refused("model", self.folder / "missing", None, "--bits", 4, "--layers-from", self.old)

    def test_layers_for_a_looped_model(self):
        from tiny_file import write_tiny_file

        other = self.folder / "other.litertlm"
        write_tiny_file(other)
        self.refused("model", self.source, None, "--bits", 4, "--layers-from", other)

    def test_file(self):
        self.refused("file", self.old, None)
        for form in ("attention.rows", "experts.with_dense", "steps.short", "products.fp16"):
            with self.subTest(form=form):
                self.refused("file", self.old, None, "--form", form)

    def test_old_runtime(self):
        self.refused("model", self.source, None, "--bits", 8, "--runtime", "0.20.0")

    def test_graph_forms(self):
        for form in ("experts.with_dense", "products.fp16", "steps.short", "decode:steps.short"):
            with self.subTest(form=form):
                self.refused("model", self.source, None, "--bits", 4, "--form", form)

    def test_text_sections(self):
        for form, args in (("text.original", ("--original", self.source)), ("tokenizer.line_ends", ())):
            with self.subTest(form=form):
                out = self.folder / (form + ".litertlm")
                done = command(self.folder, "file", self.old, out, "--form", form, *args, "--no-test")
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn("Nothing was written", done.stdout)

    def test_look(self):
        self.refused("look", self.old)

    def test_what_the_writer_tells(self):
        self.assertIn("Using 3 passes through the middle layers", self.told)
        self.assertIn("The prompt mask counts live tokens. Token 0 is a word like any other.", self.told)

    def test_plain(self):
        self.refused("read", self.old, self.pieces, None, "--plain")

    def test_ask_before_loading_the_checkpoint(self):
        self.refused("ask", self.source, self.folder / "new.jsonl", "--sets", "sums", "--first", 1)
        self.assertFalse((self.folder / "new.jsonl").exists())
        with patch.object(plain_replies.read_hf, "read_model") as load:
            with self.assertRaisesRegex(Refused, "dory2"):
                plain_replies.Plain(str(self.source))
            load.assert_not_called()

    def test_file_pair_needs_the_checkpoint(self):
        done = command(self.folder, "test", self.old, self.old, "--no-gpu")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertIn("test CHECKPOINT FILE", done.stdout + done.stderr)

    def test_fixed_graph(self):
        for option in (("--form", "attention.rows"), ("--runtime", "0.20.0")):
            with self.subTest(option=option), self.assertRaises(Refused):
                run_model(self.source, self.folder / "other-form.litertlm", "--bits", 8, *option)

    def test_config(self):
        config = read_model(self.source, 64, 3).config
        self.assertEqual(Config.from_dict(config.as_dict()), config)

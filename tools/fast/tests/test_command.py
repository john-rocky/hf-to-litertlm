"""The commands as somebody types them, on a small random model: what they print, what they write and how they end. No download.

    python -m unittest tests.test_command"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tiny_file import write_tiny_file  # noqa: E402

NOT_FOR_LOOK = "ai_edge_litert", "litert_lm", "jinja2", "huggingface_hub"


class Command(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.old, cls.new, cls.report = cls.folder / "old.litertlm", cls.folder / "new.litertlm", cls.folder / "report.json"
        write_tiny_file(cls.old)
        cls.written = cls.call("file", cls.old, cls.new, "--no-test", "--json", cls.report)

    @staticmethod
    def call(*words, **settings):
        command = [sys.executable, str(HERE.parent / "fast.py"), *map(str, words)]
        return subprocess.run(command, capture_output=True, text=True, env=os.environ | settings)

    def ends(self, code, words, *command):
        """The command ends with this exit code and says this, and nobody has to read a Python error."""
        done = self.call(*command)
        text = done.stdout + done.stderr
        self.assertEqual(done.returncode, code, text)
        self.assertIn(words, text)
        self.assertNotIn("Traceback", text)

    def test_help(self):
        self.ends(0, "look", "--help")
        self.ends(0, "REPLIES.part, including after an input or runtime error", "--help")
        for command in ("look", "file", "model", "test", "ask"):
            self.ends(0, f"{command} [-h]", command, "--help")

    def test_the_new_file(self):
        self.assertEqual(self.written.returncode, 0, self.written.stdout + self.written.stderr)
        report = json.loads(self.report.read_text())
        self.assertEqual((report["changed"], report["exit"]), (True, 0))
        self.assertEqual(report["same_weights"]["before"], report["same_weights"]["after"])
        self.assertLess(report["operators"]["after"], report["operators"]["before"])
        self.assertEqual(sorted(p.name for p in self.folder.glob("new*")), ["new.litertlm"])

    def test_the_same_input_gives_the_same_bytes(self):
        again = self.folder / "again.litertlm"
        self.assertEqual(self.call("file", self.old, again, "--no-test").returncode, 0)
        self.assertEqual(again.read_bytes(), self.new.read_bytes())

    def test_nothing_to_do(self):
        self.assertFalse(json.loads(self.call("look", self.new, "--json").stdout)["changed"])
        self.ends(0, "", "file", self.new, self.folder / "third.litertlm", "--no-test")
        self.assertFalse((self.folder / "third.litertlm").exists())

    def test_look_needs_few_packages(self):
        """The runtime and the packages of the command `model` are not touched, so `look` works where there is no package of them."""
        with tempfile.TemporaryDirectory() as folder:
            for name in NOT_FOR_LOOK:
                (Path(folder) / f"{name}.py").write_text("raise ImportError('look does not need this')\n")
            done = self.call("look", self.old, PYTHONPATH=folder)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_what_can_not_be_used(self):
        text = self.folder / "text.litertlm"
        text.write_text("no model")
        self.ends(2, "missing.litertlm", "look", self.folder / "missing.litertlm")
        self.ends(2, "text.litertlm", "look", text)
        self.ends(2, "new.litertlm", "file", self.old, self.new, "--no-test")
        self.ends(2, "attention.none", "look", self.old, "--form", "attention.none")
        self.ends(2, "no such model", "model", "no such model", self.folder / "x.litertlm", "--bits", "8", "--no-test")


if __name__ == "__main__":
    unittest.main()

"""Models that run their layers twice have the last norm between the two runs as well (Nanbeige 4.2). A small random file of that kind is
read, written anew in every form and tested; any other norm in that place is refused. No download; about half a minute.

    python -m unittest tests.test_norm_between        or        python tests/test_norm_between.py"""
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import write_tiny_file  # noqa: E402

from fast.decoder import write_graph  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.parts import FORMS  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.rewrite import prove_graph  # noqa: E402


class NormBetween(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)

    def file(self, between):
        path = Path(self.folder.name) / f"between_{between}.litertlm"
        if not path.exists():
            write_tiny_file(path, between=between)
        return path

    def test_read(self):
        old = read(self.file("norm"))
        self.assertEqual(old.config.norms_between, (0,))
        self.assertLess(old.prove(), 1e-10)
        self.assertEqual(read(self.file("")).config.norms_between, ())

    def test_every_form(self):
        old = read(self.file("norm"))
        weights, _ = old.stand_ins()
        for form in FORMS:
            with self.subTest(form=form):
                self.assertLess(prove_graph(write_graph(old.config, form, old.lengths), old.config, weights), 1e-10)
                with self.assertRaises(Refused):  # a graph without that norm is another model
                    prove_graph(write_graph(replace(old.config, norms_between=()), form, old.lengths), old.config, weights)

    def test_other_norm(self):
        with self.assertRaisesRegex(Refused, "a norm of its own between layer 0 and layer 1"):
            read(self.file("middle"))

    def test_command(self):
        old, new = self.file("norm"), Path(self.folder.name) / "new.litertlm"
        done = subprocess.run([sys.executable, str(HERE.parent / "fast.py"), "file", str(old), str(new), "--threads", "2", "--no-gpu"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(read(new).config.norms_between, (0,))


if __name__ == "__main__":
    unittest.main()

"""A model that was never trained, or whose norms were frozen, has norms whose gain is the same number everywhere. Such a gain is a
weight like any other: the file is read, written anew and tested, and a wrong one is found. No download; about a minute.

    python -m unittest tests.test_equal_gain        or        python tests/test_equal_gain.py"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_original import tensors, write_original  # noqa: E402

from fast.check_file import File  # noqa: E402
from fast.check_rounding import compare_with_original  # noqa: E402
from fast.read_lm import read  # noqa: E402

NORMS = [f"{layer}.{name}" for layer in range(2) for name in ("in_norm", "post_norm")] + ["norm"]


def write_file(path, names, number):
    """The small random file, with `number` in every place of these norms."""
    real = tiny_file._random_weights

    def weights(*arguments):
        found = real(*arguments)
        return found | {name: np.full_like(found[name], number) for name in names}

    with mock.patch.object(tiny_file, "_random_weights", weights):
        tiny_file.write_tiny_file(path)
    return path


def run(*arguments):
    done = subprocess.run([sys.executable, str(HERE.parent / "fast.py"), *map(str, arguments)], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


class EqualGain(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_is_read(self):
        usual = read(write_file(self.folder / "usual.litertlm", [], 0)).config
        for names, number in ((NORMS, 1.0), (NORMS, 0.5), (["1.in_norm"], 1.0), (["0.post_norm"], 1.0), (["norm"], 1.0)):
            with self.subTest(names=names, number=number):
                old = read(write_file(self.folder / "equal.litertlm", names, number))
                self.assertEqual(old.config, usual)
                self.assertLess(old.prove(), 1e-10)

    def test_file(self):
        old, new = write_file(self.folder / "old.litertlm", NORMS, 1.0), self.folder / "new.litertlm"
        code, text = run("file", old, new, "--threads", "2", "--no-gpu")
        self.assertEqual(code, 0, text)

    def test_model(self):
        for number in (1.0, 0.5):
            with self.subTest(number=number):
                weights = {name: np.full_like(x, number) if "norm" in name else x for name, x in tensors("llama").items()}
                folder, new = self.folder / f"original_{number}", self.folder / f"new_{number}.litertlm"
                folder.mkdir()
                write_original(folder, "llama", weights)
                code, text = run("model", folder, new, "--bits", "8", "--no-test")
                self.assertEqual(code, 0, text)
                self.assertTrue(new.exists())
                self.assertEqual(self.weights_line(new, folder)[0], True, self.weights_line(new, folder)[1])
                other = {name: np.full_like(x, 0.75) if name == "model.layers.1.input_layernorm.weight" else x for name, x in weights.items()}
                write_original(folder, "llama", other)
                passed, text = self.weights_line(new, folder)
                self.assertFalse(passed)
                self.assertIn("is not the original's", text)

    def weights_line(self, file, folder):
        line = compare_with_original(File(file), folder, 2)
        return line.passed, line.sentence


if __name__ == "__main__":
    unittest.main()

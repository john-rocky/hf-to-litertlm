"""A right file passes on another processor too. What is computed in 32 bits, an exponential or a sum, ends differently there."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_nemotron import checkpoint
from test_original import Folder, run_model, write_original

from fast import check_spread, text_inputs
from fast.check_file import File
from fast.check_rounding import compare_with_original

EXP = np.exp


def other_exp(x, *more, **named):
    """The next number for each result in 32 bits."""
    y = EXP(x, *more, **named)
    return np.nextafter(y, np.float32(np.inf)) if y.dtype == np.float32 else y


class Processors(Folder):
    def passed(self):
        return compare_with_original(File(self.path), self.folder, 1).passed

    def setUp(self):
        super().setUp()
        self.path = self.folder / "small.litertlm"

    def test_rates(self):
        checkpoint(self.folder, "MM*-")
        with mock.patch.object(np, "exp", other_exp):  # a writer can take the 32-bit exponential of its processor
            run_model(self.folder, self.path, "--bits", "8", "--context", "64", "--threads", "1")
        self.assertTrue(self.passed())
        with mock.patch.object(np, "exp", other_exp):
            self.assertTrue(self.passed())
        with mock.patch.object(np, "exp", lambda *a, **k: EXP(*a, **k) * 1.001):
            self.assertFalse(self.passed())

    def test_turned_rows(self):
        write_original(self.folder, "qwen3_5_text")  # the small matrix b stays in 32-bit floats
        with mock.patch.multiple(text_inputs, LONG=32, FEWEST=4, PIECES=8):
            run_model(self.folder, self.path, "--bits", "4", "--rounding", "text", "--spread", "--context", "64", "--threads", "1")
        floats = check_spread.Turned.floats
        for change, right in (0, True), (3e-6, True), (1e-3, False):
            def other(self, *rows):  # the matrices. The mean of a gain ends the same everywhere
                return floats(self, *rows) * np.float32(1 + change * (self.data.shape[1] > 1))

            with self.subTest(change=change), mock.patch.object(check_spread.Turned, "floats", other):
                self.assertEqual(self.passed(), right)


if __name__ == "__main__":
    unittest.main()

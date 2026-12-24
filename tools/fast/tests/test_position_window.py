"""Short convolutions and an attention layer whose window follows the position, independently of the input mask."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_convolutions import Mixed, N  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast.errors import Refused  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.rewrite import Rewrite  # noqa: E402


class Window(Mixed):
    def near(self, count):
        g, slots = self.g, self.s["cache"]
        at = g.reshape(self.positions, 1, self.t, 1)
        shape = [1, self.t, slots]

        def compare(kind, offset):
            row = g.tensor([1, 1, slots], TYPE.INT32, data=(np.arange(slots, dtype="<i4") + offset).tobytes())
            return g.add(kind, [at, row], shape, TYPE.BOOL)

        end = compare(OP.GREATER_EQUAL, -1 if self.wrong == "future" else 0)
        first = compare(OP.LESS, count + int(self.wrong == "older"))
        sees = g.add(OP.LOGICAL_AND, [end, first], shape, TYPE.BOOL)
        mask = g.add(OP.SELECT_V2, [sees, g.floats(0, []), g.floats(-1e30, [])], shape)
        mask = g.reshape(mask, 1, 1, self.t, slots)
        return g.plus(mask, self.mask) if self.wrong == "input" else mask


class PositionWindow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / (name + ".litertlm") for name in ("old", "new"))

    def write(self, wrong=""):
        with mock.patch.object(tiny_file, "_Decoder", Window):
            tiny_file.write_tiny_file(self.old, layers=3, hidden=N, prompts=(8,), cache=128, windows={1: 12},
                                      form="mask", wrong=wrong, damage="prefill_8")

    def test_keeps_both_ends(self):
        self.write()
        for form in ("attention.one_operator", "attention.two_products"):
            with self.subTest(form):
                plan = Rewrite(self.old, [form])
                c = plan.old.config
                self.assertEqual((c.window_layers, c.window, c.position_window), ((1,), 12, True))
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                self.assertTrue(read(self.new).config.position_window)
                self.new.unlink()

    def test_prompt_differs_from_decode(self):
        for wrong in ("future", "older", "input"):
            with self.subTest(wrong):
                self.write(wrong)
                with self.assertRaisesRegex(Refused, "prefill_8"):
                    Rewrite(self.old)


if __name__ == "__main__":
    unittest.main()

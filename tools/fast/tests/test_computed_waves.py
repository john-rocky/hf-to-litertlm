"""Heads that turn by frequencies of their own, in a file whose graph computes cosine and sine itself. By default the new graph reads them from a table, which is
the more exact way in 16 bits. With `--form rotation.computed` it computes them as the old one does, so that a CPU makes the same last digits. No model, no download.

    python -m unittest tests.test_computed_waves        or        python tests/test_computed_waves.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import run_model, write_original  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import check  # noqa: E402
from fast.check_advice import KEEP, OLD_ANGLES  # noqa: E402
from fast.check_file import Line  # noqa: E402
from fast.errors import Unusable  # noqa: E402
from fast.plans import plan_for  # noqa: E402
from fast.rewrite import Rewrite, kinds  # noqa: E402

COMPUTED = "rotation.computed"
PAIRS = np.arange(8)  # of the 16 numbers of a head
ROW = 10000.0 ** (-PAIRS / 8) / np.where(PAIRS < 4, 1, 4)  # stretched from the middle on, as YaRN does it
THETA = np.r_[1.0, ROW[1:] ** (-8 / PAIRS[1:])]  # the small file takes a base for each pair: base ** (-pair / 8)


class ComputedWaves(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / f"{name}.litertlm" for name in ("old", "new"))

    def plan(self, *switches, theta=THETA, **sizes):
        write_tiny_file(self.old, theta=theta, **sizes)
        return Rewrite(self.old, switches)

    def rotations(self, plan):
        return [plan.form[place]["rotation"] for place in ("prompt", "decode")]

    def test_by_name(self):
        plan = self.plan(COMPUTED)
        self.assertEqual(self.rotations(plan), ["computed"] * 2)
        self.assertEqual([plan.after[kind] for kind in ("COS", "SIN", "EMBEDDING_LOOKUP")], [1, 1, plan.before["EMBEDDING_LOOKUP"]])
        self.assertTrue(any("as coarsely as with the old file" in line for line in plan.reasons), plan.reasons)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        again = Rewrite(self.new, [COMPUTED])  # the tool reads such a file, and finds nothing to do
        self.assertTrue(again.is_fast)
        np.testing.assert_allclose(again.old.config.frequencies, ROW, rtol=1e-6)

    def test_known_again(self):
        """Without a word `file` leaves a file alone that it wrote in this form, also one with two products in the prompt."""
        for more in ((), ("prompt:attention.two_products",)):
            with self.subTest(more=more):
                self.plan(COMPUTED, *more).write(self.new)
                self.assertTrue(plan_for(self.new).is_fast)
                self.new.unlink()
        self.assertFalse(plan_for(self.old).is_fast)

    def test_a_table_is_the_default(self):
        table, computed = self.plan(), self.plan(COMPUTED)
        self.assertEqual((self.rotations(table), table.after["COS"]), (["fused"] * 2, 0))
        for name in computed.new.signature_names:
            more = sum(kinds(computed.new, name).values()) - sum(kinds(table.new, name).values())
            self.assertEqual(more, 5 if name == "decode" else 8, name)  # once for all layers

    def test_a_long_cache(self):
        self.assertEqual(self.rotations(self.plan(COMPUTED, cache=4096)), ["computed"] * 2)

    def test_nothing_to_compute(self):
        """The operator computes a plain rotation itself, and a file with a table has nothing that could be kept."""
        with self.assertRaisesRegex(Unusable, "this one does not"):
            self.plan(COMPUTED, theta=10000.0)
        self.plan().write(self.new)
        with self.assertRaisesRegex(Unusable, "this one does not"):
            Rewrite(self.new, [COMPUTED])

        with self.assertRaisesRegex(Unusable, "there is no old file"):
            run_model(write_original(self.old.parent, "ministral3"), self.old.parent / "model.litertlm", "--bits", "8", "--context", "256", "--form", COMPUTED)

    def refusal(self, *switches, **sizes):
        """What `test` says of a new file that gets a task wrong. The runtime is not started: its line is made up."""
        self.plan(*switches, **sizes).write(self.new)
        line = Line(False, "on a CPU the new file gets 6 of 7 small tasks right", {})
        with mock.patch("fast.check_answers.compare_answers", return_value=line), mock.patch.object(check, "run_lines", return_value=[]):
            return check.test_report(self.old, self.new, tell=lambda line: None, no_gpu=True)["checks"][-1]["sentence"]

    def test_the_way_out(self):
        self.assertTrue(self.refusal().endswith(f"Now: {KEEP}. {OLD_ANGLES}"))
        for switches, theta in (((COMPUTED,), THETA), ((), 10000.0)):
            self.new.unlink()
            self.assertTrue(self.refusal(*switches, theta=theta).endswith(f"Now: {KEEP}"))


if __name__ == "__main__":
    unittest.main()

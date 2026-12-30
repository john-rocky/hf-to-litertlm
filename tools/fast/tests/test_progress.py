"""Does a long step say where it stands, and a short one nothing?"""
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import write_original  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import progress  # noqa: E402


class Marks(unittest.TestCase):
    def said(self, work, first=0.2):
        with mock.patch.multiple(progress, FIRST=first, EVERY=0.3), redirect_stderr(io.StringIO()) as out, progress.told(look_every=0.01):
            work()
        return out.getvalue().splitlines()

    def test_a_long_step(self):
        def work():
            progress.step("comparing the graph")
            progress.part("prefill_128")
            progress.place(7, 90)
            time.sleep(1.1)  # lines after 0.2, 0.5 and 0.8 seconds, or a little later

        lines = self.said(work)
        self.assertGreaterEqual(len(lines), 2, lines)  # more when the machine is full and the sleep runs long
        for line in lines:
            self.assertRegex(line, r"^working   comparing the graph: prefill_128, operator 7 of 90 \(\d seconds so far\)$")

    def test_short_steps_say_nothing(self):
        def work():
            for name in "abcdef":
                progress.step(name)
                time.sleep(0.1)

        self.assertEqual(self.said(work, first=0.5), [])

    def test_nested_step(self):
        progress.step("checking the chat template")
        self.addCleanup(progress.step, "")
        outer = progress._step
        with progress.during("hashing the new file"):
            self.assertEqual(progress._step.name, "hashing the new file")
        self.assertIs(progress._step, outer)

    def test_a_step_that_is_announced(self):
        self.assertEqual(self.said(lambda: progress.step("the check answers", "minutes")), ["working   the check answers; this takes minutes"])
        with redirect_stderr(io.StringIO()) as out:
            progress.step("the check answers", "minutes")  # nobody sits in front of a library
        self.assertEqual(out.getvalue(), "")

    def test_nothing_behind_the_end(self):
        def work():
            progress.step("a step")
            progress.step("")
            time.sleep(0.5)

        self.assertEqual(self.said(work), [])

    def test_a_fault_comes_through(self):
        with self.assertRaisesRegex(ValueError, "of the step"), progress.told(look_every=0.01):
            progress.step("a step")
            raise ValueError("of the step")

    def test_the_report_stays_clean(self):
        """The lines go to the second output, so a program can read what `look --json` prints."""
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "old.litertlm"
            write_tiny_file(old)
            quick = "import functools, runpy, sys; from fast import progress; progress.FIRST = 0.001; progress.told = functools.partial(progress.told, look_every=0.001); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
            command = [sys.executable, "-B", "-c", quick, "fast.py", "look", str(old), "--json"]
            done = subprocess.run(command, capture_output=True, text=True, cwd=HERE.parent)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(json.loads(done.stdout)["taken"])
        self.assertRegex(done.stderr, r"working   comparing the (old|new) graph with a plain decoder")

    def test_a_long_rounding_has_its_own_name(self):
        """The plain rounding of a large model takes hours, and the step before it must not seem to go on."""
        with tempfile.TemporaryDirectory() as folder:
            original = write_original(Path(folder), "qwen3")
            slow = ("import functools, runpy, sys, time; from fast import progress, quantize; progress.FIRST = 0.05; find = quantize.Rounded.find_scales; "
                    "quantize.Rounded.find_scales = lambda self, run: (time.sleep(0.05), find(self, run))[1]; "
                    "progress.told = functools.partial(progress.told, look_every=0.001); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
            command = [sys.executable, "-B", "-c", slow, "fast.py", "model", str(original), str(Path(folder) / "new.litertlm"), "--bits", "4", "--no-test"]
            done = subprocess.run(command, capture_output=True, text=True, cwd=HERE.parent)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stderr, r"working   finding the scales of the weights: matrix \d+ of \d+ ")

    def test_words(self):
        self.assertEqual([progress.in_words(s) for s in (30, 60.2, 120.4, 960)], ["30 seconds", "60 seconds", "2 minutes", "16 minutes"])


class Counted(unittest.TestCase):
    def test_the_place_goes_with_the_results(self):
        """The plain decoder gives one result a layer and then the scores."""
        progress.step("a step")
        seen = [(result, progress._step.place) for result in progress.counted(iter("abc"), 2, "layer")]
        self.assertEqual(seen, [("a", "layer 2 of 2"), ("b", "layer 2 of 2"), ("c", "layer 2 of 2")])
        progress.step("")


if __name__ == "__main__":
    unittest.main()

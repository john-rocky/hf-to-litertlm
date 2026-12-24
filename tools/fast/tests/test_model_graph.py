"""The lines kernels, logits, control and limits of a file that was made from an original model, on small random originals: the plain
decoder of reference.py agrees with the graph of every type, and a wrong graph is refused though its weights are right. No download;
ai-edge-litert runs the graphs.

    python -m unittest tests.test_model_graph        or        python tests/test_model_graph.py"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import wrong_files  # noqa: E402
from test_original import write_original  # noqa: E402

from fast.check import run_lines  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_rounding import compare_with_original  # noqa: E402
from fast.hf_config import TYPES  # noqa: E402

CONTEXT = 512


class ModelGraph(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def made(self, kind, bits):
        """(the folder of an original, the file that the command `model` makes of it)"""
        original, new = self.folder / f"{kind}_{bits}", self.folder / f"{kind}_{bits}.litertlm"
        original.mkdir()
        write_original(original, kind)
        command = [sys.executable, str(HERE.parent / "fast.py"), "model", str(original), str(new), "--bits", str(bits), "--context", str(CONTEXT), "--no-test"]
        done = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return original, new

    def lines(self, original, new):
        return dict(run_lines("fast.check_model", new, original, CONTEXT, 2))

    def test_right_files(self):
        for n, kind in enumerate(TYPES):
            with self.subTest(kind=kind):
                lines = self.lines(*self.made(kind, (4, 8)[n % 2]))
                self.assertEqual([(name, line.passed) for name, line in lines.items()], [(name, True) for name in ("kernels", "logits", "control", "limits")], lines)
                self.assertLess(lines["logits"].details["largest_difference"], 2e-5)

    def test_a_wrong_graph_with_the_right_weights(self):
        """What the line weights can not see, and the words of a file hardly show."""
        original, new = self.made("llama", 8)
        wrong_graphs = {"one_prompt_graph": "logits", "q_scale": "kernels", "kernel_attributes": "kernels", "slots_in_use": "kernels", "hidden_slot": "kernels", "no_head_size": "kernels"}
        for name, line in wrong_graphs.items():
            with self.subTest(wrong=name):
                wrong = self.folder / f"{name}.litertlm"
                wrong_files.make(new, name, wrong)
                self.assertTrue(compare_with_original(File(wrong), original, 2).passed)
                last, found = list(self.lines(original, wrong).items())[-1]
                self.assertEqual((last, found.passed), (line, False), found.sentence)


if __name__ == "__main__":
    unittest.main()

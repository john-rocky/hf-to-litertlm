"""The line "weights" of a file that was made from an original model, on small random originals: the right file passes for every type,
and every kind of wrong file is refused. No download and no runtime.

    python -m unittest tests.test_rounding        or        python tests/test_rounding.py"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import wrong_files  # noqa: E402
from test_original import run_model, tensors, write_original  # noqa: E402

from fast.check_file import File, matrices  # noqa: E402
from fast.check_rounding import compare_with_original  # noqa: E402
from fast.hf_config import TYPES  # noqa: E402
from fast.quantize import LEAST_BLOCK_SCALE  # noqa: E402


class Rounding(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def made(self, kind, bits):
        """(the folder of an original, the file that the command `model` makes of it)"""
        original, new = self.folder / f"{kind}_{bits}", self.folder / f"{kind}_{bits}.litertlm"
        original.mkdir()
        write_original(original, kind)
        done = subprocess.run([sys.executable, str(HERE.parent / "fast.py"), "model", str(original), str(new), "--bits", str(bits), "--no-test"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return original, new

    def test_right_files(self):
        for n, kind in enumerate(TYPES):
            with self.subTest(kind=kind):
                original, new = self.made(kind, (8, 4)[n % 2])
                line = compare_with_original(File(new), original, 2)
                self.assertTrue(line.passed, line.sentence)

    def test_wrong_files(self):
        for kind, bits in (("qwen2", 8), ("llama", 4)):
            original, new = self.made(kind, bits)
            for name in ("swapped_layers", "shifted_scales", "larger_scales", "q_and_k_exchanged", "swapped_heads"):
                with self.subTest(kind=kind, wrong=name):
                    wrong = self.folder / f"{kind}_{name}.litertlm"
                    wrong_files.make(new, name, wrong)
                    line = compare_with_original(File(wrong), original, 2)
                    self.assertFalse(line.passed, line.sentence)
                    self.assertIn("is not the original's", line.sentence)

    def test_gain_of_zeros_and_ones(self):
        """In one prompt graph a gain holds zeros and ones. That is no mask."""
        original, new = self.made("llama", 8)
        file = wrong_files.File(new)
        name, graph = next((k, g) for k, g in file.graphs.items() if k.startswith("prefill"))
        op = file.operators(graph, "odml.rms_norm")[0]
        old = graph.tensors[op.inputs[1]]
        op.inputs = op.inputs.copy()
        op.inputs[1] = file.constant(graph, (np.arange(np.prod(old.shape)) % 2).astype("f4"), old.shape, old.type)
        graph.tensors[op.inputs[1]].name = old.name
        wrong = self.folder / "gain.litertlm"
        file.write(wrong)
        self.assertTrue(compare_with_original(File(new), original, 2).passed)
        self.assertFalse(compare_with_original(File(wrong), original, 2).passed, name)

    def test_coarse_scales(self):
        """A scale that is far too coarse makes every number a zero, and zeros are less than half such a step away."""
        words = "import runpy, sys; sys.path.insert(0, {0!r}); from fast.quantize import Rounded; find = Rounded.find_scales; " \
            "Rounded.find_scales = lambda self, run: (s := find(self, run)) * s.dtype.type({1} if 'layers.1.mlp.down' in self.weights.name else 1); " \
            "sys.argv = ['fast.py', *sys.argv[1:]]; runpy.run_path({0!r} + '/fast.py', run_name='__main__')"
        for bits, factor in ((8, 300), (8, 2), (4, 20), (4, 2)):
            with self.subTest(bits=bits, factor=factor):
                original, _ = self.made("llama", bits) if factor > 2 else (original, None)
                wrong = self.folder / f"coarse_{bits}_{factor}.litertlm"
                done = subprocess.run([sys.executable, "-c", words.format(str(HERE.parent), factor), "model", str(original), str(wrong), "--bits", str(bits), "--no-test"], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                line = compare_with_original(File(wrong), original, 2)
                self.assertFalse(line.passed, line.sentence)
                self.assertIn("down of layer 1 is not the original's", line.sentence)

    def test_rows_of_small_numbers(self):
        """A GPU that computes in 16 bits raises a scale below 2^-14, and then the whole row is too long. So no row of a new file has one, and its codes fit the scale that it has."""
        names = {"up": "model.layers.1.mlp.up_proj.weight", "embed": "model.embed_tokens.weight"}
        weights = tensors("qwen2")
        for name in names.values():
            weights[name] = weights[name] / np.abs(weights[name]).max()
            weights[name][3] *= 1e-7
            weights[name][5] *= 2e-3
        original = self.folder / "small_rows"
        original.mkdir()
        write_original(original, "qwen2", weights)
        for words in (("--bits", "8"), ("--bits", "4")):
            with self.subTest(words=words):
                new = self.folder / f"small_rows_{words[1]}.litertlm"
                code, said = run_model(original, new, *words)
                self.assertEqual(code, 0, said)
                file = File(new)
                line = compare_with_original(file, original, 2)
                self.assertTrue(line.passed, line.sentence)
                scales = np.concatenate([m.scales.ravel() for _, m in matrices(file.decoder, "decode") if m.bits <= 8])
                self.assertEqual(scales.min(), LEAST_BLOCK_SCALE)

    def test_another_original(self):
        """One tensor of the original is another one than when the file was made: each kind of tensor shows."""
        original, new = self.made("qwen2", 8)
        for name in tensors("qwen2"):
            if ".layers." in name and ".layers.2." not in name:
                continue
            weights = tensors("qwen2")
            weights[name] = weights[name][::-1].copy() if weights[name].ndim == 1 else np.roll(weights[name], 1, 0)
            other = self.folder / name
            other.mkdir()
            write_original(other, "qwen2", weights)
            with self.subTest(tensor=name):
                line = compare_with_original(File(new), other, 2)
                self.assertFalse(line.passed, line.sentence)


if __name__ == "__main__":
    unittest.main()

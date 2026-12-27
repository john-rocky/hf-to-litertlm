"""The loops behind the rounding by a text: the sums seen on processors with and without AVX2, to the last bit.

    python -m unittest tests.test_loops        or        python tests/test_loops.py"""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import loops  # noqa: E402

# Products, a square, the exponential function and a triangle, as the rounding needs them. The numbers in front of them are whole, so that no loop decides them.
SUMS = """
import hashlib, sys
sys.path.insert(0, sys.argv[1])
from fast import loops
loops.choose(sys.argv[2:])
import numpy as np
from ctypes import CDLL, c_char_p
from pathlib import Path
x, w = (np.random.default_rng(n).integers(-999, 1000, size) .astype("f4") / 999 for n, size in ((1, (700, 1100)), (2, (600, 1100))))
h, name = hashlib.sha256(), None
for result in (x @ w.T, x.T @ x, np.exp(x), np.linalg.cholesky((x.T @ x).astype("f8") + 700 * np.eye(1100)), x[0] @ w.T):
    h.update(np.ascontiguousarray(result).tobytes())
for path in (Path(np.__file__).parents[1] / "numpy.libs").glob("libscipy_openblas*"):
    core = getattr(CDLL(str(path)), "scipy_openblas_get_corename64_", None)
    if core is not None:
        core.restype = c_char_p
        name = core().decode()
print(loops.running(), name, h.hexdigest()[:16])
"""
SEEN = {"avx2": "avx2 Haswell 41c28a507f76f36d", "avx": "avx Sandybridge d0cbf98aa53bdc14"}


def sums(*words, **more):
    env = {k: v for k, v in os.environ.items() if k not in loops.LOOPS["avx"]} | {"OPENBLAS_NUM_THREADS": "1"} | more
    run = subprocess.run([sys.executable, "-B", "-c", SUMS, str(HERE.parent), *words], capture_output=True, text=True, env=env, timeout=120)
    return run.stdout.strip() or run.stderr


@unittest.skipUnless("avx" in loops.processor(), "not an x86 processor with AVX under Linux")
class Loops(unittest.TestCase):
    def test_the_sums_seen_with_these_loops(self):
        has_avx2 = loops.NEEDED <= loops.processor()
        self.assertEqual(sums("--rounding", "text"), SEEN["avx2" if has_avx2 else "avx"])
        self.assertEqual(sums("--loops", "avx"), SEEN["avx"])
        self.assertRegex(sums("--rounding", "text", OPENBLAS_CORETYPE="Sandybridge"), "^None Sandybridge ")  # the shell decides, and no word stands for that
        if has_avx2:
            self.assertEqual(sums("--loops=avx2", OPENBLAS_CORETYPE="Sandybridge"), SEEN["avx2"])  # what stood in the shell before does not decide


class Choice(unittest.TestCase):
    def test_choice(self):
        old, new, text = {"avx"}, {"avx", *loops.NEEDED}, ["--rounding", "text"]
        for has, words, name in ((old, text, "avx"), (new, text, "avx2"), (new | {"avx512f"}, ["--rounding=text"], "avx2"), (new, ["--loops", "avx"], "avx"),
                                 (new, ["model", "--loops=avx", "x"], "avx"), (old, ["--loops", "avx2"], "avx"), (new - {"movbe"}, text, "avx")):
            with self.subTest(has=has, words=words), mock.patch.object(loops, "processor", return_value=has), mock.patch.dict(os.environ, clear=True):
                loops.choose(words)
                self.assertEqual(dict(os.environ), loops.LOOPS[name])
        for has, words in ((set(), text), ({"neon"}, ["--loops", "avx"]), (new, ["--loops"]), (new, []), (new, ["--rounding", "plain"])):
            with self.subTest(has=has, words=words), mock.patch.object(loops, "processor", return_value=has), mock.patch.dict(os.environ, clear=True):
                loops.choose(words)
                self.assertEqual(dict(os.environ), {})
        shell = {"OPENBLAS_CORETYPE": "Zen"}
        for words, left in ((text, shell), ([*text, "--loops", "avx2"], loops.LOOPS["avx2"])):
            with self.subTest(words=words), mock.patch.object(loops, "processor", return_value=new), mock.patch.dict(os.environ, shell, clear=True):
                loops.choose(words)
                self.assertEqual(dict(os.environ), left)


if __name__ == "__main__":
    unittest.main()

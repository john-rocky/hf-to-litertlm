"""How each type of model is read: the plain decoder of reference.py, which every check of a new file relies on, beside the transformers library.

library.json holds what the library computes (5.27.1 with torch 2.16.0, 32 bits, on a CPU) for the small models that this module makes: each type's
class was loaded from the folder of write_original with the weights of weights(), and read the tokens of TOKENS. The scores of the first tokens of
the vocabulary behind the last one are enough: a gate, a norm, a turned head or a window that is read in another way changes them all.

    python -m unittest tests.test_library        or        python tests/test_library.py"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from fast.check_agreement import next_scores  # noqa: E402
from fast.hf_config import TYPES  # noqa: E402
from fast.read_hf import read_model  # noqa: E402
from test_original import VOCAB, WIDTH, Folder, shapes, write_original  # noqa: E402

TOKENS = [(7 * i * i + 3 * i + 5) % VOCAB for i in range(24)]  # more than the window of LFM 3 here, and than any convolution
KNOWN = json.loads((Path(__file__).resolve().parent / "library.json").read_text())
# The first three have their own code. MiniCPM5 has an independent NumPy comparison in test_minicpm5_moe.
ELSEWHERE = {"dory2", "k2_horizon", "nanbeige", "relic", "minicpm5_moe"}


def weights(kind):
    """Numbers that every machine makes in the same way."""
    found = {}
    for i, (name, shape) in enumerate(shapes(kind).items()):
        x = np.sin(12.9898 * np.arange(np.prod(shape)) + 78.233 * i) * 43758.5453
        x = (2 * (x - np.floor(x)) - 1).reshape(shape)
        found[name] = np.asarray(x / 4 - 3 if name.endswith("dt_bias") else 1 + x / 4 if len(shape) == 1 else x / 3, "<f4")
    return found


class Library(Folder):
    def test_every_type_gives_the_scores_of_the_library(self):
        self.assertEqual(set(KNOWN) | ELSEWHERE, set(TYPES))
        for kind, scores in KNOWN.items():
            with self.subTest(kind=kind):
                original = read_model(write_original(self.folder, kind, weights(kind), head_dim=WIDTH), 64)
                np.testing.assert_allclose(next_scores(original, TOKENS, 1)[-1][: len(scores)], scores, rtol=0, atol=2e-5 * np.abs(scores).max())


if __name__ == "__main__":
    unittest.main()

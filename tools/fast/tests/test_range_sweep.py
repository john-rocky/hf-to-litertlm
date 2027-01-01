"""Small random Markov heads. Count the cascades from rounding, independently of the packed model fixtures."""
import unittest

import numpy as np

from fast import draft_scores, simulate


def sample(random, batch):
    # Three passes with independent states and anchors. Take prefixes of the
    # same six predictions so only the number of guesses changes.
    rows = np.arange(batch)[:, None]
    anchor = random.integers(128, size=(batch, 3))
    x = random.standard_normal((batch, 18, 32), dtype="f4")
    head = random.standard_normal((batch, 32, 128), dtype="f4") / np.sqrt(np.float32(32))
    left = random.standard_normal((batch, 128, 16), dtype="f4")
    right = random.standard_normal((batch, 16, 128), dtype="f4") / 4
    plain = (x @ head).reshape(batch, 3, 6, 128)
    half = simulate.half
    rounded = half(half(x) @ head).reshape(plain.shape)

    def shift(word):
        return half(half(left[rows, word]) @ right)

    word = free = anchor
    for i in range(6):
        a = plain[:, :, i] + left[rows, word] @ right
        b = half(rounded[:, :, i] + shift(word))
        free = half(rounded[:, :, i] + shift(free)).argmax(-1)
        word = a.argmax(-1)
        p, q = map(draft_scores.probabilities, (a, b))
        tv = np.abs(p - q).sum(-1) / 2
        kl = (p * (np.log(p) - np.log(q))).sum(-1)
        loss = a.max(-1) - np.take_along_axis(a, b.argmax(-1, keepdims=True), axis=-1)[..., 0]
        yield np.stack([word != free, tv, kl, loss]).sum(-1)


def sweep():
    random = np.random.default_rng(42)
    runs = [np.stack(list(sample(random, 50))) for _ in range(20)]
    wrong, tv, kl, loss = np.concatenate(runs, axis=-1).cumsum(axis=0).transpose(1, 0, 2)
    total = np.arange(3, 19, 3)[:, None]
    return (10 * wrong > total).sum(1), tv / total, kl / total, loss / total


class Rounding(unittest.TestCase):
    def test_rounding_alone(self):
        old, tv, kl, loss = sweep()
        self.assertTrue(old.any())
        self.assertLess(tv.max(), .001)
        self.assertLess(kl.max(), .001)
        self.assertLess(loss.max(), .01)

    def test_selectors(self):
        # The same two groups contain different tokens in the second slot.
        a = np.array([4., 4.])
        ids = np.array([1, 2]), np.array([1, 258])
        self.assertEqual(draft_scores.distance(a, a, ids), .5)
        self.assertEqual(draft_scores.distance(a, a + 30000), 0)
        self.assertEqual(draft_scores.distance(a, np.array([4., -np.inf])), .5)

    def test_stable_winner(self):
        # A sharper distribution can erase almost all other possibilities.
        a = np.array([1.] + 127 * [0.])
        b = a * 1000
        self.assertEqual(a.argmax(), b.argmax())
        self.assertGreater(draft_scores.distance(a, b), .95)

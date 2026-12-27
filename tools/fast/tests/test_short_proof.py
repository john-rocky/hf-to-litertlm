"""The proof of a graph with a long context runs on a short one, also where the length of the cache is another size of the model as well: then what a
number in a shape means is settled by the numbers that come to it. What is refused at full length has to be refused so too. No model, no download.

    python -m unittest tests.test_short_proof        or        python tests/test_short_proof.py"""
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_window import with_window  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import read_lm, rewrite  # noqa: E402
from fast.decoder import Call, write_graph  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import BOOL, OP, frequencies  # noqa: E402
from fast.lengths import settled  # noqa: E402
from fast.prove import Weights  # noqa: E402
from fast.read_hf import shapes  # noqa: E402
from fast.record import Config  # noqa: E402

SLOTS = 512
OWN = Config(layers=2, hidden=96, heads=8, kv_heads=2, head_dim=16, ffn=80, vocab=50, cache=SLOTS, theta=1e4, norm_eps=1e-6)
SLOW = tuple(float(x) for x in np.float32(frequencies(1e4, 16)) / np.float32([1, 1, 1, 1, 2, 4, 8, 8]))
MODELS = {  # what else the length of the cache is
    "nothing": OWN,
    "a row of all heads": replace(OWN, head_dim=64),  # Phi-4-mini, Ministral 3
    "a row of all heads and the width of the model": replace(OWN, head_dim=64, hidden=SLOTS),  # Olmo 3
    "the row of the feed-forward part": replace(OWN, ffn=SLOTS),
    "the rows of a table": replace(OWN, frequencies=SLOW),
    "all of these": replace(OWN, head_dim=64, hidden=SLOTS, ffn=SLOTS, frequencies=SLOW + SLOW[-1:] * 24),
}
LENGTHS = (128, 16, 4, 1)  # 128 tokens for each of the four query heads of a key head are as many again


def proof(graph, config, full=False):
    """The caches that were run. `full`: nothing is made short."""
    slots, right = [], read_lm.prove

    def watched(signature, few, *more, **named):
        slots.append(few.cache)
        return right(signature, few, *more, **named)

    weights = Weights({name: size if len(size) == 2 else (1, *size) for name, size in shapes(config).items()})
    as_it_is = mock.patch.multiple(read_lm, short_cache=lambda *a: {}, short_sizes=lambda *a: {}, rename=mock.Mock(side_effect=read_lm.NotAlike))
    with mock.patch.object(read_lm, "prove", watched), as_it_is if full else nullcontext():
        rewrite.prove_graph(graph, config, weights)
    return slots


def hides_a_slot(right):
    """Slot 5 is never read, whatever the mask says."""

    def slots(call, *more):
        g, mask = call.g, right(call, *more)
        return g.op(OP.LOGICAL_AND, [mask, g.constant(np.arange(call.c.cache) != 5, [1, 1, 1, call.c.cache], BOOL)], g.shapes[mask], BOOL)

    return slots


class ShortProof(unittest.TestCase):
    def test_right_graphs(self):
        for name, config in MODELS.items():
            for form in ("products", "max", "plain"):
                with self.subTest(name, form=form):
                    self.assertLess(max(proof(write_graph(config, form, LENGTHS), config)), 100)
        self.assertEqual(set(proof(write_graph(OWN, "max", LENGTHS), OWN, full=True)), {SLOTS})

    def test_wrong_graphs(self):
        for name, config in MODELS.items():
            wrong = {
                "another scale": write_graph(replace(config, q_scale=config.q_scale * 1.001), "products", LENGTHS),
                "another epsilon": write_graph(replace(config, norm_eps=1.1e-6), "products", LENGTHS),
                "another base": write_graph(replace(config, theta=1.001e4, frequencies=tuple(x * 1.001 for x in config.frequencies)), "products", LENGTHS),
            }
            with with_window(SLOTS - 1):  # only the last token of a full context misses anything, the very first slot
                wrong["a window"] = write_graph(config, "products", LENGTHS)
            with mock.patch.object(Call, "allowed_slots", hides_a_slot(Call.allowed_slots)):
                wrong["a slot that is never read"] = write_graph(config, "products", LENGTHS)
            for fault, graph in wrong.items():
                for full in (False, True):
                    with self.subTest(name, fault=fault, full=full), self.assertRaises(Refused):
                        proof(graph, config, full)

    def test_the_factor_of_the_scores_in_the_weights(self):
        """A right graph of many layers must not be refused for its rounding. Where a file has the factor of the scores in the gain of the norm on q, the
        stand-in for that gain has to hold it too, or the scores are ten times as large as in the model, and the rounding adds up over the layers."""
        deep = replace(OWN, layers=24, heads=4, head_dim=128, cache=64, q_scale=1.0)
        for norm in ("none", "before"):
            with self.subTest(norm):
                config = replace(deep, qk_norm=norm)
                sizes = {name: size if len(size) == 2 else (1, *size) for name, size in shapes(config).items()}
                right = rewrite.prove_graph(write_graph(config, "products", (8, 1)), config, Weights(sizes, on_q=config.head_dim**-0.5))
                self.assertLess(right, 1e-13)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.litertlm"
            write_tiny_file(path)
            old = read_lm.read(path)
            apart, together = old.stand_ins()[0]("0.q").rows, replace(old.config, q_scale=1.0)
            old.config = together
            np.testing.assert_allclose(old.stand_ins()[0]("0.q").rows, apart * old.config.head_dim**-0.5, rtol=1e-12)

    def test_what_a_number_means(self):
        self.assertEqual(settled((1, 7, 512), 7 * 67, {512: 67}), (1, 7, 67))
        self.assertEqual(settled((1, 7, 512), 7 * 512, {512: 67}), (1, 7, 512))
        for shape, count in (((512, 512), 67 * 512), ((7, 512), 100)):  # it could be either of the two, or neither
            with self.subTest(shape=shape), self.assertRaises(Refused):
                settled(shape, count, {512: 67})


if __name__ == "__main__":
    unittest.main()

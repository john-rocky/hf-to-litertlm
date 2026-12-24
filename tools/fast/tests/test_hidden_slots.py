"""The proof sees how a graph hides the slots that a token may not read. No model, no download.

A slot is hidden by a score so low that a softmax gives it nothing. With -10,000 a head reads hidden slots as soon as its real scores lie
below that, which happens in Qwen2.5-1.5B in every chat. With -1e30, minus infinity in 16 bits, the empty rows of a prompt that is shorter
than its graph give no number on a GPU, and spoil the cache."""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import decoder, operators, padded, rewrite  # noqa: E402
from fast import prove as proving  # noqa: E402
from fast.container import Source  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.prove import PASSING, Weights, prove  # noqa: E402
from fast.read_lm import expected, prove_model, read  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.rewrite import prove_graph, stand_in_by_name  # noqa: E402

SMALL = dict(layers=3, hidden=64, kv_heads=2, head_dim=16, ffn=96, vocab=50, cache=40, theta=1e4, norm_eps=1e-5)
SHARED, SINGLE = dict(heads=8), dict(heads=2)  # four query heads on a key head, and one
LAYER = ("in_norm", "post_norm", "q", "k", "v", "o", "gate", "up", "down")


def form(attention):
    return {"form": "max", "prompt": {"attention": attention}, "decode": {"attention": attention}}


def parts(attention, **config):
    c = Config(**SMALL | config)
    names = ["embed", "norm", "head"] + [f"{i}.{n}" for i in range(c.layers) for n in LAYER]
    shape = lambda n: expected(n.split(".")[-1], c.hidden, SimpleNamespace(kv_heads=c.kv_heads, head_dim=c.head_dim), c.heads * c.head_dim, c.ffn, c.vocab, c.qk_norm)
    return decoder.write_graph(c, form(attention), (8, 16)), c, Weights({n: shape(n) for n in names})


class HiddenSlots(unittest.TestCase):
    def right(self, attention, **config):
        self.assertLess(prove_graph(*parts(attention, **config)), 1e-11)

    def refused(self, text, attention, **config):
        with self.assertRaisesRegex(Refused, text):
            prove_graph(*parts(attention, **config))

    def test_right_graphs(self):
        for config in (SHARED, SINGLE):
            for attention in ("one_operator", "two_products"):
                with self.subTest(attention=attention, **config):
                    self.right(attention, **config)

    def test_a_real_score_below_the_number(self):
        """-10,000 in the operator's body and in the graph; -45,000 would do for any model that is known, and is refused as well."""
        for number in (-1e4, -45000.0):
            with self.subTest(number=number):
                with mock.patch.object(operators, "HIDDEN", number):
                    self.refused("not computed in the way", "one_operator", **SHARED)
                with mock.patch.object(decoder, "HIDDEN_16", number):
                    self.refused("not computed in the way", "two_products", **SHARED)

    def test_minus_infinity_in_16_bits(self):
        with mock.patch.object(decoder, "HIDDEN_16", -1e30):
            self.refused("no number .*16 bits", "two_products", **SHARED)

    def test_only_the_run_in_16_bits_shows_it(self):
        with mock.patch.object(decoder, "HIDDEN_16", -1e30):
            data, c, weights = parts("two_products", **SHARED)
        model, stand_in = Model(Source(data)), stand_in_by_name(weights)
        for name, start in (("decode", 1), ("decode", c.cache - 1), ("prefill_8", 3), ("prefill_16", 3)):
            self.assertLess(prove(model.signature(name), c, weights, stand_in, start), 1e-11)
        both = [padded._follow(model.signature("prefill_8"), model.signature("decode"), c, weights, stand_in, None, float("-inf"), 1e-11, False)]
        self.assertLess(both[0], 1e-11)

    def test_an_old_graph_is_proved_with_its_own_number(self):
        with mock.patch.object(operators, "HIDDEN", -1e4):
            data, c, weights = parts("one_operator", **SHARED)
        signature, stand_in = Model(Source(data)).signature("prefill_8"), stand_in_by_name(weights)
        self.assertLess(prove(signature, c, weights, stand_in, 3, hidden=-1e4), 1e-11)
        with self.assertRaises(Refused):
            prove(signature, c, weights, stand_in, 3)


class OldFiles(unittest.TestCase):
    """The graphs of one file may hide in different ways, such as -10,000 in the body of the operator for a prompt, and -1e30 between the two
    products of decode."""

    def written(self, body, graph, forms=("prompt:attention.one_operator", "decode:attention.two_products")):
        """A small file from a writer with these numbers; the proof of its own graph would stop it."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        old, new = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))
        write_tiny_file(old)
        numbers = mock.patch.object(operators, "HIDDEN", body), mock.patch.object(decoder, "HIDDEN_16", graph)
        with numbers[0], numbers[1], mock.patch.object(rewrite, "prove_graph", return_value=0.0):
            rewrite.Rewrite(old, forms).write(new)
        return read(new)

    def test_every_graph_has_its_own_number(self):
        for body, graph, hides in ((-1e4, -1e30, -1e4), (-1e30, -1e4, -1e4), (-1e4, -5e3, -5e3), (-1e4, -1e4, -1e4), (-1e30, -65504.0, None)):
            with self.subTest(prompt=body, decode=graph):
                old = self.written(body, graph)
                self.assertLess(old.prove(), PASSING)
                self.assertEqual(old.hides, hides)

    def test_one_operator_everywhere(self):
        for body, hides in ((-1e4, -1e4), (-1e30, None)):
            with self.subTest(body=body):
                old = self.written(body, -65504.0, ("attention.one_operator",))
                self.assertLess(old.prove(), PASSING)
                self.assertEqual(old.hides, hides)

    def test_no_single_number_is_right_for_both(self):
        old = self.written(-1e4, -1e30)
        for number in (-np.inf, -1e4):
            with self.subTest(number=number), self.assertRaisesRegex(Refused, "not computed in the way"):
                prove_model(old._short_model, old.config, *old.stand_ins(), limit=PASSING, hidden=number, old=True)

    def test_a_wrong_scale_is_still_seen(self):
        """With the right number for every graph the proof finds what it found before."""
        old = self.written(-1e4, -1e30)
        own = {"decode": -np.inf} | {f"prefill_{n}": -1e4 for n in old.lengths}
        self.assertIn(own, old._ways_to_hide(PASSING))
        for factor, right in ((1.0, True), (1.0001, False)):
            config = replace(old.config, q_scale=old.config.q_scale * factor)
            with self.subTest(factor=factor):
                prove_it = lambda: prove_model(old._short_model, config, *old.stand_ins(), limit=PASSING, hidden=own, old=True)
                if right:
                    self.assertLess(prove_it(), PASSING)
                else:
                    self.assertRaisesRegex(Refused, "not computed in the way", prove_it)


class NextToTheNumber(unittest.TestCase):
    """The public K2 Horizon 7B hides with -10,000. In two of its layers the large score of slot 0 fell 5 and 8 away from
    that. The softmax of the two magnified the rounding of 64 bits to 1.1e-11, and a right file was refused. The limit is the same as before; the
    scores stay apart."""

    def scores(self, config, layer, apart):
        q = np.random.default_rng(layer).standard_normal((config.heads, 1, config.head_dim))
        with mock.patch.object(proving, "APART", apart):
            k = proving.Slots(config, np.array([True]), -1e4).keys(layer, q)[:, 0]
        return np.einsum("htd,hd->ht", q, np.repeat(k, config.heads // config.kv_heads, axis=0))

    def test_no_score_falls_next_to_it(self):
        sizes = Config(**SMALL | dict(layers=36, heads=32, kv_heads=8, head_dim=128, hidden=4096))
        nearest = lambda apart: [np.abs(self.scores(sizes, layer, apart) + 1e4).min() for layer in range(200)]
        self.assertLess(min(nearest(0)), 10)
        self.assertGreaterEqual(min(nearest(60)), 60)
        self.assertLess(max(self.scores(sizes, layer, 60).min() for layer in range(200)), -44000)

    def test_a_right_graph_is_not_refused_for_it(self):
        """Three layers with a score 2 above the number. Whether the two sides round in another way there depends on the machine, so the difference is made
        here: the plain decoder hides with a number 1e-6 away from that of the graph, far more than any rounding. Next to the number the softmax shows
        it; from a score that is kept apart it takes nothing."""
        with mock.patch.object(operators, "HIDDEN", -1e4):
            data, c, weights = parts("one_operator", **SHARED)
        signature, stand_in = Model(Source(data)).signature("decode"), stand_in_by_name(weights)
        with mock.patch.object(proving, "LOWEST", -9998.0):
            for hidden in (-1e4, -1e4 - 1e-6, -1e4 + 1e-6):
                with self.subTest(hidden=hidden):
                    self.assertLess(prove(signature, c, weights, stand_in, 1, hidden=hidden), 1e-13)
            for hidden in (-1e4 - 1e-6, -1e4 + 1e-6):
                with self.subTest(hidden=hidden, apart=0), mock.patch.object(proving, "APART", 0), self.assertRaisesRegex(Refused, "not computed in the way"):
                    prove(signature, c, weights, stand_in, 1, hidden=hidden)

    def test_the_refusal_names_the_way_that_came_nearest(self):
        old = OldFiles.written(self, -1e4, -1e4)
        old.config = replace(old.config, q_scale=old.config.q_scale * (1 + 1e-6))
        with self.assertRaises(Refused) as seen:
            old.prove()
        self.assertLess(seen.exception.difference, 0.05)


if __name__ == "__main__":
    unittest.main()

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
import tiny_file  # noqa: E402
from test_accounted import decoder_with, hidden_by_a_choice  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import check_logits, decoder, operators, padded, rewrite  # noqa: E402
from fast import prove as proving  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_logits import Comparison  # noqa: E402
from fast.container import Source  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import INT32, OP, Graph  # noqa: E402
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
            with self.assertRaisesRegex(Refused, "no number .*16 bits"):  # also where the file asks for 32 bits
                prove_graph(*parts("two_products", **SHARED), rounded=False)

    def test_norm_must_tell_the_kernel_its_epsilon(self):
        composite = Graph.composite

        def changed(g, name, ins, outs, attributes, body):
            if name == "odml.rms_norm" and g.sub.name == "decode":
                attributes = wrong
            return composite(g, name, ins, outs, attributes, body)

        for wrong in ({}, {"epsilon": 0.01000005}):
            with mock.patch.object(Graph, "composite", changed), self.assertRaisesRegex(Refused, "epsilon"):
                prove_graph(*parts("one_operator", norm_eps=0.01, **SHARED))

    def test_padding_in_a_short_cache(self):
        _, c, weights = parts("two_products", **SHARED)
        for slots in (8, 10, 11):
            small = replace(c, cache=slots)
            with mock.patch.object(decoder, "HIDDEN_16", -1e30):
                graph = decoder.write_graph(small, form("two_products"), (8,))
            with self.assertRaisesRegex(Refused, "no number .*16 bits"):
                prove_graph(graph, small, weights)

    def test_one_token_prompt_in_half(self):
        _, c, weights = parts("one_operator", **SHARED)
        remember = decoder.Call.remember

        def overflow(call, layer, k, v):
            if not call.decode:
                g = call.g
                scale = g.number(2.**24)
                k = g.op(OP.DIV, [g.multiply(k, scale), scale], g.shapes[k])
            return remember(call, layer, k, v)

        with mock.patch.object(decoder.Call, "remember", overflow):
            graph = decoder.write_graph(c, form("one_operator"), (1,))
        with self.assertRaisesRegex(Refused, "no number .*16 bits"):
            prove_graph(graph, c, weights)

    def test_only_the_run_in_16_bits_shows_it(self):
        with mock.patch.object(decoder, "HIDDEN_16", -1e30):
            data, c, weights = parts("two_products", **SHARED)
        model, stand_in = Model(Source(data)), stand_in_by_name(weights)
        for name, start in (("decode", 1), ("decode", c.cache - 1), ("prefill_8", 3), ("prefill_16", 3)):
            self.assertLess(prove(model.signature(name), c, weights, stand_in, start), 1e-11)
        both = [padded._follow(model.signature("prefill_8"), model.signature("decode"), c, weights, stand_in, None, float("-inf"), 1e-11, False)]
        self.assertLess(both[0], 1e-11)

    def test_one_token_far_off_in_16_bits(self):
        """Rounding may leave a single token a fifth off, as right graphs with many layers do. Another token in its slot, or a tenth lost everywhere, is a fault."""
        want = np.random.default_rng(0).normal(size=(2, 129, 256)).astype("f4")
        rounded, exchanged = want.copy(), want.copy()
        rounded[:, 108] *= 1.2
        exchanged[:, 108] = want[:, 107]
        self.assertGreater(padded.difference(rounded, want), padded.HALF)
        self.assertLess(padded._apart(rounded, want), padded.HALF)
        for wrong in (exchanged, want * 1.11, want[:, 1:]):
            self.assertGreater(padded._apart(wrong, want), padded.HALF)

    def test_a_nearly_silent_row_of_a_state(self):
        """The matrix of a head in linear attention is made of a few tokens. Where the key of the last one is near zero, a row holds little more than rounding."""
        numbers = np.random.default_rng(0)
        k, v = numbers.normal(size=(2, 4, 16, 128))
        k[:, 5, 79] *= 0.05
        want = np.einsum("t,thi,thj->hij", [1, 0.4, 0.2, 0.1], k / np.sqrt(np.square(k).sum(-1, keepdims=True)), v)
        size = np.sqrt(np.square(want).mean())
        rounded = want + numbers.normal(size=want.shape) * 0.013 * size
        rounded[5, 79] = want[5, 79] + numbers.normal(size=128) * 0.06 * size
        self.assertLess(padded._apart(rounded, want), padded.HALF)
        for row in ((5, 78), (0, 0), (15, 127)):
            missing = rounded.copy()
            missing[row] = 0
            self.assertGreater(padded._apart(missing, want), padded.HALF)

    def test_single_rows_behind_many_layers(self):
        """Behind fifty layers such a row can be off by more than it holds. It is named, and so is a lost one. Many of them, or anything else, are a fault at once."""
        numbers = np.random.default_rng(0)
        want = numbers.normal(size=(8, 32, 32))
        want[3, 7] *= 0.05
        rounded = want + numbers.normal(size=want.shape) * 0.02
        rounded[3, 7] = want[3, 7] + numbers.normal(size=32) * 0.15
        self.assertGreater(padded._apart(rounded, want), padded.HALF)
        self.assertEqual(padded._few_rows(rounded, want, padded.HALF), [(3, 7)])

        def rows(change):
            other = rounded.copy()
            change(other)
            self.assertGreater(padded._apart(other, want), padded.HALF)
            return padded._few_rows(other, want, padded.HALF)

        def lose(*where):
            return lambda x: x.__setitem__(where, 0)

        self.assertEqual(rows(lose(0, 4)), [(0, 4), (3, 7)])
        self.assertEqual(rows(lose(*np.unravel_index(np.abs(want).argmax(), want.shape))), sorted([(3, 7), tuple(map(int, np.unravel_index(np.abs(want).argmax(), want.shape)[:2]))]))
        for where in ((5,), (slice(None), slice(None), 9), (slice(0, 3), 1)):  # a head, a channel, a row in three heads beside the silent one
            self.assertIsNone(rows(lose(*where)), where)
        for wrong in (want * 1.11, want[:, ::-1], want.swapaxes(1, 2), want[1:], np.where(want == want.max(), np.nan, want)):
            self.assertIsNone(padded._few_rows(wrong, want, padded.HALF))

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

    def written(self, body, graph, forms=("prompt:attention.one_operator", "decode:attention.two_products"), **sizes):
        """A small file from a writer with these numbers; the proof of its own graph would stop it."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        old, self.path = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))
        write_tiny_file(old, **sizes)
        numbers = mock.patch.object(operators, "HIDDEN", body), mock.patch.object(decoder, "HIDDEN_16", graph)
        with numbers[0], numbers[1], mock.patch.object(rewrite, "prove_graph", return_value=0.0):
            rewrite.Rewrite(old, forms).write(self.path)
        return read(self.path)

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

    def test_tokens_that_the_old_file_reads_wrong(self):
        """All true scores of eight entries of the vocabulary are lower than the number with which the old file hides a slot, so it reads hidden ones for
        them. The new file is right, and the line logits has to leave those tokens out."""
        self.written(-1e4, -1e4, ("attention.one_operator",), far=-12000, far_tokens=[*range(1, 9)], far_for_all=True)
        for forms in (), ("prompt:attention.two_products",):
            new = self.path.with_name(f"right{len(forms)}.litertlm")
            rewrite.Rewrite(self.path, forms).write(new)
            compare = lambda: Comparison(File(self.path), File(new), 1).run()[0]
            with self.subTest(forms=forms):
                line = compare()
                self.assertTrue(line.passed, line)
                self.assertRegex(line.sentence, r"without [1-9]\d* of the \d+ tokens, whose own scores are lower than the -10,000 with")
                with mock.patch.object(check_logits, "_hides_with", return_value=None):
                    self.assertFalse(compare().passed)

    def test_the_same_with_ordinary_operators(self):
        """Only the operator for the attention tells the scores. In the second round of the command `file` just decode has it, where the old graphs are
        written in small steps."""
        weak = decoder_with(lambda d, x: hidden_by_a_choice(d, x, -1e4), operator=tiny_file.OP.SOFTMAX)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tiny_file, "_Decoder", weak):
            old, new = (Path(folder) / name for name in ("old.litertlm", "new.litertlm"))
            write_tiny_file(old, far=-12000, far_tokens=[*range(1, 9)], far_for_all=True)
            for forms in (), ("prompt:attention.two_products",):
                new.unlink(missing_ok=True)
                rewrite.Rewrite(old, forms).write(new)
                comparison = Comparison(File(old), File(new), 1)
                with self.subTest(forms=forms):
                    self.assertGreater(comparison.exchanged, 0)
                    line = comparison.run()[0]
                    self.assertTrue(line.passed, line)

    def test_one_token_again_and_again(self):
        """Every entry but the letter e has such scores. A text of that letter alone would pass a prompt graph that reads its tokens in the reversed order."""
        self.written(-1e4, -1e4, ("attention.one_operator",), far=-12000, far_tokens=[n for n in range(258) if n != ord("e")], far_for_all=True)
        new, op = self.path.with_name("wrong.litertlm"), Graph.op

        def reverse(g, kind, inputs, *rest, **more):
            if kind == OP.EMBEDDING_LOOKUP and (n := g.shapes[inputs[0]][0]) > 1:
                inputs = [op(g, OP.GATHER, [inputs[0], g.integers(range(n - 1, -1, -1))], [n], INT32), *inputs[1:]]
            return op(g, kind, inputs, *rest, **more)

        with mock.patch.object(Graph, "op", reverse), mock.patch.object(rewrite, "prove_graph", return_value=0.0):
            rewrite.Rewrite(self.path, ("prompt:attention.two_products",)).write(new)
        comparison = Comparison(File(self.path), File(new), 1)
        self.assertEqual(comparison.exchanged, 0)
        self.assertFalse(comparison.run()[0].passed)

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

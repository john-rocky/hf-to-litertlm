"""Layers that treat large numbers, one token or a full cache in a way of their own. The comparison of a new graph with an old one does not notice them, because
its hidden state is small and it reads a few tokens only; so every operator has to belong to a part of the decoder. Small random files are written and read.
No download; about ten seconds.

    python -m unittest tests.test_accounted        or        python tests/test_accounted.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import graph, rewrite  # noqa: E402
from fast.errors import Refused  # noqa: E402

LARGE = 1000.0  # no number of the comparison comes near


def limit(kind, number):
    return lambda decoder, x: decoder.g.add(kind, [x, decoder.g.floats([number], [])], decoder.g.shapes[x])


def chosen(decoder, x):
    """x where it is less than LARGE, else LARGE."""
    g = decoder.g
    small = g.add(OP.LESS, [x, g.floats([LARGE], [])], g.shapes[x], TYPE.BOOL)
    return g.add(OP.SELECT_V2, [small, x, g.floats([LARGE], [])], g.shapes[x])


def one_token_is_nothing(decoder, x):
    g, tokens = decoder.g, decoder.inputs["tokens"]
    other = g.add(OP.NOT_EQUAL, [tokens, g.tensor([], TYPE.INT32, data=(200).to_bytes(4, "little"))], g.shapes[tokens], TYPE.BOOL)
    return g.mul(x, g.reshape(g.add(OP.CAST, [other], g.shapes[tokens]), *g.shapes[tokens], 1))


def early_positions(decoder, x):
    """Half of x at the positions 100 to 199, which no comparison looks at."""
    g, t = decoder.g, decoder.t
    number = lambda n: g.tensor([], TYPE.INT32, data=n.to_bytes(4, "little"))
    compare = lambda kind, n: g.add(kind, [decoder.positions, number(n)], [t], TYPE.BOOL)
    inside = g.add(OP.LOGICAL_AND, [compare(OP.GREATER_EQUAL, 100), compare(OP.LESS, 200)], [t], TYPE.BOOL)
    return g.add(OP.SELECT_V2, [g.reshape(inside, 1, t, 1), g.mul(x, g.floats([0.5], [])), x], g.shapes[x])


def decoder_with(how, norm=None, operator=None, graphs=("prefill_32", "prefill_8", "decode")):
    """The tiny decoder with how(decoder, x) in front of the norm of this name, or in front of the first input of every such operator."""

    class Decoder(tiny_file._Decoder):
        def build(self, signature):
            self.is_changed = signature in graphs
            super().build(signature)

        def angles(self):
            super().angles()
            g, add, make = self.g, self.g.add, self.g.norm
            if self.is_changed and norm:
                g.norm = lambda x, name, eps: make(how(self, x) if name == norm else x, name, eps)
            elif self.is_changed:
                g.add = lambda kind, inputs, *rest, **more: add(kind, [how(self, inputs[0]), *inputs[1:]] if kind == operator else inputs, *rest, **more)

    return Decoder


def hidden_by_a_choice(decoder, x, number=-1e9):
    """The scores once more, with a number of its own in the place of each hidden one, behind a CAST that changes nothing."""
    g, group = decoder.g, decoder.s["heads"] // decoder.s["kv_heads"]
    x = g.add(OP.CAST, [x], g.shapes[x], options="CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.FLOAT32)
    seen = g.add(OP.EQUAL, [decoder.mask, g.floats([0.0], [])], g.shapes[decoder.mask], TYPE.BOOL)
    seen = g.add(OP.CONCATENATION, [seen] * group, [1, 1, group * decoder.t, decoder.s["cache"]], TYPE.BOOL, options="ConcatenationOptions", axis=2)
    return g.add(OP.SELECT_V2, [seen, x, g.floats([number], [])], g.shapes[x])


class Accounted(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old = Path(folder.name) / "old.litertlm"

    def plan(self, decoder):
        with mock.patch.object(tiny_file, "_Decoder", decoder):
            tiny_file.write_tiny_file(self.old)
        return rewrite.Rewrite(self.old)

    def test_token_numbers(self):
        class Decoder(tiny_file._Decoder):
            def port(self, name, shape, kind=TYPE.FLOAT32):
                x = super().port(name, shape, kind)
                if name != "tokens":
                    return x
                g = self.g
                if self.tokens == changed:
                    ids = list(range(tiny_file.VOCABULARY))
                    ids[13] = 10
                    return g.add(OP.GATHER, [g.ints(*ids), x], shape, kind, options="GatherOptions")
                for a, b in ((TYPE.INT32, TYPE.INT64), (TYPE.INT64, TYPE.INT32)):
                    x = g.add(OP.CAST, [x], shape, b, options="CastOptions", inDataType=a, outDataType=b)
                x = g.slice(x, [0, 0], shape)
                return g.add(OP.STRIDED_SLICE, [x, g.ints(0, 0), g.ints(*shape), g.ints(1, 1)], shape, kind, options="StridedSliceOptions")

        changed = 0
        self.assertLess(self.plan(Decoder).proved_old, 1e-11)
        for changed in (None, 8):
            with self.subTest(tokens=changed), self.assertRaisesRegex(Refused, "changes token numbers"):
                self.plan(Decoder)

    def test_reshaped_token_table(self):
        import numpy as np

        class Decoder(tiny_file._Decoder):
            def port(self, name, shape, kind=TYPE.FLOAT32):
                x = super().port(name, shape, kind)
                if name != "tokens":
                    return x
                g = self.g
                table = g.reshape(g.tensor([len(ids), 1], kind, data=ids.tobytes()), len(ids))
                return g.add(OP.GATHER, [table, x], shape, kind, options="GatherOptions")

        ids = np.arange(tiny_file.VOCABULARY, dtype="<i4")
        self.assertLess(self.plan(Decoder).proved_old, 1e-11)
        ids[128], ids[130] = ids[130], ids[128]
        with self.assertRaisesRegex(Refused, "changes token numbers"):
            self.plan(Decoder)

    def test_wrapped_token_substitution(self):
        lookup = tiny_file._Graph.look_up

        def changed(g, tokens, count, width):
            if count == (1 if vectors else 4):
                shape = g.shapes[tokens]
                ids = list(range(tiny_file.VOCABULARY))
                ids[13] = 10
                tokens = g.add(OP.GATHER, [g.ints(*ids), tokens], shape, TYPE.INT32, options="GatherOptions")
                if cut:
                    tokens = g.add(OP.SLICE, [tokens, g.reshape(g.ints(0, 0), 2), g.ints(*shape)], shape, TYPE.INT32)
                else:
                    tokens = g.add(OP.ADD, [tokens, g.ints(0)], shape, TYPE.INT32, options="AddOptions")
            return lookup(g, tokens, count, width)

        for vectors in (False, True):
            for cut in (False, True):
                with self.subTest(vectors=vectors, cut=cut), mock.patch.object(tiny_file._Graph, "look_up", changed):
                    tiny_file.write_tiny_file(self.old, vectors=vectors, cache=64, prompts=(16, 4))
                    with self.assertRaisesRegex(Refused, "changes token numbers"):
                        rewrite.Rewrite(self.old, ["input.tokens" if vectors else "attention.two_products"])

    def test_unchanged_tokens(self):
        class Decoder(tiny_file._Decoder):
            def port(self, name, shape, kind=TYPE.FLOAT32):
                x = super().port(name, shape, kind)
                if name != "tokens":
                    return x
                g = self.g
                if self.tokens == 32:
                    start = g.reshape(g.ints(0, 0), 2)
                    size = g.add(OP.SUB, [g.ints(0, 0), g.ints(1, 1)], [2], kind, options="SubOptions")
                    return g.add(OP.SLICE, [x, start, size], shape, kind)
                if self.tokens == 8:
                    return g.add(OP.TRANSPOSE, [x, g.ints(1, 0)], shape[::-1], kind)
                return g.add(OP.ADD, [x, g.ints(offset)], shape, kind, options="AddOptions")

        offset = 0
        self.assertLess(self.plan(Decoder).proved_old, 1e-11)
        offset = 1
        with self.assertRaisesRegex(Refused, "signature decode, difference"):
            self.plan(Decoder)

    def test_unused_rounding(self):
        class Decoder(tiny_file._Decoder):
            def build(self, signature):
                super().build(signature)
                if self.tokens == 8:
                    g = self.g
                    x = g.sub.operators[-1].outputs[0]
                    half = g.add(OP.CAST, [x], g.shapes[x], TYPE.FLOAT16, options="CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.FLOAT16)
                    g.reshape(half, self.t, self.s["hidden"])

        self.assertLess(self.plan(Decoder).proved_old, 1e-11)

    def test_separate_embedder(self):
        lookup = tiny_file._Graph.look_up

        def changed(g, tokens, count, width):
            if count != 1:
                return lookup(g, tokens, count, width)
            if change == "numbers":
                ids = list(range(tiny_file.VOCABULARY))
                ids[13] = 10
                tokens = g.add(OP.GATHER, [g.ints(*ids), tokens], g.shapes[tokens], TYPE.INT32, options="GatherOptions")
            x = lookup(g, tokens, count, width)
            half = g.add(OP.CAST, [x], g.shapes[x], TYPE.FLOAT16, options="CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.FLOAT16)
            if change == "rounding":
                return g.add(OP.CAST, [half], g.shapes[x], TYPE.FLOAT32, options="CastOptions", inDataType=TYPE.FLOAT16, outDataType=TYPE.FLOAT32)
            return x

        for change, reason in (("numbers", "changes token numbers"), ("rounding", "rounds intermediate"), ("unused", None)):
            with self.subTest(change=change), mock.patch.object(tiny_file._Graph, "look_up", changed):
                tiny_file.write_tiny_file(self.old, vectors=True, cache=64, prompts=(16, 4))
                if reason:
                    with self.assertRaisesRegex(Refused, f"decode_embedder.*{reason}"):
                        rewrite.Rewrite(self.old, ["input.tokens"])
                else:
                    self.assertTrue(rewrite.Rewrite(self.old, ["input.tokens"]).takes_tokens_now("decode"))

    def test_rounding_in_the_copied_front(self):
        from fast import accounted
        from test_front import WIDE, wide_vectors, with_picture

        cut = tiny_file._Graph.slice

        def rounded(g, x, begin, size):
            y = cut(g, x, begin, size)
            if begin == [0, 0, 0] and g.shapes[x][-1] > size[-1]:
                for a, b in ((TYPE.FLOAT32, TYPE.FLOAT16), (TYPE.FLOAT16, TYPE.FLOAT32)):
                    y = g.add(OP.CAST, [y], size, b, options="CastOptions", inDataType=a, outDataType=b)
            return y

        with mock.patch.multiple(tiny_file, _Decoder=with_picture(), _embedder=wide_vectors), mock.patch.object(tiny_file._Graph, "slice", rounded):
            tiny_file.write_tiny_file(self.old, **WIDE, cache=64, prompts=(16, 4))
        old = rewrite.opened(self.old)
        self.assertIn("CAST", old.front.kinds)
        with self.assertRaisesRegex(Refused, "rounds intermediate"):
            accounted.check(old.model)

    def test_rounding_in_one_prompt(self):
        def rounded(g, x):
            for a, b in ((TYPE.FLOAT32, TYPE.FLOAT16), (TYPE.FLOAT16, TYPE.FLOAT32)):
                x = g.add(OP.CAST, [x], g.shapes[x], b, options="CastOptions", inDataType=a, outDataType=b)
            return x

        class Decoder(tiny_file._Decoder):
            def cache(self, name, new, shape, axis):
                if self.t == 8 and name == "kv_cache_v_0":
                    g = self.g
                    new = g.mul(rounded(g, g.mul(new, g.floats(2.0**-power, []))), g.floats(2.0**power, []))
                return super().cache(name, new, shape, axis)

        class Ordinary(tiny_file._Decoder):
            def angles(self):
                self.mask = rounded(self.g, self.mask)
                super().angles()
                self.cos = rounded(self.g, self.cos)
                self.sin = self.g.mul(self.sin, rounded(self.g, self.g.floats(1, [])))

        for power in (0, 28):
            with self.subTest(power=power), self.assertRaisesRegex(Refused, "prefill_8.*16 bits"):
                self.plan(Decoder)
        self.assertLess(self.plan(Ordinary).proved_old, 1e-11)

    def test_refused_by_name(self):
        state = dict(norm="0.post_norm")
        for name, kind, how in (
            ("a cut of the hidden state", "MINIMUM", dict(how=limit(OP.MINIMUM, LARGE), **state)),
            ("the same in one prompt graph only", r"MINIMUM \(graph prefill_8\)", dict(how=limit(OP.MINIMUM, LARGE), graphs=("prefill_8",), **state)),
            ("a choice behind a comparison", "LESS", dict(how=chosen, **state)),
            ("a cut of the cache", "MINIMUM", dict(how=limit(OP.MINIMUM, LARGE), operator=OP.DYNAMIC_UPDATE_SLICE)),
            ("a cut of the scores", "MAXIMUM", dict(how=limit(OP.MAXIMUM, -LARGE), operator=OP.SOFTMAX)),
            ("one token by itself", "NOT_EQUAL", dict(how=one_token_is_nothing, norm="0.in_norm")),
            ("some positions by themselves", "choose between numbers", dict(how=early_positions, **state)),
            ("whole numbers", "CAST", dict(how=lambda decoder, x: decoder.g.add(OP.CAST, [decoder.g.add(OP.CAST, [x], decoder.g.shapes[x], TYPE.INT32)], decoder.g.shapes[x]), **state)),
        ):
            with self.subTest(name):
                self.assertRaisesRegex(Refused, kind, self.plan, decoder_with(**how))

    def test_new_graph(self):
        """A writer that puts a cut into its graph: the numbers agree there too."""
        add = graph.Graph.add
        cut = lambda g, x, y: g.op(OP.MINIMUM, [add(g, x, y), g.number(LARGE)], g.shapes[x])
        with mock.patch.object(graph.Graph, "add", cut):
            self.assertRaisesRegex(Refused, "does not pass its own proof: The layers have an operator MINIMUM", self.plan, tiny_file._Decoder)

    def test_scores_may_be_hidden_by_a_choice(self):
        self.assertGreater(self.plan(decoder_with(hidden_by_a_choice, operator=OP.SOFTMAX)).before["SELECT_V2"], 0)


if __name__ == "__main__":
    unittest.main()

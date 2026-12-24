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

"""The look-ahead graph against all pairs of a plain reply."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_late import BASE, prove

from fast.errors import Differs, Refused
from fast.look_ahead import Look, layer

C = replace(BASE, vocab=1024, turned=8)


class Graph(unittest.TestCase):
    def test_drafts(self):
        for drafts in range(1, 7):
            share, tied = (1, 2, 4)[drafts % 3], drafts % 2 == 1
            c = replace(C, heads=share * C.kv_heads, linear_heads=share, back=tied, conv_layers=(0, 2) if tied else (1, 3))
            with self.subTest(drafts):
                prove(c, layer(c, tied), drafts, "pairs" if tied else "one_operator", (1, 4, 16) if drafts == 2 else (16,), tied)

    def test_long_cache(self):
        """The proof makes a cache of a usual length short, and the lengths that follow from it."""
        for drafts in (1, 3, 5, 6):
            c = replace(C, cache=4096)
            with self.subTest(drafts):
                prove(c, layer(c, False), drafts, "one_operator", (16, 64) if drafts == 3 else (16,))

    def test_vocabulary(self):
        with self.assertRaisesRegex(Refused, "divisible"):
            layer(BASE, False)

    def test_faults(self):
        ahead, linear, candidates = Look.ahead, Look.linear, Look.candidates
        gate, project = Look.head_gate, Look.project_pairs

        def more(call, kept, row, x, q, caches):
            return ahead(call, call.g.add(kept, call.g.integers([1])), row, x, q, caches)

        def no_gain(call, x, name, *args):
            return call.g.multiply(x, call.g.number(0)) if name == "look.back" else linear(call, x, name, *args)

        def no_gate(call, x, name):
            y = gate(call, x, name)
            return call.g.constant([1.] * C.head_dim * C.heads, call.g.shapes[y]) if name == "look." else y

        def one_late(call, x, at):
            if call.g.shapes[at] == [1, 1]:
                at = call.g.add(at, call.g.integers([1]))
            return project(call, x, at)

        def shifted(call, scores):
            ids = candidates(call, scores)
            return call.g.subtract(call.g.integers(range(C.vocab - 256, C.vocab + 256, 2)), ids)

        for name, fault in (("ahead", more), ("linear", no_gain), ("head_gate", no_gate), ("project_pairs", one_late), ("candidates", shifted)):
            with self.subTest(name), mock.patch.object(Look, name, fault), self.assertRaises(Differs):
                prove(C, layer(C, False))

    def test_last_pair_twice(self):
        project, ahead, attention = Look.project_pairs, Look.ahead, Look.attention

        def remember(call, x, at):
            q, k, v = project(call, x, at)
            call.pairs = k, v
            return q, k, v

        def last(call, kept, *args):
            call.last = tuple(call.picked(y, kept, 2) for y in call.pairs)
            return ahead(call, kept, *args)

        def double(call, q, mask, caches, extra):
            return attention(call, q, mask, caches, [call.last, *extra])

        with mock.patch.multiple(Look, project_pairs=remember, ahead=last, attention=double), self.assertRaises(Differs):
            prove(C, layer(C, False))

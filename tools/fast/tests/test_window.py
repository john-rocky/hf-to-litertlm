"""Layers that see only a window of the last tokens are refused, also when the window is a single slot shorter than the cache. Then only
the last token of a full context misses anything: the very first slot. No model, no download."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_hidden_slots import SHARED, parts  # noqa: E402

from fast.decoder import Call  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import BOOL, INT32, OP  # noqa: E402
from fast.rewrite import prove_graph  # noqa: E402


def with_window(slots, where=("decode", "prompt")):
    """The writer with a window of its own in the graphs: a token at position p sees the slots behind p - slots."""
    begin = Call.begin

    def windowed(call):
        h, g, t, cache = begin(call), call.g, call.t, call.c.cache
        if ("decode" if call.decode else "prompt") in where:
            behind = g.op(OP.SUB, [g.reshape(call.input_pos, [1, 1, t, 1]), g.constant(np.arange(cache), [1, 1, 1, cache], INT32)], [1, 1, t, cache], INT32)
            near = g.op(OP.LESS, [behind, g.constant([slots], [], INT32)], [1, 1, t, cache], BOOL)
            call.mask = g.op(OP.LOGICAL_AND, [call.mask, near], [1, 1, t, cache], BOOL)
        return h

    return mock.patch.object(Call, "begin", windowed)


class Window(unittest.TestCase):
    def test_as_long_as_the_cache(self):
        with with_window(40):
            self.assertLess(prove_graph(*parts("one_operator", **SHARED)), 1e-11)

    def test_shorter(self):
        for slots in (39, 38, 20):
            for where in (("decode", "prompt"), ("decode",), ("prompt",)):
                with self.subTest(slots=slots, where=where), with_window(slots, where), self.assertRaises(Refused):
                    prove_graph(*parts("one_operator", **SHARED))


if __name__ == "__main__":
    unittest.main()

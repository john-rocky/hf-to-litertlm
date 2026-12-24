"""Graphs that find the angle of a position in two pieces, a block of positions and the place in the block, because 16 bits can not hold the position
itself. The tool takes them for what they are, a plain rotation, after it has run every position; and it refuses one that is wrong anywhere.
Small random files are written and read. No download; about ten seconds.

    python -m unittest tests.test_rotation_in_pieces        or        python tests/test_rotation_in_pieces.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import rewrite  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.read_lm import chooses_slots  # noqa: E402

BLOCK = 64  # positions; the tiny decoder has a cache of 512
HALF = tiny_file.SIZES["head_dim"] // 2


def in_blocks(change=lambda tables: None, end="LESS", hides=False, own=lambda g, x: x):
    """The tiny decoder with such a rotation. change(tables) may spoil sine and cosine of the blocks, [2, width, blocks]; `end` is the comparison with
    the end of a block; with `hides` the same comparisons take the slots of an older block away from a token. own(g, x) is what every layer does with cosine
    and sine before it turns by them."""

    class Decoder(tiny_file._Decoder):
        def turned(self, x):
            of_all = self.cos, self.sin
            self.cos, self.sin = (own(self.g, y) for y in of_all)
            y = super().turned(x)
            self.cos, self.sin = of_all
            return y

        def angles(self):
            g, t, half = self.g, self.t, self.s["head_dim"] // 2
            count = self.s["cache"] // BLOCK
            whole = lambda values, shape: g.tensor(shape, TYPE.INT32, data=np.asarray(values, "<i4").tobytes())
            turns = np.float32(self.s["theta"] ** (-np.arange(half) / half))
            start = np.outer(np.tile(turns, 2).astype("f8"), np.arange(count) * BLOCK)
            tables = np.stack([np.sin(start), np.cos(start)])
            change(tables)
            at = g.add(OP.ADD, [g.reshape(self.positions, 1, t, 1, 1), whole(-BLOCK * np.arange(count), [1, 1, 1, count])], [1, t, 1, count], TYPE.INT32, options="AddOptions")
            compare = lambda kind, number: g.add(getattr(OP, kind), [at, whole([number], [1])], [1, t, 1, count], TYPE.BOOL)
            inside = g.add(OP.LOGICAL_AND, [compare("GREATER_EQUAL", 0), compare(end, BLOCK)], [1, t, 1, count], TYPE.BOOL)
            number = lambda x: g.add(OP.CAST, [x], [1, t, 1, count])
            largest = lambda x: g.add(OP.REDUCE_MAX, [x, g.ints(3)], g.shapes[x][:-1] + [1], options="ReducerOptions", keepDims=True)
            place = g.reshape(largest(g.add(OP.SELECT_V2, [inside, number(at), g.floats([-1], [1])], [1, t, 1, count])), 1, t, 1)
            angle = g.mul(place, g.floats(turns, [half]))
            angle = g.concat([angle, angle], 2)
            cosine, sine = (g.add(op, [angle], g.shapes[angle]) for op in (OP.COS, OP.SIN))
            block_sine, block_cosine = (
                g.plus(g.reshape(largest(g.mul(number(inside), g.floats(x + 2, [2 * half, count]))), 1, t, 2 * half), g.floats([-2], [1])) for x in tables
            )
            self.cos = g.add(OP.SUB, [g.mul(block_cosine, cosine), g.mul(block_sine, sine)], [1, t, 2 * half], options="SubOptions")
            self.sin = g.plus(g.mul(block_sine, cosine), g.mul(block_cosine, sine))
            if hides:  # the last block that a position lies behind loses its slots
                behind = g.add(OP.CAST, [compare("GREATER_EQUAL", BLOCK)], [1, t, 1, count])
                rows = g.add(OP.BATCH_MATMUL, [behind, g.floats(-1e9 * np.repeat(np.eye(count), BLOCK, 1), [1, 1, count, count * BLOCK])], [1, t, 1, count * BLOCK], options="BatchMatMulOptions")
                self.mask = g.plus(self.mask, g.reshape(rows, 1, 1, t, count * BLOCK))

    return Decoder


class RotationInPieces(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))

    def plan(self, *how, **more):
        with mock.patch.object(tiny_file, "_Decoder", in_blocks(*how, **more)):
            tiny_file.write_tiny_file(self.old)
        return rewrite.Rewrite(self.old)

    def test_taken(self):
        plan = self.plan()
        self.assertTrue(plan.old.in_pieces)
        self.assertFalse(plan.rounds_positions)  # the position itself was never rounded
        self.assertFalse(chooses_slots(plan.old.decode))
        self.assertEqual((plan.old.config.theta, plan.old.config.tables), (10000.0, False))
        self.assertEqual((plan.before["REDUCE_MAX"], plan.after["REDUCE_MAX"], plan.after["COS"]), (3, 0, 0))
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])

    def test_layers_with_a_size_of_their_own(self):
        """Code that adds an axis to cosine and sine in every layer: they are the same numbers, and every position is still run."""
        own_size = lambda g, x: g.reshape(x, 1, 1, *g.shapes[x][1:])
        plan = self.plan(own=own_size)
        self.assertTrue(plan.old.in_pieces)
        self.assertEqual(plan.old.config.theta, 10000.0)
        with self.assertRaisesRegex(Refused, "not, at every position, the cosine and sine"):
            self.plan(lambda tables: None, "LESS_EQUAL", own=own_size)

    def test_layers_with_numbers_of_their_own(self):
        """Then it is not known which numbers belong together, and the refusal says so."""
        self.assertRaisesRegex(Refused, "not once for all layers", self.plan, own=lambda g, x: g.mul(x, g.floats([1.0], [1])))

    def test_wrong_somewhere(self):
        """Neither the first nor the last positions show these."""

        def one_number(tables):
            tables[1, [3, HALF + 3], 4] += 1e-3

        def two_blocks(tables):
            tables[:, :, [3, 5]] = tables[:, :, [5, 3]]

        for name, how in (("a number of the fifth block", (one_number,)), ("two blocks exchanged", (two_blocks,)), ("a block ends one position late", (lambda tables: None, "LESS_EQUAL"))):
            with self.subTest(name), self.assertRaisesRegex(Refused, "not, at every position, the cosine and sine"):
                self.plan(*how)

    def test_wrong_in_the_second_half_only(self):
        """Every pair stands twice in a row, once for each half of a head."""

        def one_number(tables):
            tables[1, HALF + 3, 4] += 1e-3

        self.assertRaisesRegex(Refused, "two halves of a head by different numbers", self.plan, one_number)

    def test_window(self):
        """Comparisons that also take slots away are still refused, and as what they are."""
        self.assertRaisesRegex(Refused, "compares positions with each other", self.plan, hides=True)


if __name__ == "__main__":
    unittest.main()

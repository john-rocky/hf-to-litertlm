"""Models whose frequencies do not follow from a base: the writer turns q, k and v as one row in front of the cut, and the reader has to find its way
through that in the new file. Small random files are written, read again and compared; rows that are turned in another way are refused.
No download; about half a minute.

    python -m unittest tests.test_turned_row        or        python tests/test_turned_row.py"""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import rewrite  # noqa: E402
from fast.decoder import Call  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.read_lm import read  # noqa: E402


def stretched(count):
    """`count` frequencies that follow from no base, as for a longer context than the model was first trained with."""
    return np.float32(10000.0 ** (-np.arange(count) / count) / np.linspace(1, 7.3, count))


def old_way(width, gain):
    """The tiny decoder with the first `width` numbers of a head turned by such frequencies, and `gain` on cosine and sine."""

    class Decoder(tiny_file._Decoder):
        def angles(self):
            g = self.g
            at = g.add(OP.CAST, [g.reshape(self.positions, 1, self.t, 1)], [1, self.t, 1], options="CastOptions", inDataType=TYPE.INT32, outDataType=TYPE.FLOAT32)
            angle = g.mul(at, g.floats(stretched(width // 2), [width // 2]))
            angle = g.concat([angle, angle], 2)
            both = [g.add(op, [angle], g.shapes[angle]) for op in (OP.COS, OP.SIN)]
            self.cos, self.sin = [g.mul(x, g.floats(gain, [])) for x in both] if gain != 1 else both

        def turned(self, x):
            g, half, rest = self.g, width // 2, self.s["head_dim"] - width
            left, right = (g.slice(x, [0, 0, 0, at], g.shapes[x][:-1] + [half]) for at in (0, half))
            out = g.plus(g.mul(g.concat([left, right], 3), self.cos), g.mul(g.concat([g.mul(right, g.floats(-1, [])), left], 3), self.sin))
            return g.concat([out, g.slice(x, [0, 0, 0, width], g.shapes[x][:-1] + [rest])], 3) if rest else out

    return Decoder


class TurnedRow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))

    def plan(self, width=16, gain=1.0, forms=()):
        """An old file of 4 query heads and 2 key heads of 16 numbers, and what the tool makes of it."""
        with mock.patch.object(tiny_file, "_Decoder", old_way(width, gain)):
            tiny_file.write_tiny_file(self.old)
        self.new.unlink(missing_ok=True)
        return rewrite.Rewrite(self.old, forms)

    def test_read_again(self):
        """The new file holds the weights of the old one, says the same about the model, and leaves nothing to do."""
        cases = (16, 1.0, ()), (8, 1.19, ()), (8, 1.19, ("attention.two_products",)), (8, 1.19, ("rotation.operator",)), (16, 1.0, ("rotation.written",))
        for width, gain, forms in (*cases, (16, 1.0, ("rotation.computed",)), (8, 1.19, ("rotation.computed",))):
            with self.subTest(width=width, gain=gain, forms=forms):
                plan = self.plan(width, gain, forms)
                config = plan.old.config
                np.testing.assert_array_equal(np.float32(config.frequencies), stretched(width // 2))
                self.assertEqual((config.turned or config.head_dim, round(config.rope_gain, 5)), (width, gain))
                plan.write(self.new)
                self.assertEqual(plan.after["GATHER"] > 0, not {"rotation.operator", "rotation.written"} & set(forms))
                self.assertTrue(plan.compare(self.new)["same"])
                again = rewrite.Rewrite(self.new, forms)
                self.assertAlmostEqual(again.old.config.rope_gain, config.rope_gain, places=8)  # a table holds it in 32 bits
                self.assertEqual(replace(again.old.config, rope_gain=config.rope_gain), config)
                self.assertEqual(again.before, again.after)

    def test_partners(self):
        """A file of somebody else may exchange the numbers of a joined row in any way: with another head, or in v, which is not turned."""
        self.plan().write(self.new)
        old = read(self.new)
        self.assertEqual([old.roles.rows[f"0.{x}"] for x in "qkv"], [((0, 64),), ((64, 32),), ((96, 32),)])
        flow, right = old.roles.flow, self.new.read_bytes()
        at, count, _ = next(flow.tensors[s.inputs[1]].place for s in flow.steps if s.kind == "GATHER" and flow.size(s.inputs[0]) == flow.size(s.inputs[1]))
        for name, one, other in (("two heads of q", 0, 16), ("q and k", 63, 64), ("inside v", 96, 97)):
            partners = np.frombuffer(right[at : at + count], "<i4").copy()
            partners[[one, other]] = partners[[other, one]]
            self.new.write_bytes(right[:at] + partners.tobytes() + right[at + count :])
            with self.subTest(name), self.assertRaisesRegex(Refused, "not each head of q and k by itself"):
                read(self.new)

    def test_factors(self):
        """Nor does every factor that depends on the position hold cosines and sines: here it is the position itself."""

        def computed(call, parts):
            g, width = call.g, sum(x.shape[1] for x in parts)
            return g.multiply(g.reshape(g.cast(call.input_pos), [call.t, 1]), g.constant(np.ones(width), [1, width]))

        with mock.patch.object(Call, "look_up", computed), mock.patch.object(rewrite, "prove_graph", return_value=0.0):
            self.plan().write(self.new)
        self.assertRaisesRegex(Refused, "does not hold the rows of q, k and v", read, self.new)


if __name__ == "__main__":
    unittest.main()

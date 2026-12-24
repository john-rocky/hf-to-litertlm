"""A model whose layers turn their heads in two ways, in a file with the operator odml.rope in every layer. A GPU turns by the base that an operator
names, a CPU by what stands in its body. So each operator has to name what its own body computes, not what some other layer of the model does.
No model, no download; about 30 seconds.

    python -m unittest tests.test_two_rotations        or        python tests/test_two_rotations.py"""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import write_tiny_file  # noqa: E402

from fast import decoder, operators, rewrite  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import frequencies  # noqa: E402
from fast.read_lm import read  # noqa: E402

LAYERS, SECOND = 5, (1, 4)  # so many layers, and those that turn in the second way
FIRST_BASE, SECOND_BASE = 65536.0, 5e6
ROW = tuple(float(x) for x in frequencies(SECOND_BASE, 16))  # for the 16 numbers of a head
CONTRADICTS = "an operator odml.rope in .* says max_timescale = .*, and its body computes with "


class TwoRotations(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tiny, self.path, self.new = (Path(folder.name) / f"{name}.litertlm" for name in ("tiny", "old", "new"))
        write_tiny_file(self.tiny, layers=LAYERS, theta=FIRST_BASE)

    def old(self, named, **second):
        """An old file. `named`: {layer: the base that its operators name}, for the layers that do not name their own. `second`: how the layers of
        SECOND turn, in the fields of Config."""

        def rope(g, x, positions, c):
            g.heads_turned = getattr(g, "heads_turned", -1) + 1
            layer = g.heads_turned // 2  # q and k of a layer follow each other
            own = replace(c, **{"frequencies": ROW, **second}) if layer in SECOND else c
            return operators.rope(g, x, positions, replace(own, max_timescale=named.get(layer, SECOND_BASE if layer in SECOND else FIRST_BASE)))

        self.path.unlink(missing_ok=True)
        with mock.patch.object(decoder, "rope", rope), mock.patch.object(rewrite, "prove_graph", return_value=0.0):
            rewrite.Rewrite(self.tiny, ("rotation.operator",)).write(self.path)
        return read(self.path)

    def test_every_operator_names_its_own_base(self):
        old = self.old({})
        c = old.config
        self.assertEqual((c.theta, c.max_timescale, c.frequency_layers, c.frequencies), (FIRST_BASE, FIRST_BASE, SECOND, ROW))
        self.assertLess(old.prove(), 1e-11)
        plan = rewrite.Rewrite(self.path)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        self.assertEqual(read(self.new).config.frequency_layers, SECOND)

    def test_an_operator_names_the_base_of_other_layers(self):
        """The body is right, so no comparison of numbers shows it."""
        other = {layer: FIRST_BASE if layer in SECOND else SECOND_BASE for layer in range(LAYERS)}
        for layers in ((1,), (0,), SECOND, (0, 2, 3), tuple(range(LAYERS))):
            with self.subTest(layers=layers):
                self.assertRaisesRegex(Refused, CONTRADICTS + "(65536|5000000).0", self.old({layer: other[layer] for layer in layers}).prove)

    def test_a_rotation_that_no_base_describes(self):
        """Layers with a stretched context: a GPU has no name for what they do, whatever their operators say."""
        stretched = tuple(x / 8 if i > 2 else x for i, x in enumerate(frequencies(FIRST_BASE, 16).tolist()))
        for base in (FIRST_BASE, SECOND_BASE):
            with self.subTest(base=base):
                old = self.old(dict.fromkeys(SECOND, base), frequencies=stretched)
                self.assertEqual((old.config.frequency_layers, old.config.max_timescale), (SECOND, FIRST_BASE))
                self.assertRaisesRegex(Refused, CONTRADICTS + "a rotation that no base describes", old.prove)


if __name__ == "__main__":
    unittest.main()

"""One layer turns the first 32 of 64 pairs by cutting cosine and sine, the next turns all 64. The pairs span the whole head in both."""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_file import fast  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import attributes, decoder, operators  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import frequencies  # noqa: E402
from fast.pack import write_file  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.rewrite import Rewrite  # noqa: E402

BASE = 1_000_000.0
ROW = tuple(frequencies(BASE, 128)[:32].tolist()) + (0.0,) * 32


def with_cut(fault):
    """The operator still names one half, whatever its body computes."""
    phase = operators.phase

    def cut(g, positions, c):
        if c.frequency_layers:
            return phase(g, positions, c)
        waves = phase(g, positions, replace(c, theta=BASE, frequencies=()))
        if fault == "whole":
            return waves
        t = g.shapes[positions][1]

        def keep(x, fill):
            if fault == "cosine only" and not fill:
                return x
            n = 48 if fault == "three quarters" or fault == "unequal" and fill else 32
            first = g.slice(x, [0, 0, int(fault == "offset")], [1, t, n])
            tail = np.full([1, t, 64 - n], 1 - fill if fault == "swapped" else fill, "f4")
            if fault == "last token" and t > 1:
                tail[0, -1, -1] = 0.5
            still = g.constant(tail, tail.shape)
            return g.concat([still, first] if fault == "front" else [first, still], 2)

        return keep(waves[0], 1), keep(waves[1], 0)

    return cut


class CutRotation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tiny, self.old, self.new = (Path(folder.name) / (n + ".litertlm") for n in ("tiny", "old", "new"))
        write_tiny_file(self.tiny, bits=4, heads=2, kv_heads=1, head_dim=128, prompts=(8,), vectors=True)

    def write(self, fault="", form="max", theta=10000.0):
        tiny = read(self.tiny)
        c = replace(tiny.config, theta=theta, max_timescale=theta, frequencies=ROW, frequency_layers=(0,))
        sections = [(s.number, s.items, tiny.container.data(s)) for s in tiny.container.sections if s.model_type != tiny.section.model_type]
        rope = operators.turn if form == "open" else operators.rope
        with mock.patch.object(operators, "phase", with_cut(fault)), mock.patch.object(decoder, "rope", rope):
            graph = decoder.write_graph(c, "published" if form == "open" else form, tiny.lengths)
        write_file(self.old, graph, tiny.matrices, sections)

    def test_file(self):
        self.write()
        c = read(self.old).config
        self.assertEqual((c.theta, c.frequency_layers, c.frequencies, c.turned), (10000, (0,), ROW, 0))
        code, text = fast("file", "--form", "input.tokens", "--threads", 1, self.old, self.new)
        self.assertEqual(code, 0, text)
        self.assertIn("Passed on a CPU", text)
        self.assertEqual(read(self.new).config.frequencies, ROW)

    def test_open(self):
        self.write(form="open")
        plan = Rewrite(self.old)
        self.assertEqual((plan.before["COS"], plan.before["odml.rope"]), (4, 0))
        self.assertEqual(plan.old.config.frequencies, ROW)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])

    def test_same_row_before_the_cut(self):
        """Only the cut distinguishes the two rotations, including in the separate operators for q and k."""
        self.write(form="published", theta=BASE)
        plan = Rewrite(self.old)
        self.assertEqual(plan.before["odml.rope"], 4)
        self.assertEqual((plan.old.config.theta, plan.old.config.frequency_layers, plan.old.config.frequencies), (BASE, (0,), ROW))

    def test_without_proportion(self):
        self.write(form="published")
        old = read(self.old)
        half, _, whole, _ = [o.attributes for o in old.decode.graph.operators if o.kind == "odml.rope"]
        del whole["proportion"]
        half["partial_rotary_factor"] = half.pop("proportion")
        attributes.compare(old.decode, old.config)
        del half["partial_rotary_factor"]
        self.assertRaisesRegex(Refused, "does not give that proportion", attributes.compare, old.decode, old.config)

    def refused(self, fault, words, form="max"):
        self.write(fault, form)
        self.assertRaisesRegex(Refused, words, Rewrite, self.old)

    def test_three_quarters(self):
        self.refused("three quarters", "says proportion = 0.5, and its body computes with 0.75")

    def test_ones_and_zeros_exchanged(self):
        self.refused("swapped", "ones for cosine and zeros for sine")

    def test_still_half_first(self):
        self.refused("front", "constant after the first columns")

    def test_only_cosine_cut(self):
        self.refused("cosine only", "same columns of cosine and sine")

    def test_unequal_cuts(self):
        self.refused("unequal", "same columns of cosine and sine")

    def test_all_pairs_turn(self):
        self.refused("whole", "says proportion = 0.5, and its body computes with 1.0")

    def test_later_columns(self):
        self.refused("offset", "first columns", form="open")

    def test_one_wrong_number_in_a_prompt(self):
        self.refused("last token", "ones for cosine and zeros for sine", form="published")


if __name__ == "__main__":
    unittest.main()

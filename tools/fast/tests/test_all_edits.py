"""Prompt cuts, linear attention and RMS norms together on a small random model."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_conv_state import OlderStates  # noqa: E402
from test_inplace import write_sections  # noqa: E402
from test_linear import HIDDEN, SpelledOut  # noqa: E402
from test_norms import PLAIN, Spelled, Tables, last_operator_left_out  # noqa: E402

from fast import inplace, linear, norms, rms_norm  # noqa: E402
from fast.check_inplace import Claim  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.fields import open_graph  # noqa: E402
from fast.forms import NORM  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.plans import InPlace, plan_for  # noqa: E402
from fast.regraph import read_tables, written  # noqa: E402


def norm(g, x, name, eps):
    """The small norms inside linear attention are composites in this spelling of the block."""
    return PLAIN(g, x, name, eps) if name.endswith("gain") else Spelled(g, x, name, eps)


def damaged_copy(old, new, damage):
    """Change the decoder tables and give the damaged section its own hash."""
    container = Container(old)
    decoder = inplace.find_decoder(container)
    graph = open_graph(container, decoder)
    model = read_tables(graph)
    damage(model)
    places = list(graph.inside) + [None] * (len(model.buffers) - len(graph.inside))
    sections = [
        (s.number, {k: v for k, v in s.items.items() if k != "sha256"},
         written(model, places) if s is decoder else container.data(s)) for s in container.sections
    ]
    write_sections(new, sections, container.system)


class AllEdits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.at = Path(folder.name)
        for name, way in (("spelled", norm), ("joined", PLAIN)):
            with (
                mock.patch.object(tiny_file, "_Decoder", SpelledOut),
                mock.patch.object(tiny_file._Graph, "norm", way),
                mock.patch.object(Spelled, "other", {"gain_shape": [1, 1, HIDDEN]}),
            ):
                tiny_file.write_tiny_file(cls.at / f"{name}.litertlm", hidden=HIDDEN, cache=2048, prompts=(256, 16))

    def edited(self, name, new, path=None, forms=()):
        old, new = (self.at / f"{part}.litertlm" for part in (name, new))
        plan = plan_for(old, forms, path)
        self.assertIsInstance(plan, InPlace)
        plan.write(new)
        self.assertTrue(plan.compare(new)["passed"])
        self.assertTrue(inplace.plan_of_pair(old, new).check(new)["passed"])
        return plan.plan, new

    def test_each_has_its_part(self):
        plan, new = self.edited("spelled", "all")
        self.assertEqual([e["name"] for e in plan.edits], ["prompt_end", "linear_block", "rms_norm"])
        container = Container(new)
        model = Model(container.source, inplace.find_decoder(container).begin)
        for signature in plan.operators:
            kinds = [o.kind for o in model.signature(signature).graph.operators]
            self.assertEqual((kinds.count(linear.NAME), kinds.count("RSQRT"), kinds.count(linear.UPDATE)), (2, 0, 0), signature)
            self.assertGreaterEqual(kinds.count(rms_norm.NAME), 6)
        with self.assertRaises(inplace.NothingToEdit):
            inplace.plan_edits(container)

    def test_the_cpu_default_leaves_the_norms_spelled_out(self):
        plan, _ = self.edited("spelled", "cpu", path="cpu")
        self.assertEqual([e["name"] for e in plan.edits], ["prompt_end", "linear_block"])
        plan, _ = self.edited("spelled", "asked", path="webgpu", forms=(NORM,))
        self.assertIn("rms_norm", [e["name"] for e in plan.edits])

    def test_nothing_where_no_norm_is_spelled_out(self):
        _, new = self.edited("joined", "with")
        with mock.patch.object(inplace, "EDITS", [e for e in inplace.EDITS if e.form != NORM]):
            _, before = self.edited("joined", "without")
        self.assertEqual(new.read_bytes(), before.read_bytes())

    def test_an_operator_claimed_by_an_earlier_edit_stays_with_that_edit(self):
        plan = inplace.plan_edits(Container(self.at / "spelled.litertlm"))
        edit = next(e for e in inplace.EDITS if e.form == NORM)
        claims = norms.find(plan.skim)
        first, *others = claims["decode"].proofs
        covered = {"decode": Claim(gone=frozenset(first.old[:1]))}
        remaining = inplace.edit_claims(edit, plan.skim, [(inplace.EDITS[1], covered)])
        self.assertEqual([p.old for p in remaining["decode"].proofs], [p.old for p in others])
        self.assertEqual(remaining["prefill_16"], claims["prefill_16"])

    def test_norms_after_a_dequantization_and_with_a_state_edit(self):
        with (
            mock.patch.object(tiny_file, "_Decoder", OlderStates),
            mock.patch.object(tiny_file._Graph, "norm", norm),
            mock.patch.object(Spelled, "other", {"gain_shape": [1, 1, HIDDEN]}),
            mock.patch.object(OlderStates, "other", {"half_constant": True}),
        ):
            tiny_file.write_tiny_file(self.at / "states.litertlm", hidden=HIDDEN, prompts=(16, 4))
        plan, _ = self.edited("states", "turned")
        self.assertEqual([e["name"] for e in plan.edits], ["prompt_end", "rms_norm", "conv_state"])

    def test_the_finished_file_checks_the_body(self):
        plan, new = self.edited("spelled", "good_body")
        with mock.patch.object(rms_norm, "compute", wraps=rms_norm.compute) as compute:
            self.assertTrue(plan.check(new)["passed"])
        bodies = sum(
            len(claim.proofs) for edit, claims in plan.found if edit.form == NORM for claim in claims.values()
        )
        self.assertGreater(bodies, 0)
        self.assertGreaterEqual(compute.call_count, bodies)
        damaged = self.at / "bad_body.litertlm"
        damaged_copy(new, damaged, lambda model: last_operator_left_out(Tables(model, b"decode")))
        with self.assertRaisesRegex(Refused, "leaves out the operators"):
            inplace.plan_of_pair(self.at / "spelled.litertlm", damaged).check(damaged)

    def test_the_two_shapes_of_a_gain_have_the_same_bytes(self):
        random_weights = tiny_file._random_weights

        def weights(*args):
            values = random_weights(*args)
            values["0.post_norm"][0] = 0
            return values

        old = self.at / "zero_gain.litertlm"
        with (
            mock.patch.object(tiny_file, "_Decoder", SpelledOut),
            mock.patch.object(tiny_file, "_random_weights", weights),
            mock.patch.object(tiny_file._Graph, "norm", norm),
            mock.patch.object(Spelled, "other", {"gain_shape": [1, 1, HIDDEN]}),
        ):
            tiny_file.write_tiny_file(old, hidden=HIDDEN, prompts=(16, 4))
        _, new = self.edited("zero_gain", "same_gain")
        damaged = self.at / "different_gain.litertlm"

        def change(model):
            tables = Tables(model, b"decode")

            def next_gain(values):
                values[0] = np.nextafter(values[0], np.float32(1))
                return values

            tables.change(tables.g, int(tables.blocks[1].inputs[1]), next_gain)

        damaged_copy(new, damaged, change)
        with self.assertRaisesRegex(Refused, "its gain differs from the constant in its body"):
            inplace.plan_of_pair(old, damaged).check(damaged)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_same_answers(self):
        from fast.run_inplace import same_answers

        _, new = self.edited("spelled", "run")
        line = same_answers(self.at / "spelled.litertlm", new, 2)
        self.assertTrue(line["passed"] and line["scores"] > 10)


if __name__ == "__main__":
    unittest.main()

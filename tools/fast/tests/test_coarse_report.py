"""Experts that stay coarse after retrying with finer scales."""
from unittest.mock import patch

from fast import expert_inputs, model
from tests import test_finer_scales as finer
from tests.test_original import Folder


class Coarse(Folder):
    def test_final_notes(self):
        finer.gated(self.folder, 96, (0, 2), edges=True)
        work = expert_inputs.with_gate

        def planted(layer, *args):
            saved = work(layer, *args)
            errors = args[-2]
            # The first attempt has an extra fault that the retry fixes.
            if layer.number == 0:
                errors.extend([(.41, 3, "gate"), (.39, 3, "down"), (.40, 1, "up")])
                if args[2] == 0:
                    errors.append((.8, 0, "gate"))
            return saved

        with patch.object(expert_inputs, "with_gate", planted), patch.object(model, "prove_graph", return_value=0):
            path, report, told = finer.Scales.write(self, "retry")
        self.assertTrue(path.is_file())
        coarse = report["experts"]["coarse"]
        self.assertEqual([(x["layer"], x["expert"], x["part"]) for x in coarse],
                         [(1, 3, "gate"), (1, 1, "up"), (1, 2, "down"), (3, 2, "down")])
        self.assertEqual(coarse[0]["relative_error"], .41)
        self.assertIn("4 experts", told)
        notes = [line for line in told.splitlines() if line.startswith("note      layer ")]
        self.assertEqual(len(notes), 3)
        self.assertEqual(notes[0], "note      layer 1, expert 3: gate has a relative error of 0.41 after the retry")
        self.assertGreater(told.index(notes[0]), told.index("written   "))

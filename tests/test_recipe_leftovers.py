import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert  # noqa: E402

FAKE = """import os, sys
out = sys.argv[2]
for n in ("model.litertlm", "model_wi8fc.litertlm", os.path.basename(sys.argv[1]) + "_int8.litertlm"):
    open(os.path.join(out, n), "wb").write(b"x")
"""


class RecipeLeftovers(unittest.TestCase):
    def run_recipe(self, src_name):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "fake_recipe.py").write_text(FAKE)
            out = d / "out"
            out.mkdir()
            (out / "keep.litertlm").write_bytes(b"y")
            report = {"decisions": {"params": 1_000_000_000}}
            with patch.object(convert, "REPO_ROOT", d), patch.object(convert, "resolve_litert_lm_cli",
                                                                      return_value=None):
                bundle = convert.convert_via_recipe(report, {"script": "fake_recipe.py"}, str(d / src_name),
                                                    out, d)
            return bundle.name, sorted(p.name for p in out.iterdir())

    def test_stage_files_removed_bundle_kept(self):
        name, left = self.run_recipe("granite-4.0-1b")
        self.assertEqual(name, "granite-4.0-1b_int8.litertlm")
        self.assertEqual(left, ["granite-4.0-1b_int8.litertlm", "keep.litertlm"])

    def test_source_named_model_keeps_its_bundle(self):
        # a source folder named "model" gives model_int8.litertlm, never one of the stage names
        name, left = self.run_recipe("model")
        self.assertEqual(name, "model_int8.litertlm")
        self.assertEqual(left, ["keep.litertlm", "model_int8.litertlm"])


if __name__ == "__main__":
    unittest.main()

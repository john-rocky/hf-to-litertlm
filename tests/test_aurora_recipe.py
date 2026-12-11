"""Route the upstream dotted model type and refuse changed Aurora code, routing or chat."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import remote_code
from verify_quality import reference_score


class AuroraRecipe(unittest.TestCase):
    def test_source_reference(self):
        entry = remote_code.RECIPES["aurora2.5"]
        source = "AuroraAI-Research/Aurora2.5-400M-A20M-SFT@7d5200fd4b2af88b117dd16fd77d8b71c09f815f"
        self.assertEqual(entry.reference, {source: "aurora2_5_work/reference_8q.json"})
        self.assertEqual(reference_score(ROOT / entry.reference[source])[0], 5)

    def test_reviewed_source(self):
        entry = remote_code.RECIPES["aurora2.5"]
        self.assertIs(entry, remote_code.RECIPES["aurora2_5"])
        self.assertEqual(entry.requires["model_type"], "aurora2.5")
        self.assertTrue((ROOT / entry.script).is_file())
        self.assertEqual(entry.recipes, ("int8", "gpu"))
        self.assertEqual(entry.code_blobs, {
            "configuration_aurora2_5.py": "c0b707c63976f57120e7e7fdde80a4ad013e60c6",
            "modeling_aurora2_5.py": "5df4cf0bd246f508a180724d30c41c4047b87322",
        })
        self.assertEqual(entry.template_sha256, "8bb756320cff4d863e599a971eac00f507fc37a8fe5481d4eb9b09652160dd2d")
        changed = dict(entry.code_blobs, **{"modeling_aurora2_5.py": "changed"})
        for cfg, blobs, reason in [
            (dict(entry.requires, num_experts_per_tok=1), entry.code_blobs, "remote_recipe_config"),
            (entry.requires, changed, "remote_recipe_code_changed"),
            (entry.requires, entry.code_blobs, "remote_recipe_template"),
        ]:
            with self.subTest(reason=reason), self.assertRaises(remote_code.Refused) as caught:
                remote_code.vet("aurora2.5", cfg, blobs, "text-generation", "changed")
            self.assertEqual(caught.exception.reason, reason)

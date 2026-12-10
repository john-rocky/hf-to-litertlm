"""Quark's static writer is restricted to the reviewed code and attention layout."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from remote_code import RECIPES, Refused, vet


class QuarkRecipe(unittest.TestCase):
    def test_pins_and_refusals(self):
        entry = RECIPES["quark"]
        self.assertTrue((ROOT / entry.script).is_file())
        self.assertEqual(entry.recipes, ("int8",))
        self.assertEqual(entry.code_blobs, {
            "configuration_quark.py": "ec0d38ba8aea811ee72213792881f65f8f965158",
            "modeling_quark.py": "bfaf316e7609d01b75f5d9a9dff59f19696051b0",
        })
        self.assertEqual(entry.template_sha256, "68133a236843875dba48156dad9ff9835ed93d3eb8bc1f68a5eb66a648e38f5a")
        for cfg, blobs, reason in [
            (dict(entry.requires, layer_types=["full_attention"] * 16), entry.code_blobs, "remote_recipe_config"),
            (dict(entry.requires, rope_scaling={"factor": 1.0}), entry.code_blobs, "remote_recipe_config"),
            (entry.requires, dict(entry.code_blobs, **{"modeling_quark.py": "changed"}), "remote_recipe_code_changed"),
            (entry.requires, entry.code_blobs, "remote_recipe_template"),
        ]:
            with self.subTest(reason=reason), self.assertRaises(Refused) as caught:
                vet("quark", cfg, blobs, "text-generation", "changed template")
            self.assertEqual(caught.exception.reason, reason)

    def test_base_reference_is_pinned_to_its_measured_revision(self):
        from verify_continuation import NEW_TOKENS, OPENINGS
        references = RECIPES["quark"].reference
        base = "empero-ai/Quark-150M-1M-Base@b6326f39ef238a82dcb43455cb30097f0b70de3d"
        measurement = json.loads((ROOT / references[base]).read_text())
        self.assertEqual(base, f"{measurement['model']}@{measurement['revision']}")
        self.assertEqual(measurement["kind"], "continuation_reference")
        self.assertEqual(measurement["dtype"], "float32")
        self.assertEqual(measurement["new_tokens"], NEW_TOKENS)
        self.assertEqual(measurement["stop"], [0, 9, 32769])
        self.assertEqual([row["prompt"] for row in measurement["prompts"]], list(OPENINGS))

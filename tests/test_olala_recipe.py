"""Olala's pinned recipe must reject a changed mixer, code blob or template."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import remote_code


class OlalaRecipe(unittest.TestCase):
    def test_pin_and_refusals(self):
        entry = remote_code.RECIPES["olala"]
        self.assertTrue((ROOT / entry.script).is_file())
        self.assertEqual(entry.recipes, ("int8",))
        self.assertEqual(entry.code_blobs, {
            "configuration_olala.py": "72d459b83032b576ce92af0f861b758aaf3fea13",
            "modeling_olala.py": "32ec457d67dcb35a5445117d766edd6e7d07a0cc",
        })
        self.assertEqual(entry.template_sha256, "99a24952c060e95950aca0776f83e9d41638cc6d03f32a6a5ad3e00f692b8ef7")
        for cfg, blobs, reason in [
                (dict(entry.requires, layers_config="V"), entry.code_blobs, "remote_recipe_config"),
                (entry.requires, dict(entry.code_blobs, **{"modeling_olala.py": "new"}), "remote_recipe_code_changed"),
                (entry.requires, entry.code_blobs, "remote_recipe_template")]:
            with self.subTest(reason=reason), self.assertRaises(remote_code.Refused) as caught:
                remote_code.vet("olala", cfg, blobs, "text-generation", "edited template")
            self.assertEqual(caught.exception.reason, reason)

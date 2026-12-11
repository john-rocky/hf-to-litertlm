"""Quark's static writer is restricted to the reviewed code and attention layout."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from remote_code import RECIPES, Refused, vet


class QuarkRecipe(unittest.TestCase):
    def test_pins_and_refusals(self):
        entry = RECIPES["quark"]
        self.assertTrue((ROOT / entry.script).is_file())
        self.assertEqual(entry.recipes, ("int8", "gpu"))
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

    def test_plain_rope_and_missing_factor_defaults(self):
        entry = RECIPES["quark"]
        plain = dict(entry.requires)
        for key in ("partial_rotary_factor", "partial_rotary_factor_local", "rope_parameters"):
            del plain[key]
        template = "reviewed template"
        digest = hashlib.sha256(template.encode()).hexdigest()
        with patch.object(entry, "template_sha256", digest):
            for context, theta in ((4096, 500000), (32768, 500000), (131072, 4000000)):
                cfg = dict(plain, max_position_embeddings=context, rope_theta_global=theta)
                with self.subTest(context=context):
                    vet("quark", cfg, entry.code_blobs, "text-generation", template)
                for change in ({"partial_rotary_factor": 0.5}, {"partial_rotary_factor_local": None},
                               {"rope_theta_global": theta + 1}, {"rope_scaling": {"factor": 8}},
                               {"rope_parameters": {}}, {"max_position_embeddings": 1048576}):
                    with self.subTest(change=change), self.assertRaises(Refused) as caught:
                        vet("quark", dict(cfg, **change), entry.code_blobs, "text-generation", template)
                    self.assertEqual(caught.exception.reason, "remote_recipe_config")

    def test_base_reference_is_pinned_to_its_measured_revision(self):
        from verify_continuation import NEW_TOKENS, OPENINGS
        references = RECIPES["quark"].reference
        checkpoints = {
            "1M-Base@b6326f39ef238a82dcb43455cb30097f0b70de3d": [0, 9, 32769],
            "128K-Base@37a275318ffd2deb30e1969a6b30286da591ff0b": [0, 9, 32769],
            "32K-Base@3e65e88a27e2aa5203b4fc0e602e7cb17a151a61": [0, 9],
            "32K-Raw@6e321f1e73a4f5dec08fba3a0fd54ff87a4e96de": [0, 9],
        }
        for checkpoint, stop in checkpoints.items():
            with self.subTest(checkpoint=checkpoint):
                source = f"empero-ai/Quark-150M-{checkpoint}"
                measurement = json.loads((ROOT / references[source]).read_text())
                self.assertEqual(source, f"{measurement['model']}@{measurement['revision']}")
                self.assertEqual(measurement["kind"], "continuation_reference")
                self.assertEqual(measurement["dtype"], "float32")
                self.assertEqual(measurement["new_tokens"], NEW_TOKENS)
                self.assertEqual(measurement["stop"], stop)
                self.assertEqual([row["prompt"] for row in measurement["prompts"]], list(OPENINGS))

    def test_zero_reference_contains_the_authors_chat_answers(self):
        from verify_quality import reference_answers, score_answers
        source = "empero-ai/Quark-150M-128K-Zero@eafc2089d4634b3d7adc37e5b5e7dd7f7c745aeb"
        path = ROOT / RECIPES["quark"].reference[source]
        measurement = json.loads(path.read_text())
        self.assertEqual(source, f"{measurement['model']}@{measurement['revision']}")
        score, _ = score_answers(reference_answers(path))
        self.assertEqual(score, 5)

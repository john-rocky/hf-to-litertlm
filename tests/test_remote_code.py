"""Only reviewed model code and revision-specific raw-text references reach the writer."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from remote_code import KLM_BASE, KLM_CHAT, RECIPES, Refused, klm_recipe, vet


class RemoteCode(unittest.TestCase):
    def test_chat_gpu_recipe_is_bound_to_the_reviewed_source(self):
        self.assertEqual(klm_recipe(KLM_CHAT).recipes, ("int8", "int4", "gpu"))
        for source in (KLM_CHAT[:-1] + "0", KLM_CHAT.replace("MinimaLabs/", "other/")):
            with self.subTest(source=source):
                self.assertNotIn("gpu", klm_recipe(source).recipes)

    def test_each_file_must_match_a_whole_checked_blob(self):
        template = "test template"
        first, second = RECIPES["klm"].code_blobs["modeling_klm.py"]
        config_blob = RECIPES["klm"].code_blobs["configuration_klm.py"][0]
        rc = replace(RECIPES["klm"], template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                     code_blobs={"modeling_klm.py": (first, second), "configuration_klm.py": config_blob})
        blobs = {"configuration_klm.py": config_blob}
        with patch.dict(RECIPES, klm=rc):
            for blob in (first, second):
                with self.subTest(blob=blob):
                    blobs["modeling_klm.py"] = blob
                    self.assertIs(vet("klm", rc.requires, blobs, rc.pipeline_tag, template), rc)
            for name in blobs:
                for bad in (None, blobs[name][:8], "0" * 40):
                    with self.subTest(name=name, bad=bad), self.assertRaises(Refused) as exc:
                        changed = dict(blobs, **{name: bad})
                        if bad is None:
                            del changed[name]
                        vet("klm", rc.requires, changed, rc.pipeline_tag, template)
                    self.assertEqual(exc.exception.reason, "remote_recipe_code_changed")

    def test_base_reference_and_template_are_bound_to_the_revision(self):
        rc = RECIPES["klm"]
        blobs = {name: ids[-1] for name, ids in rc.code_blobs.items()}
        source = KLM_BASE
        base = vet("klm", rc.requires, blobs, rc.pipeline_tag, None, source)
        self.assertEqual(base.reference[source], "klm_work/reference_continuations.json")
        self.assertIsNone(base.template_sha256)
        self.assertEqual(base.recipes, ("int8", "gpu"))
        for revision, template in ((source, ""), (source, "edited"), (source, {}), (source + "0", None)):
            with self.subTest(revision=revision, template=template), self.assertRaises(Refused) as exc:
                vet("klm", rc.requires, blobs, rc.pipeline_tag, template, revision)
            self.assertEqual(exc.exception.reason, "remote_recipe_template")
        with self.assertRaises(Refused) as exc:
            vet("klm", dict(rc.requires, yarn_factor=16), blobs, rc.pipeline_tag, None, source)
        self.assertEqual(exc.exception.reason, "remote_recipe_config")

    def test_klm_15_uses_its_own_code_and_continuations(self):
        source = "MinimaLabs/KLM-1.5@2abc9157ca3ac36177ff76bbfcfe82d8a569b0d5"
        blobs = {"modeling_klm.py": "e9f5a7abea076e445d82bd518fe20f84576627de",
                 "configuration_klm.py": "2d9b469add6a442755450e9adcbcbcf5cacec776"}
        cfg = RECIPES["klm"].requires
        recipe = vet("klm", cfg, blobs, "text-generation", None, source)
        self.assertEqual(recipe.recipes, ("int8",))
        self.assertIsNone(recipe.template_sha256)
        self.assertEqual(recipe.reference, {source: "klm_work/reference_1_5_continuations.json"})
        from verify_continuation import NEW_TOKENS, OPENINGS
        ref = json.loads((Path(__file__).resolve().parents[1] / recipe.reference[source]).read_text())
        self.assertEqual((ref["kind"], ref["new_tokens"], ref["stop"]), ("continuation_reference", NEW_TOKENS, [2]))
        self.assertEqual([r["prompt"] for r in ref["prompts"]], list(OPENINGS))

        for name, reviewed in RECIPES["klm"].code_blobs.items():
            with self.subTest(name=name), self.assertRaises(Refused) as exc:
                vet("klm", cfg, {**blobs, name: reviewed[-1]}, "text-generation", None, source)
            self.assertEqual(exc.exception.reason, "remote_recipe_code_changed")
        for revision, config, template, reason in (
                (source + "0", cfg, None, "remote_recipe_code_changed"),
                (source, cfg, "edited", "remote_recipe_template"),
                (source, dict(cfg, yarn_factor=16), None, "remote_recipe_config")):
            with self.subTest(reason=reason), self.assertRaises(Refused) as exc:
                vet("klm", config, blobs, "text-generation", template, revision)
            self.assertEqual(exc.exception.reason, reason)

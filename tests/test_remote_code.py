"""Only reviewed model code and revision-specific raw-text references reach the writer."""
import hashlib
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from remote_code import KLM_BASE, RECIPES, Refused, vet


class RemoteCode(unittest.TestCase):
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
        self.assertEqual(base.recipes, ("int8",))
        for revision, template in ((source, ""), (source, "edited"), (source, {}), (source + "0", None)):
            with self.subTest(revision=revision, template=template), self.assertRaises(Refused) as exc:
                vet("klm", rc.requires, blobs, rc.pipeline_tag, template, revision)
            self.assertEqual(exc.exception.reason, "remote_recipe_template")
        with self.assertRaises(Refused) as exc:
            vet("klm", dict(rc.requires, yarn_factor=16), blobs, rc.pipeline_tag, None, source)
        self.assertEqual(exc.exception.reason, "remote_recipe_config")

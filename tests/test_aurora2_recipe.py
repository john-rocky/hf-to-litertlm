"""The three Aurora2 revisions select measured references with the right prompt format."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import remote_code
from verify_continuation import NEW_TOKENS, OPENINGS
from verify_quality import reference_answers, reference_score


class Aurora2Recipe(unittest.TestCase):
    def test_packed_template_presence(self):
        from aurora2_5_work.convert_aurora import pack
        from convert import packed_llm_metadata

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text("{}")
            graph = root / "graph.tflite"
            graph.write_bytes(b"graph")
            bundle = root / "model.litertlm"
            gen = {"bos_token_id": 0, "eos_token_id": [1, 0], "pad_token_id": 2}
            for template in ("", "{{ messages[0].content[0].text }}"):
                with self.subTest(template=template):
                    pack(root, graph, {}, 8, gen, template, root, bundle, add_start=True)
                    md = packed_llm_metadata(bundle)
                    self.assertEqual(md.HasField("jinja_prompt_template"), bool(template))
                    self.assertEqual(md.jinja_prompt_template, template)
                    self.assertEqual(list(md.start_token.token_ids.ids), [0])

    def test_measured_references(self):
        for source in (remote_code.AURORA2_BASE, remote_code.AURORA2_SFT, remote_code.AURORA2_QAT):
            with self.subTest(source=source):
                rc = remote_code.aurora2_recipe(source)
                path = ROOT / rc.reference[source]
                ref = json.loads(path.read_text())
                self.assertEqual(source, f"{ref['model']}@{ref['revision']}")
                self.assertEqual(ref["dtype"], "float32")
                if source == remote_code.AURORA2_SFT:
                    self.assertEqual(len(reference_answers(path)), 8)
                    self.assertEqual(reference_score(path)[0], 2)
                    self.assertIsNotNone(rc.template_sha256)
                else:
                    self.assertIsNone(rc.template_sha256)
                    self.assertEqual(ref["kind"], "continuation_reference")
                    self.assertEqual(ref["new_tokens"], NEW_TOKENS)
                    self.assertEqual([r["prompt"] for r in ref["prompts"]], list(OPENINGS))
                    remote_code.vet("aurora2", rc.requires, rc.code_blobs, "text-generation", None, source)

    def test_packed_code_and_raw_template_pins(self):
        source = remote_code.AURORA2_QAT
        rc = remote_code.aurora2_recipe(source)
        for blobs, template, revision, reason in [
            (remote_code.RECIPES["aurora2"].code_blobs, None, source, "remote_recipe_code_changed"),
            (rc.code_blobs, "changed", source, "remote_recipe_template"),
            (rc.code_blobs, None, source + "0", "remote_recipe_config"),
        ]:
            with self.subTest(reason=reason), self.assertRaises(remote_code.Refused) as error:
                remote_code.vet("aurora2", rc.requires, blobs, "text-generation", template, revision)
            self.assertEqual(error.exception.reason, reason)

    def test_base_continuations_require_the_measured_revision(self):
        source = remote_code.AURORA2_BASE
        rc = remote_code.aurora2_recipe(source)
        with self.assertRaises(remote_code.Refused) as error:
            remote_code.vet("aurora2", rc.requires, rc.code_blobs, "text-generation", None, source + "0")
        self.assertEqual(error.exception.reason, "remote_recipe_template")

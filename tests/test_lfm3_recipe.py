"""LFM3's Hub checks and local writer contract, without torch or a download."""
import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lfm3_work"))
import convert_lfm3 as writer
import remote_code as rc

BLOBS = {
    "configuration_lfm3.py": "a3cc0e726e8f4656f8468df5c8445f26e6dc8464",
    "modeling_lfm3.py": "0ccffc7ed179c2e3aaa19ab93bba735abb1d124d",
    "lfm3_conv.py": "a1b67afdb605452f5a99751862863d5460a1fa69",
}
MINICO = "Mincofficial/Minico-M2-1.7B@70895d0acd87348ee0e38bd2a60c431a633ed956"


class Lfm3Recipe(unittest.TestCase):
    def test_pins(self):
        entry = rc.RECIPES["lfm3"]
        self.assertEqual(ROOT / entry.script, Path(writer.__file__))
        self.assertEqual(entry.code_blobs, BLOBS)
        self.assertEqual(entry.recipes, ("int8",))
        self.assertEqual(entry.requires["auto_map"], {
            "AutoConfig": "configuration_lfm3.Lfm3Config",
            "AutoModel": "modeling_lfm3.Lfm3Model",
            "AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM",
        })
        self.assertEqual(entry.template_sha256, "9587f19b9e5a7bff8fb919556267f33fa886c7dce6818a68fe074175b616a094")
        self.assertEqual(rc.lfm3_recipe(MINICO).template_sha256,
                         "8f976fdf8391d24f124d6b40a90ad1ca51d8b16fd2cfc0c2750787fcbbb9b271")

    def setUp(self):
        # Stand-ins for the two source templates. Keep the actual blob and config checks.
        self.base = "base template"
        self.minico = "Reasoning effort: high"
        self.entry = replace(rc.RECIPES["lfm3"], template_sha256=hashlib.sha256(self.base.encode()).hexdigest())
        self.cfg = self.entry.requires

    def templates(self):
        return patch.dict(rc.RECIPES, lfm3=self.entry)

    def test_vet_requires_all_three_files(self):
        with self.templates():
            for source in (rc.LFM3_17B, "other/finetune@" + "a" * 40):
                self.assertIs(rc.vet("lfm3", self.cfg, BLOBS, "text-generation", self.base, source), self.entry)
            for name in BLOBS:
                for value in (None, "0" * 40, BLOBS[name][:8]):
                    files = BLOBS.copy()
                    if value is None:
                        del files[name]
                    else:
                        files[name] = value
                    with self.subTest(name=name, value=value), self.assertRaises(rc.Refused) as caught:
                        rc.vet("lfm3", self.cfg, files, "text-generation", self.base)
                    self.assertEqual(caught.exception.reason, "remote_recipe_code_changed")
                    self.assertIn(name, caught.exception.detail)

    def test_vet_rejects_other_architectures_and_templates(self):
        changed = dict(self.cfg["auto_map"], AutoModel="modeling_lfm3.Other")
        with self.templates():
            for updates, tag, template, reason in (
                ({"auto_map": changed}, "text-generation", self.base, "config"),
                ({"conv_L_cache": 3}, "text-generation", self.base, "config"),
                ({"rope_parameters": {}}, "text-generation", self.base, "config"),
                ({}, "image-text-to-text", self.base, "modality"),
                ({}, "text-generation", None, "template"),
                ({}, "text-generation", "edited", "template"),
            ):
                with self.subTest(updates=updates, tag=tag, template=template), self.assertRaises(rc.Refused) as caught:
                    rc.vet("lfm3", {**self.cfg, **updates}, BLOBS, tag, template)
                self.assertEqual(caught.exception.reason, "remote_recipe_" + reason)

    def test_minico_exception_is_revision_specific(self):
        digest = hashlib.sha256(self.minico.encode()).hexdigest()
        with self.templates(), patch.object(rc, "MINICO_TEMPLATE", digest):
            entry = rc.vet("lfm3", self.cfg, BLOBS, "text-generation", self.minico, MINICO)
            self.assertEqual(entry.template_sha256, digest)
            self.assertEqual(entry.recipes, ("int8",))
            for source, text in ((MINICO, self.base), (MINICO, "edited"), (MINICO[:-1] + "0", self.minico),
                                 (rc.LFM3_17B, self.minico), (MINICO.replace("Mincofficial", "other"), self.minico)):
                with self.subTest(source=source, text=text), self.assertRaises(rc.Refused) as caught:
                    rc.vet("lfm3", self.cfg, BLOBS, "text-generation", text, source)
                self.assertEqual(caught.exception.reason, "remote_recipe_template")

    def test_cli(self):
        for template, name, top_p, args in (
            (self.base, "LFM3-1.7B", 1.0, ["--source-id", rc.LFM3_17B]),
            (self.minico, "custom", 0.95, ["--name", "custom", "--recipe", "int8", "--source-id", MINICO]),
        ):
            with self.subTest(name=name), TemporaryDirectory() as folder:
                snap, out = Path(folder) / "snapshot", Path(folder) / "out"
                snap.mkdir()
                (snap / "config.json").write_text(json.dumps(self.cfg))
                (snap / "generation_config.json").write_text(json.dumps(
                    {"do_sample": True, "eos_token_id": [124900], **({"top_p": top_p} if name == "custom" else {})}))
                (snap / "chat_template.jinja").write_text(template)
                (snap / "model.safetensors").touch()
                (snap / "tokenizer.json").touch()
                (snap / "modeling_lfm3.py").write_text("raise AssertionError('executed snapshot code')")

                def export(**kw):
                    self.assertEqual(kw["model"], str(snap.resolve()))
                    self.assertEqual(kw["task"], "text_generation")
                    self.assertEqual(kw["quantization_recipe"], "dynamic_wi8_afp32")
                    self.assertEqual(kw["sampler_top_p"], top_p)
                    for key in ("trust_remote_code", "apply_gpu_composites", "use_short_conv_composite",
                                "use_rope_composite", "enable_gpu_dynamic_cache", "externalize_weights"):
                        self.assertIs(kw[key], False)
                    self.assertEqual(Path(kw["tokenizer_path_override"]), snap.resolve() / "tokenizer.json")
                    self.assertEqual(Path(kw["jinja_chat_template_override"]).read_text(), template)
                    (Path(kw["output_dir"]) / "model.litertlm").write_bytes(b"test")

                digest = hashlib.sha256(self.minico.encode()).hexdigest()
                with self.templates(), patch.object(rc, "MINICO_TEMPLATE", digest), \
                        patch.object(writer, "export_bundle", export), patch.object(writer, "check_pack", return_value={}), \
                        patch.object(writer, "verify_snapshot") as verified:
                    self.assertEqual(writer.main([str(snap), str(out), *args]), 0)
                self.assertEqual(verified.call_args.args[2], args[args.index("--source-id") + 1])
                bundle = out / f"{name}_int8.litertlm"
                self.assertEqual(bundle.read_bytes(), b"test")
                self.assertEqual(set(out.iterdir()), {bundle, out / "build.json"})
                build = json.loads((out / "build.json").read_text())
                self.assertEqual((build["bundle"], build["prefill"], build["cache"]), (str(bundle), [128], 4096))
                self.assertEqual(build["quantization"], "dynamic_wi8_afp32")

    def test_cli_refuses_other_recipes(self):
        for recipe in ("gpu", "int4"):
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
                writer.main(["snapshot", "out", "--recipe", recipe])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("invalid choice", err.getvalue())

    def test_local_changes_stop_before_export(self):
        with TemporaryDirectory() as folder, self.templates(), patch.object(writer, "export_bundle") as export:
            snap = Path(folder)
            out = snap / "out"
            for cfg, template, message in (
                (self.cfg, self.minico, "chat template"),
                (dict(self.cfg, conv_bias=True), self.base, "conv_bias"),
                (self.cfg, self.base, "safetensors"),
            ):
                (snap / "config.json").write_text(json.dumps(cfg))
                (snap / "chat_template.jinja").write_text(template)
                with self.subTest(message=message), redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    writer.main([str(snap), str(out), "--source-id", rc.LFM3_17B])
                self.assertIn(message, err.getvalue())
            export.assert_not_called()
            self.assertFalse(out.exists())

    def test_source_id_is_required(self):
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
            writer.main(["snapshot", "out"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--source-id", err.getvalue())

    def test_unverified_snapshot_stops_before_export(self):
        with TemporaryDirectory() as folder, self.templates(), patch.object(writer, "export_bundle") as export, \
                patch.object(writer, "verify_snapshot", side_effect=ValueError("model.safetensors differs")):
            snap = Path(folder)
            (snap / "config.json").write_text(json.dumps(self.cfg))
            (snap / "chat_template.jinja").write_text(self.base)
            (snap / "model.safetensors").touch()
            (snap / "tokenizer.json").touch()
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                writer.main([str(snap), str(snap / "out"), "--source-id", rc.LFM3_17B])
            self.assertIn("cannot verify snapshot", err.getvalue())
            export.assert_not_called()

    def test_vet_refuses_an_untied_finetune(self):
        with self.templates(), self.assertRaises(rc.Refused) as caught:
            rc.vet("lfm3", {**self.cfg, "tie_embedding": False}, BLOBS, "text-generation", self.base)
        self.assertEqual(caught.exception.reason, "remote_recipe_config")

    def test_convert_passes_the_source_id(self):
        text = (ROOT / "scripts/convert.py").read_text()
        line = next(ln for ln in text.splitlines() if '"olala", "aurora2", "minspark"' in ln)
        self.assertIn('"lfm3"', line)


if __name__ == "__main__":
    unittest.main()

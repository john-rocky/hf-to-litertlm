"""Olala's pinned recipe must reject a changed mixer, code blob or template."""
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import remote_code


class OlalaRecipe(unittest.TestCase):
    def test_gpu_cli_dispatches_to_olala_writer(self):
        import convert

        model = "OVHaiLLM/Olala-v1.0-mini-7A1B"
        revision = "8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7"
        entry = remote_code.RECIPES["olala"]
        fixtures = ROOT / "tests" / "fixtures" / "olala"
        config = (fixtures / "sft_config.json").read_text()
        template = (fixtures / "chat_template.jinja").read_text()
        files = {"config.json": config, "chat_template.jinja": template}
        info = SimpleNamespace(sha=revision, last_modified=datetime(2026, 12, 10, tzinfo=timezone.utc),
                               pipeline_tag="text-generation", siblings=[SimpleNamespace(rfilename="model.safetensors")])
        hub = ModuleType("huggingface_hub")
        hub.HfApi = Mock()
        hub.HfApi.return_value.model_info.return_value = info
        hub.HfApi.return_value.list_repo_tree.return_value = [
            SimpleNamespace(path=name, blob_id=blob) for name, blob in {**entry.code_blobs, **dict.fromkeys(files)}.items()
        ]
        hub_utils = ModuleType("huggingface_hub.utils")
        for error in ("GatedRepoError", "HfHubHTTPError", "RepositoryNotFoundError", "RevisionNotFoundError"):
            setattr(hub_utils, error, type(error, (Exception,), {}))

        class WriterCalled(Exception):
            pass

        with TemporaryDirectory() as directory:
            snapshot, out = (Path(directory) / name for name in ("snapshot", "out"))
            snapshot.mkdir()
            for name, contents in files.items():
                (snapshot / name).write_text(contents)
            hub.snapshot_download = Mock(return_value=str(snapshot))
            argv = ["convert.py", model, "--revision", revision, "--recipe", "gpu", "--out", str(out)]
            with (
                patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.utils": hub_utils}),
                patch.object(convert.hub_retry, "install"),
                patch.object(sys, "argv", argv),
                patch.object(convert, "hub_text", side_effect=lambda _model, name, _rev: files[name]),
                patch.object(convert, "native_model_type", return_value=False),
                patch.object(convert, "gemma4_config_compat"),
                patch.object(convert, "toolchain_info", return_value=dict.fromkeys(
                    ("id", "python", "pinned_env", "uv_lock_sha256"))),
                patch.object(convert.subprocess, "run", side_effect=WriterCalled) as run,
                self.assertRaises(WriterCalled),
            ):
                convert.main()
            cmd = run.call_args.args[0]
            stage = Path(cmd[3])
            self.assertEqual(stage.parent, out)
            self.assertFalse(stage.exists())
            self.assertEqual(cmd, [sys.executable, str(ROOT / "olala_work" / "convert_olala.py"),
                                   str(snapshot), str(stage), "--recipe", "gpu", "--name", model.split("/")[-1],
                                   "--source-id", f"{model}@{revision}"])

    def test_pin_and_refusals(self):
        entry = remote_code.RECIPES["olala"]
        self.assertTrue((ROOT / entry.script).is_file())
        self.assertEqual(entry.recipes, ("int8", "int4", "gpu"))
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

    def test_sft_uses_the_original_chat_recipe(self):
        source = "OVHaiLLM/Olala-v1.0-mini-7A1B-SFT@fb9aae9a8995dee0c99cd34fb6530998e4e6ba91"
        # Files and Git blob IDs from this Apache-2.0 snapshot.
        fixtures = ROOT / "tests" / "fixtures" / "olala"
        config = json.loads((fixtures / "sft_config.json").read_text())
        template = (fixtures / "chat_template.jinja").read_text()
        blobs = {"configuration_olala.py": "72d459b83032b576ce92af0f861b758aaf3fea13",
                 "modeling_olala.py": "32ec457d67dcb35a5445117d766edd6e7d07a0cc"}
        recipe = remote_code.vet("olala", config, blobs, "text-generation", template, source)
        self.assertEqual(recipe.template_sha256, remote_code.RECIPES["olala"].template_sha256)

    def test_base_template_and_continuations_belong_to_one_revision(self):
        entry = remote_code.RECIPES["olala"]
        source = "OVHaiLLM/Olala-v1.0-mini-7A1B-base@7b631f39cd160dfe396c68a8564fef178e215c86"
        fixtures = ROOT / "tests" / "fixtures" / "olala"
        template = (fixtures / "base_chat_template.jinja").read_text()
        recipe = remote_code.vet("olala", entry.requires, entry.code_blobs, "text-generation", template, source)
        ref = json.loads((ROOT / recipe.reference[source]).read_text())
        self.assertEqual((ref["kind"], ref["source"], len(ref["prompts"])), ("continuation_reference", source, 8))
        for other_source, other_template in ((source + "0", template), (source, None),
                                             (source, (fixtures / "chat_template.jinja").read_text())):
            with self.subTest(other_source=other_source), self.assertRaises(remote_code.Refused) as caught:
                remote_code.vet("olala", entry.requires, entry.code_blobs, "text-generation",
                                other_template, other_source)
            self.assertEqual(caught.exception.reason, "remote_recipe_template")

    def test_summarise_pins_its_configuration_and_template_together(self):
        entry = remote_code.RECIPES["olala"]
        source = "OVHaiLLM/Olala-v1.0-summarise@a79a38a895fbbdf853535ad08cb516b174ebb48a"
        fixtures = ROOT / "tests" / "fixtures" / "olala"
        template = (fixtures / "summarise_chat_template.jinja").read_text()
        blobs = dict(entry.code_blobs, **{"configuration_olala.py": "6f356e43f29c7fb3bb237bb03e707d3e78d1fe21"})
        recipe = remote_code.vet("olala", entry.requires, blobs, "text-generation", template, source)
        self.assertEqual(recipe.template_sha256, "6c51ff5a4b38aac80d1bad398a4b02854d5577ccf46b1417d8f9b7f85b481023")
        for revision, files, text, reason in (
                (source, entry.code_blobs, template, "remote_recipe_code_changed"),
                (source + "0", blobs, template, "remote_recipe_code_changed"),
                (source, blobs, (fixtures / "chat_template.jinja").read_text(), "remote_recipe_template")):
            with self.subTest(revision=revision, reason=reason), self.assertRaises(remote_code.Refused) as caught:
                remote_code.vet("olala", entry.requires, files, "text-generation", text, revision)
            self.assertEqual(caught.exception.reason, reason)

    def test_translate_checks_both_files_and_packs_the_default(self):
        source = "OVHaiLLM/Olala-v1.0-translate@78c5e866588ecfc0a37cb8837550c11caf458ea1"
        fixtures = ROOT / "tests" / "fixtures" / "olala"
        default = (fixtures / "summarise_chat_template.jinja").read_text()
        named = (fixtures / "translation_prefix.jinja").read_text() + default
        name = "additional_chat_templates/translation.jinja"
        files = {"chat_template.jinja": default, name: named}
        selected = remote_code.author_template(files, files.get, source)
        self.assertEqual(selected, default)
        entry = remote_code.RECIPES["olala"]
        blobs = dict(entry.code_blobs, **{"configuration_olala.py": "6f356e43f29c7fb3bb237bb03e707d3e78d1fe21"})
        recipe = remote_code.vet("olala", entry.requires, blobs, "text-generation", selected, source)
        self.assertEqual(recipe.template_sha256, "6c51ff5a4b38aac80d1bad398a4b02854d5577ccf46b1417d8f9b7f85b481023")
        for revision, changed in (
                (source + "0", files), (source, {"chat_template.jinja": default}), (source, {name: named}),
                (source, {**files, name: named + " "}), (source, {**files, name: None}),
                (source, {**files, "additional_chat_templates/extra.jinja": "extra"})):
            with self.subTest(revision=revision, names=changed.keys()), self.assertRaises(remote_code.Refused) as caught:
                remote_code.author_template(changed, changed.get, revision)
            self.assertEqual(caught.exception.reason, "remote_recipe_template")

    def test_translate_runtime_default_matches_the_authors_disabled_setting(self):
        from olala_work.convert_olala import prove_translate_template
        from chat_template_dual import cases, reference_render, runtime_render, sha

        author = (ROOT / "tests/fixtures/olala/summarise_chat_template.jinja").read_text()
        proof, packed = prove_translate_template(author, tokenizer=None)
        self.assertTrue(proof["pass"], proof["reason"])
        self.assertEqual(proof["original_sha256"], sha(author))
        self.assertEqual(proof["default_arguments"], {"reasoning_effort": "disabled"})
        for name, turns, extra in cases(author):
            for overrides in ({}, {"reasoning_effort": "high"}):
                options = {**extra, **proof["default_arguments"], **overrides}
                expected = reference_render(author, turns, "string", options)
                actual = runtime_render(packed, turns, "parts", {**extra, **overrides})
                with self.subTest(name=name, overrides=overrides):
                    self.assertTrue(expected["ok"] and actual["ok"])
                    self.assertEqual(actual["text"], expected["text"])

    def test_translate_stops_only_at_a_complete_turn(self):
        from tempfile import TemporaryDirectory
        from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
        from olala_work.convert_olala import pack

        with TemporaryDirectory() as work:
            tmp = Path(work)
            (tmp / "generation_config.json").write_text('{"eos_token_id": 151645, "pad_token_id": 151643}')
            (tmp / "tokenizer.json").write_text("{}")
            graph = tmp / "graph.tflite"
            graph.write_bytes(b"fixture")
            pack(tmp, graph, {}, 2048, "template", tmp, tmp / "model.litertlm",
                 olala_chat=True, tokenizer_eos=151645, turn_end_ids=(151647, 151645))
            metadata = LlmMetadata.FromString((tmp / "llm.pb").read_bytes())
        self.assertEqual([list(stop.token_ids.ids) for stop in metadata.stop_tokens], [[151645], [151647, 151645]])
        self.assertEqual([c.channel_name for c in metadata.channels], ["thought", "final_header"])

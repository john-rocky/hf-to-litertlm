"""Automatic Qwen3.5 task selection, including explicit text builds."""
import datetime
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import vlm_route


class VlmRoute(unittest.TestCase):
    def test_image_config_candidates(self):
        for family, vision, expected in [
            ("qwen3_5", {"depth": 12}, True),
            ("qwen3_5", {}, False),
            ("qwen3_5_text", None, False),
            ("other", {"depth": 12}, False),
        ]:
            with self.subTest(family=family, vision=vision):
                self.assertEqual(vlm_route.supports({"model_type": family, "vision_config": vision}), expected)

    def test_unflagged_command_refuses_weight_only_before_fetch(self):
        revision = "a" * 40
        info = SimpleNamespace(sha=revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename="model.safetensors")], gated=False,
                               pipeline_tag="image-text-to-text")
        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", "test/qwen", "--revision", revision, "--recipe", "int8-wo", "--out", out]
            cfg = {"model_type": "qwen3_5", "vision_config": {"depth": 12}}
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", return_value=json.dumps(cfg)) as metadata, \
                    patch("huggingface_hub.HfApi.parse_safetensors_file_metadata",
                          return_value=SimpleNamespace(tensors={"model.visual.pos_embed.weight": None})), \
                    patch.object(convert, "download_source") as download, self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, 2)
            metadata.assert_called_once_with("test/qwen", "config.json", revision)
            download.assert_not_called()
            report = json.loads((Path(out) / "convert_report.json").read_text())
            self.assertEqual(report["refusal"]["reason"], "vlm_recipe")


class PinnedWeightDispatch(unittest.TestCase):
    revision = "a" * 40
    shard = "model-00001-of-00001.safetensors"
    index = "model.safetensors.index.json"
    text_key = "model.language_model.embed_tokens.weight"
    image_key = "model.visual.patch_embed.proj.weight"

    def entry(self, files, metadata, *, options=(), header=None, image=False, code=0):
        info = SimpleNamespace(sha=self.revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename=name) for name in files], gated=False)
        cfg = {"model_type": "qwen3_5", "vision_config": {"depth": 12}}
        documents = {"config.json": cfg, **metadata}

        def read(repo, filename, revision):
            self.assertEqual((repo, revision), ("test/qwen", self.revision))
            return json.dumps(documents[filename])

        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", "test/qwen", "--revision", "moving-branch", "--out", out, "--check", *options]
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", side_effect=read) as read_file, \
                    patch("huggingface_hub.HfApi.parse_safetensors_file_metadata",
                          return_value=SimpleNamespace(tensors=header)) as read_header, \
                    patch.object(convert, "download_source") as download, \
                    patch.object(vlm_route, "run", return_value=0) as image_run, self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, code)
            self.assertEqual(image_run.called, image)
            self.assertEqual([c.args[1] for c in read_file.call_args_list], list(documents))
            if header is None:
                read_header.assert_not_called()
            else:
                read_header.assert_called_once_with("test/qwen", "model.safetensors", revision=self.revision)
            download.assert_not_called()
            return json.loads((Path(out) / "convert_report.json").read_text())

    def indexed(self, keys, **kwargs):
        return self.entry([self.index, self.shard], {self.index: {"weight_map": dict.fromkeys(keys, self.shard)}},
                          **kwargs)

    def test_auto_index_with_vision_selects_image(self):
        self.indexed([self.text_key, self.image_key], image=True)

    def test_auto_index_without_vision_reports_text(self):
        report = self.indexed([self.text_key, "model.language_model.visualization.weight"])
        self.assertEqual(report["status"], "accepted")
        self.assertIn("no vision tensors", report["decisions"]["task_reason"])
        self.assertEqual(report["decisions"]["task"], "text")

    def test_forced_vlm_without_vision_refuses(self):
        report = self.indexed([self.text_key], options=["--task", "vlm"], code=2)
        self.assertIn("no vision tensors", report["refusal"]["detail"])

    def test_invalid_index_stops_before_dispatch(self):
        report = self.entry([self.index, self.shard], {self.index: {}}, code=2)
        self.assertIn("weight_map", report["failure"]["line"])

    def test_single_file_header_decides_route(self):
        for keys, image in [([self.text_key, self.image_key], True), ([self.text_key], False)]:
            with self.subTest(image=image):
                self.entry(["model.safetensors"], {}, header=dict.fromkeys(keys), image=image)

    def test_forced_text_skips_weight_inspection(self):
        report = self.entry([self.index, self.shard], {}, options=["--task", "text"])
        self.assertEqual(report["status"], "accepted")

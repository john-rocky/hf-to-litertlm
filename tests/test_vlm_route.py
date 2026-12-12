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
    def test_dispatch(self):
        for task, family, vision, expected in [
            (None, "qwen3_5", {"depth": 12}, True),
            ("text", "qwen3_5", {"depth": 12}, False),
            (None, "qwen3_5", {}, False),
            (None, "qwen3_5_text", None, False),
            (None, "other", {"depth": 12}, False),
            ("asr", "qwen3_5", {"depth": 12}, False),
            ("vlm", "other", None, True),  # forwarded for an explicit architecture refusal
        ]:
            with self.subTest(task=task, family=family, vision=vision):
                cfg = {"model_type": family, "vision_config": vision}
                self.assertEqual(vlm_route.wants_vlm(SimpleNamespace(task=task), cfg), expected)

    def test_unflagged_command_refuses_weight_only_before_fetch(self):
        revision = "a" * 40
        info = SimpleNamespace(sha=revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[], gated=False, pipeline_tag="image-text-to-text")
        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", "test/qwen", "--revision", revision, "--recipe", "int8-wo", "--out", out]
            cfg = {"model_type": "qwen3_5", "vision_config": {"depth": 12}}
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", return_value=json.dumps(cfg)) as metadata, \
                    patch.object(convert, "download_source") as download, self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, 2)
            metadata.assert_called_once_with("test/qwen", "config.json", revision)
            download.assert_not_called()
            report = json.loads((Path(out) / "convert_report.json").read_text())
            self.assertEqual(report["refusal"]["reason"], "vlm_recipe")

"""The two Hunyuan config formats must export the same rotary tables as transformers."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import (
    HunYuanDenseV1Config,
    HunYuanDenseV1RotaryEmbedding,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert


class StaticAlphaRope(unittest.TestCase):
    length = convert.EXPORT_DEFAULTS["cache_length"]
    base = dict(model_type="hunyuan_v1_dense", head_dim=128, max_position_embeddings=length)

    def test_exported_tables_match_in_both_config_formats(self):
        formats = [
            dict(rope_theta=12345.0, rope_scaling={"type": "dynamic", "alpha": 1000.0, "factor": 1.0}),
            dict(rope_parameters={"rope_type": "dynamic", "alpha": 1000.0, "rope_theta": 12345.0, "factor": 1.0}),
        ]
        x = torch.zeros(1)
        positions = torch.arange(self.length).unsqueeze(0)
        for fields in formats:
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = {**self.base, **fields}
                (root / "config.json").write_text(json.dumps(cfg))
                report = {"decisions": {}}
                with patch("huggingface_hub.snapshot_download", return_value=tmp):
                    dest = convert.normalize_static_alpha_rope(report, "org/model", cfg, root, "revision")
                source = HunYuanDenseV1RotaryEmbedding(HunYuanDenseV1Config.from_pretrained(root))
                static = HunYuanDenseV1RotaryEmbedding(HunYuanDenseV1Config.from_pretrained(dest))
                self.assertEqual(source.rope_type, "dynamic")
                self.assertEqual(static.rope_type, "default")
                # Trace with a short prefill, then run at the last positions the bundle can use.
                exported = torch.export.export(static, (x, positions[:, :4])).module()
                for actual, expected in zip(exported(x, positions[:, -4:]), source(x, positions[:, -4:]), strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for actual, expected in zip(static(x, positions), source(x, positions), strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_only_matching_configs_select_the_bake(self):
        cfg = {**self.base, "rope_parameters": {"rope_type": "dynamic", "alpha": 1000, "rope_theta": 10000}}
        for fields, selected in [
            ({}, True),
            ({"model_type": "llama"}, False),
            ({"rope_parameters": {"rope_type": "llama3", "alpha": 1000}}, False),
            ({"rope_parameters": {"rope_type": "dynamic", "factor": 2}}, False),
            ({"max_position_embeddings": self.length - 1}, False),
        ]:
            with self.subTest(fields=fields), patch("huggingface_hub.snapshot_download") as download:
                report = {"decisions": {}}
                convert.normalize_static_alpha_rope(report, "org/model", {**cfg, **fields}, None, check=True)
                self.assertEqual("rope_normalization" in report["decisions"], selected)
                download.assert_not_called()

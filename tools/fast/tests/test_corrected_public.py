"""Public settings and range-compressed checkpoint headers, checked by digest."""
import json
from pathlib import Path
from unittest.mock import patch

from fast import check_checkpoint, read_hf
from fast.errors import Refused
from fast.hf_config import to_config
from tests.corrected_model import CLASSES, checkpoint
from tests.test_latent_public import manifest
from tests.test_original import Folder


class Public(Folder):
    def test_headers(self):
        for kind in CLASSES:
            spec = json.loads(Path(__file__).with_name(kind + "_headers.json").read_text())
            c, raw = spec["settings"], manifest(spec)
            (self.folder / "config.json").write_text(json.dumps(c))
            with patch.object(read_hf, "read_tensors", return_value=raw):
                model = read_hf.read_model(self.folder, 4096)
                checked = check_checkpoint.original(self.folder, 4096)
            self.assertEqual(model.config.as_dict(), checked.config.as_dict())
            for key in ("weights", "vectors"):
                def shapes(obj):
                    return {k: v.shape for k, v in getattr(obj, key).items()}
                self.assertEqual(shapes(model), shapes(checked))
            for key in ("unknown_calculation", "scoring_func"):
                for read in (to_config, check_checkpoint.dimensions):
                    with self.assertRaisesRegex(Refused, key):
                        read(c | {key: "softmax"}, 256)

    def test_glm_defaults_and_inference(self):
        c, _ = checkpoint(self.folder, "glm4_moe", use_qk_norm=True)
        for key in ("head_dim", "partial_rotary_factor"):
            del c[key]
        (self.folder / "config.json").write_text(json.dumps(c))
        config = read_hf.read_settings(self.folder, 128)[2]
        self.assertEqual((config.head_dim, config.turned, config.qk_norm), (16, 8, "before"))
        for read in (read_hf.read_model, check_checkpoint.original):
            with self.assertRaisesRegex(Refused, "head_dim 16.*32"):
                read(self.folder, 128)
        for read in (to_config, check_checkpoint.dimensions):
            for key in ("n_group", "topk_group"):
                with self.assertRaisesRegex(Refused, key):
                    read(c | {key: 2}, 256)
            with self.assertRaisesRegex(Refused, "head_dim"):
                read(dict(model_type="glm4_moe", architectures=[CLASSES["glm4_moe"]]), 256)

    def test_solar_defaults(self):
        c = dict(model_type="solar_open", architectures=[CLASSES["solar_open"]])
        for read in (to_config, check_checkpoint.dimensions):
            base = read(c, 256)
            self.assertEqual((base.head_dim, base.theta, base.shared_width), (128, 1e6, 1280))
            self.assertEqual(base.expert_layers, tuple(range(48)))
            self.assertEqual(base, read(c | dict(intermediate_size=None, first_k_dense_replace=3), 256))

    def test_dots_schedule_and_nulls(self):
        c = dict(model_type="dots1", architectures=[CLASSES["dots1"]], num_hidden_layers=4,
                 n_shared_experts=2, n_routed_experts=12, num_experts_per_tok=3, num_key_value_heads=None,
                 first_k_dense_replace=1, max_window_layers=2, sliding_window=7)
        for read in (to_config, check_checkpoint.dimensions):
            base = read(c, 128)
            self.assertEqual((base.kv_heads, base.qk_norm, base.shared_width), (32, "before", 2816))
            self.assertEqual(base.window_layers, (2, 3))
            self.assertFalse(base.mixture.direct)
            self.assertEqual(base.mixture.total, 0)
            self.assertEqual(read(c | dict(use_sliding_window=False), 128).window_layers, (2, 3))
            for changes in (dict(sliding_window=None), dict(max_window_layers=4)):
                self.assertFalse(read(c | changes, 128).window_layers)
            schedule = ["sliding_attention", "full_attention"] * 2
            self.assertEqual(read(c | dict(layer_types=schedule), 128).window_layers, (0, 2))
            with self.assertRaisesRegex(Refused, "attention_bias"):
                read(c | dict(attention_bias=True), 128)

    def test_minimax_defaults(self):
        c = dict(model_type="minimax_m2", architectures=[CLASSES["minimax_m2"]])
        for read in (to_config, check_checkpoint.dimensions):
            base = read(c, 256)
            self.assertEqual((base.qk_norm, base.theta, base.head_dim, base.turned), ("whole", 5e6, 128, 0))
            self.assertEqual((base.mixture.experts, base.mixture.width, base.shared_layers), (256, 1536, ()))
            self.assertEqual(read(c | dict(rotary_dim=64), 256).turned, 64)
            for key, value in dict(rotary_dim=17, use_routing_bias=False, qk_norm_type="per_head").items():
                with self.assertRaisesRegex(Refused, key):
                    read(c | {key: value}, 256)

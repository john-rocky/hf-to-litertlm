"""Read Laguna settings and correction shapes from small checkpoints."""
import json
from unittest.mock import patch

from fast import check_checkpoint, check_rounding, hf_config, read_hf
from fast.errors import Refused
from tests.laguna_model import checkpoint
from tests.test_laguna import public
from tests.test_original import Folder


class Laguna(Folder):
    def test_reader(self):
        original, _ = checkpoint(self.folder)
        for key, value in dict(norm_topk_prob=False, moe_routed_scaling_factor=1., mlp_layer_types=["dense"] * 5,
                               gating="foo", gating_types=[], decoder_sparse_step=2, is_causal=False,
                               moe_apply_router_weight_on_input=True, moe_router_logit_softcapping=1.).items():
            (self.folder / "config.json").write_text(json.dumps(original | {key: value}))
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                check_rounding._original(self.folder)
        (self.folder / "config.json").write_text(json.dumps(original))
        with patch.object(read_hf, "read_model", side_effect=AssertionError):
            self.assertEqual(check_checkpoint.original(self.folder, 128).config, hf_config.to_config(original, 128))

    def test_shape(self):
        def alter(c, w):
            key = "model.layers.1.mlp.experts.e_score_correction_bias"
            w[key] = w[key][None, :]
        checkpoint(self.folder, alter=alter)
        with self.assertRaisesRegex(Refused, "e_score_correction_bias"):
            check_rounding._original(self.folder)

    def test_descriptions(self):
        for name in ("S-2.1", "XS-2.1"):
            c = public(name)
            self.assertEqual(hf_config.to_config(c, 4096), check_checkpoint.dimensions(c, 4096))

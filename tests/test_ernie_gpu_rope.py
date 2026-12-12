"""The ERNIE GPU rewrite must preserve the checkpoint's adjacent-pair RoPE."""
import sys
import unittest
from pathlib import Path

import torch
from transformers.models.ernie4_5 import modeling_ernie4_5 as ernie

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gpu_recipe import gpu_rotary_embedding


class ErnieGpuRoPE(unittest.TestCase):
    def test_decode_and_prefill_match_transformers(self):
        upstream = ernie.apply_rotary_pos_emb
        with gpu_rotary_embedding({"model_type": "qwen3"}):
            self.assertIs(ernie.apply_rotary_pos_emb, upstream)
        with gpu_rotary_embedding({"model_type": "ernie4_5"}):
            gen = torch.Generator().manual_seed(7)
            for length in (1, 5):
                cos, sin = torch.randn(2, 2, length, 8, generator=gen).unbind()
                for dtype in (torch.float32, torch.float16, torch.bfloat16):
                    q, k = [torch.randn(2, length, h, 8, generator=gen).transpose(1, 2).to(dtype)
                            for h in (4, 2)]
                    expected = upstream(q, k, cos, sin)
                    actual = ernie.apply_rotary_pos_emb(q, k, cos, sin)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertIs(ernie.apply_rotary_pos_emb, upstream)

    def test_partial_rotary_tables_are_refused(self):
        config = ernie.Ernie4_5Config(
            hidden_size=16, num_attention_heads=2, head_dim=8,
            rope_parameters={"rope_type": "linear", "factor": 2.0, "partial_rotary_factor": 0.25},
        )
        q = torch.zeros(1, 2, 1, 8)
        k = torch.zeros(1, 1, 1, 8)
        cos, sin = ernie.Ernie4_5RotaryEmbedding(config)(q, torch.tensor([[1]]))
        self.assertEqual(cos.shape[-1], 2)
        with self.assertRaises(RuntimeError):
            ernie.apply_rotary_pos_emb(q, k, cos, sin)
        with gpu_rotary_embedding(config.to_dict()):
            with self.assertRaisesRegex(ValueError, r"head_dim=8.*cos=2.*sin=2.*linear.*0\.25"):
                ernie.apply_rotary_pos_emb(q, k, cos, sin)

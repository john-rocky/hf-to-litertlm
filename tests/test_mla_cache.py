"""Materialized MLA keys and values retain their own widths across graph inputs."""
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from litert_torch.generative.export_hf.core import cache
from torch.utils import _pytree
from transformers import AttentionInterface

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert


class StockMLACache(unittest.TestCase):
    config = dict(kv_lora_rank=3, qk_rope_head_dim=2, qk_nope_head_dim=4, v_head_dim=4,
                  num_attention_heads=3, num_key_value_heads=1, head_dim=2, num_hidden_layers=1)

    def test_prefill_then_decode(self):
        for k_axis, v_axis in [(2, 3), (3, 2)]:
            with self.subTest(k_axis=k_axis), convert.stock_mla_cache({"text_config": self.config}):
                options = cache.ExportableModuleConfig(model="test", cache_length=5, batch_size=2, k_ts_idx=k_axis, v_ts_idx=v_axis)
                kv = cache.LiteRTLMCache.create_from_config(SimpleNamespace(**self.config), options, batch_size=2)
                keys = torch.arange(2 * 3 * 5 * 6).reshape(2, 3, 5, 6).float()
                values = keys[..., :4] + 1
                for start, end in [(0, 4), (4, 5)]:
                    tensors, spec = _pytree.tree_flatten(kv)
                    kv = _pytree.tree_unflatten(tensors, spec)
                    kv.set_cache_runtime_args({"cache_position": torch.arange(start, end, dtype=torch.int32)})
                    k, v = kv.update(keys[:, :, start:end], values[:, :, start:end], 0)
                    for actual, expected, axis in [(k, keys, k_axis), (v, values, v_axis)]:
                        standard = actual.transpose(2, axis)
                        self.assertEqual(standard.shape, (1, 6, 5, expected.size(-1)))
                        torch.testing.assert_close(standard[0, :, :end], expected.flatten(0, 1)[:, :end])

    def test_attention_preserves_token_and_head_order(self):
        q = torch.randn(2, 3, 4, 6)
        k = torch.randn(2, 3, 5, 6)
        v = torch.randn(2, 3, 5, 4)
        mask = torch.zeros(1, 1, 4, 5)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        with convert.stock_mla_cache(self.config):
            attention = AttentionInterface()["lrt_transposed_attention"]
            out, _ = attention(None, q, k.reshape(1, 6, 5, 6), v.reshape(1, 6, 5, 4).transpose(2, 3),
                               mask, k_ts_idx=2, v_ts_idx=3)
        torch.testing.assert_close(out, expected.transpose(1, 2))

    def test_v2_real_rotary_matches_complex(self):
        from transformers.models.deepseek_v2 import modeling_deepseek_v2 as v2

        cfg = dict(self.config, model_type="deepseek_v2", qk_rope_head_dim=8, hidden_size=24)
        rotary = v2.DeepseekV2RotaryEmbedding(v2.DeepseekV2Config(**cfg))
        rotary.attention_scaling = 1.25
        positions = torch.tensor([[0, 3, 127], [5, 23, 4095]])
        for dtype in (torch.float32, torch.bfloat16):
            q = torch.randn(2, 3, 3, 8, dtype=dtype)
            k = torch.randn(2, 1, 3, 8, dtype=dtype)
            expected = v2.apply_rotary_emb(q, k, rotary(q, positions))
            with self.subTest(dtype=dtype), convert.stock_mla_cache(cfg):
                actual = v2.apply_rotary_emb(q, k, rotary(q, positions))
                torch.testing.assert_close(actual, expected)

    def test_partial_configs_keep_stock_cache(self):
        options = cache.ExportableModuleConfig(model="test", cache_length=5)
        stock_update = cache.LiteRTLMCacheLayer.update
        for missing in ("kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"):
            cfg = {**self.config, missing: None}
            with self.subTest(missing=missing), convert.stock_mla_cache(cfg):
                kv = cache.LiteRTLMCache.create_from_config(SimpleNamespace(**cfg), options)
                self.assertIs(cache.LiteRTLMCacheLayer.update, stock_update)
                self.assertEqual(kv.layers[0].keys.shape, (1, 1, 5, 2))
                self.assertEqual(kv.layers[0].values.shape, (1, 1, 2, 5))

    @torch.no_grad()
    def test_v2_full_forward_logits(self):
        from transformers import DeepseekV2Config, DeepseekV2ForCausalLM

        config = DeepseekV2Config(
            vocab_size=1024, hidden_size=128, intermediate_size=256, moe_intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=512,
            q_lora_rank=384, qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128,
            first_k_dense_replace=2, n_routed_experts=4, max_position_embeddings=512,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = DeepseekV2ForCausalLM(config).float().eval()
            tokens = torch.randint(config.vocab_size, (2, 8))
        expected = model(tokens).logits
        with convert.stock_mla_cache(config.to_dict()):
            actual = model(tokens).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_context_restores_patched_symbols(self):
        from transformers.models.deepseek_v2 import modeling_deepseek_v2 as v2

        from litert_torch.generative.export_hf.core import attention  # registers lrt_transposed_attention

        layer = cache.LiteRTLMCacheLayer

        def symbols():
            return (vars(layer)["_infer_cache_shape_from_config"], layer.update,
                    AttentionInterface()["lrt_transposed_attention"],
                    v2.DeepseekV2RotaryEmbedding.forward, v2.apply_rotary_emb)

        original = symbols()
        for raise_inside in (False, True):
            with self.subTest(raise_inside=raise_inside):
                expected = self.assertRaisesRegex(RuntimeError, "interrupted export") if raise_inside else nullcontext()
                with expected:
                    with convert.stock_mla_cache(dict(self.config, model_type="deepseek_v2")):
                        for active, before in zip(symbols(), original):
                            self.assertIsNot(active, before)
                        if raise_inside:
                            raise RuntimeError("interrupted export")

                for restored, before in zip(symbols(), original):
                    self.assertIs(restored, before)

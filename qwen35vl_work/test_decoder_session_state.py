"""Run with the VLM route's patched litert-torch checkout on PYTHONPATH."""
import unittest

import torch
from litert_torch.generative.export_hf.core.cache import LiteRTLMCache
from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
from litert_torch.generative.export_hf.model_ext.qwen3_5.patch import qwen3_5_litert_patch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


class DecoderSessionState(unittest.TestCase):
    @torch.no_grad()
    def test_reused_prefill_and_continuation(self):
        config = qwen.Qwen3_5TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            layer_types=["linear_attention"] * 2, linear_num_key_heads=2,
            linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
        )
        with torch.random.fork_rng(devices=[]), qwen3_5_litert_patch():
            torch.manual_seed(123)
            model = qwen.Qwen3_5TextModel(config).eval()
            inputs = torch.randn(1, 6, config.hidden_size)
        options = ExportableModuleConfig(model="test", cache_length=16)

        def cache():
            return LiteRTLMCache.create_from_config(config, options)

        def forward(kv, embeddings, positions):
            return model(inputs_embeds=embeddings, position_ids=positions[None],
                         past_key_values=kv, attention_mask={"linear_attention": None}).last_hidden_state

        clean = cache()
        expected = forward(clean, inputs, torch.arange(6))
        for first_length in (1, 3):
            with self.subTest(first_length=first_length):
                reused = cache()
                for layer in reused.layers:
                    layer.conv_states[0].fill_(7)
                    layer.recurrent_states[0].fill_(-3)
                for start, end in ((0, first_length), (first_length, 5), (5, 6)):
                    x = inputs[:, start:end]
                    pos = torch.arange(start, end)
                    if start == first_length:  # Nonzero start, zero-filled tail.
                        x = torch.cat((x, torch.ones_like(inputs[:, :2])), dim=1)
                        pos = torch.cat((pos, torch.zeros(2, dtype=pos.dtype)))
                    actual = forward(reused, x, pos)
                    torch.testing.assert_close(actual[:, :end-start], expected[:, start:end])
                for layer, reference in zip(reused.layers, clean.layers, strict=True):
                    torch.testing.assert_close(layer.conv_states[0], reference.conv_states[0])
                    torch.testing.assert_close(layer.recurrent_states[0], reference.recurrent_states[0])


if __name__ == "__main__":
    unittest.main()

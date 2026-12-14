"""Exercise the token-input prefill and decode used by convert.py --task text."""
import copy
from pathlib import Path
import sys
import unittest

import torch
from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
from litert_torch.generative.export_hf.model_ext.qwen3_5 import exportable_module as qwen
from transformers import AutoModelForCausalLM, Qwen3_5TextConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert import stock_qwen35_session_state


class TextDecoderSessionState(unittest.TestCase):
    @torch.no_grad()
    def test_position_zero_and_continuations(self):
        config = Qwen3_5TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            layer_types=["linear_attention"] * 2, linear_num_key_heads=2,
            linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
            pad_token_id=0,
        )
        opts = ExportableModuleConfig(model="test", cache_length=16, prefill_lengths=[4])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            model = AutoModelForCausalLM.from_config(config).eval()
            prefill = qwen.LiteRTExportableModuleForQwen3_5Prefill(model, opts)
            decode = qwen.LiteRTExportableModuleForQwen3_5Generate(model, opts)

        for positions in ([0, 1, 2, 3], [0, 1, 0, 0], [4, 5, 0, 0], [0], [6]):
            with self.subTest(positions=positions):
                module, signature = (decode, "decode") if len(positions) == 1 else (prefill, "prefill_4")
                sample = module.get_sample_inputs(config)[signature][0]
                sample["input_pos"] = torch.tensor(positions, dtype=torch.int32)
                sample["tokens"] = torch.tensor([[7 if i == 0 or p else 0 for i, p in enumerate(positions)]],
                                                dtype=torch.int32)
                reused = copy.deepcopy(sample)
                for layer in reused["kv_cache"].layers:
                    layer.conv_states.fill_(7)
                    layer.recurrent_states.fill_(-3)
                # Stock arithmetic on a clean cache at zero, or the same incoming
                # state at nonzero positions, gives the reference for each call.
                reference = module(**(sample if positions[0] == 0 else copy.deepcopy(reused)))
                with stock_qwen35_session_state({"model_type": "qwen3_5"}):
                    actual = module(**reused)
                if signature == "decode":
                    torch.testing.assert_close(actual["logits"], reference["logits"])
                for got, want in zip(actual["kv_cache"].layers, reference["kv_cache"].layers, strict=True):
                    torch.testing.assert_close(got.conv_states, want.conv_states)
                    torch.testing.assert_close(got.recurrent_states, want.recurrent_states)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""scripts/convert.py uniform_sliding_window / install_uniform_sliding: only a model whose every layer slides, as
transformers loads its config (Phi-3), gets the causal mask and a context cut to the window. Gemma 3 (layer_types
filled from sliding_window_pattern), Qwen2 (use_sliding_window false clears the window), Mistral (litert-torch masks
it) and a config that needs remote code are left alone. Needs the conversion environment (transformers,
litert_torch).

    python3 scripts/test_uniform_sliding.py
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("convert", HERE / "convert.py")
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)

SMALL = {"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 4,
         "num_hidden_layers": 6, "vocab_size": 128}
CONFIGS = {
    "phi3": {"model_type": "phi3", "architectures": ["Phi3ForCausalLM"], "sliding_window": 2047,
             "max_position_embeddings": 4096, "original_max_position_embeddings": 4096},
    "gemma3_text": {"model_type": "gemma3_text", "architectures": ["Gemma3ForCausalLM"], "sliding_window": 512,
                    "sliding_window_pattern": 6, "head_dim": 16},
    "qwen2": {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"], "sliding_window": 4096,
              "use_sliding_window": False},
    "mistral": {"model_type": "mistral", "architectures": ["MistralForCausalLM"], "sliding_window": 4096},
    "remote": {"model_type": "no_such_family", "architectures": ["NoSuchForCausalLM"], "sliding_window": 1024,
               "auto_map": {"AutoConfig": "configuration_x.XConfig"}},
}


class UniformSliding(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dirs = {}
        for name, cfg in CONFIGS.items():
            d = Path(self.tmp.name) / name
            d.mkdir()
            (d / "config.json").write_text(json.dumps({**SMALL, **cfg}))
            self.dirs[name] = d

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_phi3_slides_on_every_layer(self):
        self.assertEqual(cv.uniform_sliding_window(self.dirs["phi3"]), 2047)
        for name in ("gemma3_text", "qwen2", "mistral", "remote"):
            self.assertIsNone(cv.uniform_sliding_window(self.dirs[name]), name)

    def test_install_cuts_the_context_and_records(self):
        from litert_torch.generative.export_hf.core import export_lib
        load = export_lib.load_model
        try:
            report = {"decisions": {}}
            kwargs = {"prefill_lengths": [128, 4096], "cache_length": 4096}
            cv.install_uniform_sliding(report, self.dirs["phi3"], kwargs)
            self.assertEqual(kwargs, {"prefill_lengths": [128], "cache_length": 2047})
            self.assertEqual(report["decisions"]["uniform_sliding_window"], {"window": 2047, "cache_length": 2047})
            self.assertIsNot(export_lib.load_model, load)
        finally:
            export_lib.load_model = load

    def test_install_leaves_gemma3_alone(self):
        from litert_torch.generative.export_hf.core import export_lib
        load = export_lib.load_model
        try:
            report = {"decisions": {}}
            kwargs = {"prefill_lengths": [128], "cache_length": 4096}
            cv.install_uniform_sliding(report, self.dirs["gemma3_text"], kwargs)
            self.assertEqual(kwargs, {"prefill_lengths": [128], "cache_length": 4096})
            self.assertNotIn("uniform_sliding_window", report["decisions"])
            self.assertIs(export_lib.load_model, load)
        finally:
            export_lib.load_model = load


if __name__ == "__main__":
    unittest.main()

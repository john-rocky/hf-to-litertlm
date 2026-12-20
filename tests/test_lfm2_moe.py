"""LFM2-MoE stock export, with no checkpoint or Hub access."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert

CONFIG = {"model_type": "lfm2_moe", "hidden_size": 2048, "conv_L_cache": 3, "conv_bias": False}


class Route(unittest.TestCase):
    def refusal(self, check, recipe, action="int8"):
        with TemporaryDirectory() as tmp, patch.object(convert, "failure_fields", return_value={}):
            report = {"decisions": {}, "recipe": recipe, "output_dir": tmp}
            with self.assertRaises(SystemExit) as result:
                check(report, CONFIG)
            self.assertEqual(result.exception.code, 2)
            saved = json.loads((Path(tmp) / "convert_report.json").read_text())
            self.assertEqual(saved["status"], "refused")
            self.assertIn("lfm2_moe", saved["refusal"]["detail"])
            self.assertIn(action, saved["refusal"]["action"])

    def test_gpu_refused(self):
        self.refusal(convert.check_gpu_family, "gpu")
        # The adapter base goes through the hybrid check first.
        self.refusal(convert.hybrid_gate_backend, "gpu")

    def test_other_cpu_recipes_refused(self):
        for recipe in ("int4", "int8-wo"):
            self.refusal(convert.hybrid_gate_backend, recipe)

    def test_cpu_gate_and_no_gpu_retrofit(self):
        report = {"decisions": {"task": "text"}, "recipe": "int8", "status": "converted_pass"}
        with patch("importlib.util.find_spec", return_value=object()) as find:
            self.assertEqual(convert.hybrid_gate_backend(report, CONFIG), "cpu")
        find.assert_called_once_with("litert_torch.generative.export_hf.model_ext.lfm2.short_conv")
        self.assertEqual(report["decisions"]["gate_backend"], "cpu")
        self.assertIn("lfm2_moe", convert.HYBRID_EXEC_RETROFIT)
        self.assertIn("lfm2_moe", convert.gpu_form_skip_reason(SimpleNamespace(recipe="int8"), report))

    def test_missing_extension_refused(self):
        with patch("importlib.util.find_spec", side_effect=ModuleNotFoundError):
            self.refusal(convert.hybrid_gate_backend, "int8", "litert-torch 0.11.1")


@unittest.skipUnless(importlib.util.find_spec("litert_torch"), "requires the pinned litert-torch environment")
class ShortConv(unittest.TestCase):
    def test_registered_for_moe_only(self):
        from litert_torch.generative.export_hf.model_ext import extension

        dense = extension.resolve_model_extension("lfm2")
        with convert.stock_lfm2_conv(CONFIG) as exporter:
            from lfm2_moe import Lfm2MoeExtension
            moe = extension.resolve_model_extension("lfm2_moe")
            self.assertIsInstance(moe, Lfm2MoeExtension)
            options = moe.get_export_defaults(CONFIG).export_kwargs
            self.assertEqual(options["quantization_recipe"], "dynamic_wi8_afp32")
            self.assertFalse(options["apply_gpu_composites"])
            self.assertIsInstance(exporter.keywords["model_extension"], Lfm2MoeExtension)
            self.assertFalse(exporter.keywords["gpu"])
            # The router's TOPK_V2 takes a scalar k, which the GPU scalar promotion refuses.
            self.assertFalse(exporter.keywords["promote"])
            self.assertIs(type(extension.resolve_model_extension("lfm2")), type(dense))

    def test_new_session_clears_conv_state(self):
        import torch
        from litert_torch.generative.export_hf.core.cache import LiteRTLMConvCacheLayer
        from litert_torch.generative.export_hf.core.exportable_module import LiteRTExportableModuleForDecoderOnlyLM

        layer = LiteRTLMConvCacheLayer.__new__(LiteRTLMConvCacheLayer)
        cache = SimpleNamespace(layers=[layer])

        def adapt(self, position):
            layer.conv_states = torch.ones(1, 2, 4)
            return {"cache_position": torch.tensor([position]), "past_key_values": cache}

        with patch.object(LiteRTExportableModuleForDecoderOnlyLM, "adapt_inputs", adapt):
            with convert.lfm2_moe_session_state():
                LiteRTExportableModuleForDecoderOnlyLM.adapt_inputs(None, 0)
                self.assertEqual(float(layer.conv_states.abs().sum()), 0.0)
                LiteRTExportableModuleForDecoderOnlyLM.adapt_inputs(None, 5)
                self.assertEqual(float(layer.conv_states.sum()), 8.0)
            self.assertIs(LiteRTExportableModuleForDecoderOnlyLM.adapt_inputs, adapt)

    def test_channels_last_prefill_and_decode(self):
        import torch
        from litert_torch.generative.export_hf.core.cache import LiteRTLMConvCacheLayer
        from transformers.models.lfm2_moe import modeling_lfm2_moe as hf

        # One native block with a tiny FFN and a fake cache. Compare with
        # the channels-first B*x history before the native cache update.
        config = hf.Lfm2MoeConfig(hidden_size=CONFIG["hidden_size"], conv_L_cache=CONFIG["conv_L_cache"],
                                  conv_bias=False, layer_types=["conv"], num_hidden_layers=1,
                                  num_dense_layers=1, intermediate_size=8)
        options = SimpleNamespace(batch_size=1, get_cache_dtype=lambda: torch.float32)
        state = LiteRTLMConvCacheLayer.create_from_config(config, 0, options)
        cache = SimpleNamespace(layers=[state])
        with torch.no_grad(), torch.random.fork_rng(devices=[]), convert.stock_lfm2_conv(CONFIG) as exporter:
            torch.manual_seed(1)
            layer = hf.Lfm2MoeDecoderLayer(config, 0).eval()
            model = SimpleNamespace(config=config, modules=layer.modules)
            original, feed_forward = layer.conv.forward, layer.feed_forward
            ext = exporter.keywords["model_extension"]
            with ext.patch_model(model, options):
                self.assertIs(layer.feed_forward, feed_forward)
                x = torch.randn(1, 4, 2048)
                b, _, value = layer.conv.in_proj(layer.operator_norm(x)).transpose(1, 2).chunk(3, dim=1)
                history = b * value
                # Padding must not enter the next decode's history.
                layer(x, position_ids=torch.tensor([[0, 1, 2, 0]]), past_key_values=cache)
                self.assertEqual(tuple(state.conv_states.shape), (1, 2, 2048))
                torch.testing.assert_close(state.conv_states, history[:, :, 1:3].transpose(1, 2))
                layer(x[:, 3:], position_ids=torch.tensor([[3]]), past_key_values=cache)
                torch.testing.assert_close(state.conv_states, history[:, :, 2:].transpose(1, 2))
            self.assertEqual(layer.conv.forward, original)
            del layer.conv.out_proj
            with self.assertRaisesRegex(ValueError, "out_proj"), ext.patch_model(model, options):
                pass

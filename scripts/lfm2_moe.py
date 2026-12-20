"""Use the released LFM2 short convolution on native LFM2-MoE layers."""
from contextlib import ExitStack, contextmanager
from types import MethodType
from unittest.mock import patch

from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext.lfm2.extension import Lfm2Extension
from litert_torch.generative.export_hf.model_ext.lfm2.patch import PatchedLfm2DecoderLayer
from litert_torch.generative.export_hf.model_ext.lfm2.short_conv import Lfm2ShortConv


def require(module, *names):
    for name in names:
        if not hasattr(module, name):
            raise ValueError(f"lfm2_moe: incompatible transformers {type(module).__name__}, missing {name}")


@extension.register_model_extension(override=False)
class Lfm2MoeExtension(Lfm2Extension):
    model_types = ("lfm2_moe",)
    # The dense extension fuses w1/w3. Here the experts own gate_up_proj.
    fused_weight_specs = ()

    def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
        defaults = super().get_export_defaults(config_dict, task, target)
        defaults.export_kwargs.update(quantization_recipe="dynamic_wi8_afp32", apply_gpu_composites=False)
        return defaults

    @contextmanager
    def patch_model(self, model, export_config):
        from transformers.models.lfm2_moe import modeling_lfm2_moe as hf

        require(hf, "Lfm2MoeDecoderLayer", "Lfm2MoeShortConv")
        require(model, "config")
        config = model.config
        require(config, "layer_types", "conv_L_cache", "hidden_size")
        expected = {i for i, kind in enumerate(config.layer_types or ()) if kind == "conv"}
        if not expected:
            raise ValueError("lfm2_moe: expected conv layers in config.layer_types")

        with ExitStack() as stack:
            for layer in model.modules():
                if not isinstance(layer, hf.Lfm2MoeDecoderLayer):
                    continue
                require(layer, "is_attention_layer")
                if layer.is_attention_layer:
                    continue
                require(layer, "forward", "operator_norm", "ffn_norm", "feed_forward", "conv")
                conv = layer.conv
                if not isinstance(conv, hf.Lfm2MoeShortConv):
                    raise ValueError(f"lfm2_moe: expected Lfm2MoeShortConv, got {type(conv).__name__}")
                require(conv, "forward", "layer_idx", "in_proj", "out_proj", "conv")
                require(conv.conv, "weight", "bias")
                if conv.layer_idx not in expected or tuple(conv.conv.weight.shape) != (
                        config.hidden_size, 1, config.conv_L_cache):
                    raise ValueError(f"lfm2_moe: unexpected conv index or filter at layer {conv.layer_idx}")
                expected.remove(conv.layer_idx)

                # Use the loaded projections and depthwise filter. Transformers
                # renamed L_cache to conv_kernel_size; the config is stable.
                stack.enter_context(patch.object(conv, "conv_L_cache_size", config.conv_L_cache, create=True))
                stack.enter_context(patch.object(conv, "use_short_conv_composite", False, create=True))
                stack.enter_context(patch.object(conv, "forward", MethodType(Lfm2ShortConv.forward, conv)))
                # Pass positions and valid_mask through to the channels-last cache.
                stack.enter_context(patch.object(layer, "forward", MethodType(PatchedLfm2DecoderLayer.forward, layer)))
            if expected:
                raise ValueError(f"lfm2_moe: missing Lfm2MoeDecoderLayer conv blocks at {sorted(expected)}")
            yield

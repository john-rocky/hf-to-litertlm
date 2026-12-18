"""Export a Xiaomi-OCR-0 text checkpoint using litert-torch 0.11.1."""
import argparse
from unittest.mock import patch

from litert_torch.generative.export_hf.export import export
from litert_torch.generative.export_hf.model_ext.qwen3_5 import patch as qwen_patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    options = dict(
        model=args.checkpoint, output_dir=args.output,
        cache_length=4096,
        prefill_lengths=[1024, 256, 64, 16, 4, 1],
        externalize_embedder=True, single_token_embedder=True,
        bundle_litert_lm=False, keep_temporary_files=True,
        experimental_lightweight_conversion=True, externalize_weights=False, use_jinja_template=False,
        litert_lm_llm_metadata_override=None, quantization_recipe="",
        model_dtype="float32", prefill_logits=False,
        enable_gpu_dynamic_cache=False, enable_gpu_dynamic_prefill=False,
        apply_gpu_composites=True, use_short_conv_composite=True,
        use_fused_gdn=True, use_fused_gdn_block=False, gdn_mode=0,
        use_sdpa_composite=True, use_fused_sdpa_cache_update=False,
        # Keep separate FCs, in particular the two float gates of each linear attention layer.
        fuse_qkv=False, fuse_gate_up=False, use_swiglu_composite=False,
        use_qkv_norm_rope_composite=False, use_rope_composite=True,
    )
    print(options, flush=True)
    original = qwen_patch.apply_qwen3_5_model_patches

    def configure(model, export_config):
        # 0.11.1 Qwen reads this typed switch only from extra_kwargs.
        export_config.extra_kwargs["use_short_conv_composite"] = True
        return original(model, export_config)

    with patch.object(qwen_patch, "apply_qwen3_5_model_patches", configure):
        export(**options)


if __name__ == "__main__":
    main()

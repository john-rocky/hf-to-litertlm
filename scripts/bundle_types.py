"""LiteRT-LM section types and weight placement across builder versions."""
import subprocess


def model_type(name):
    """Use a bare section name. Both builders write tf_lite_<name>."""
    from litert_lm_builder import litertlm_builder as builder

    enum = getattr(builder, "TfLiteModelType", None)
    return getattr(enum, name.upper()) if enum is not None else name.lower()


def is_llm_decoder(kind):
    """Recognize the LLM proto value used by export_hf as well as builder inputs."""
    if isinstance(kind, int) and not isinstance(kind, bool):
        from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
        return kind == LlmMetadata.TF_LITE_PREFILL_DECODE
    value = getattr(kind, "value", kind)
    return isinstance(value, str) and value.lower().removeprefix("tf_lite_") == "prefill_decode"


def build_bundle(file_builder, stream):
    """Keep each TFLite section self-contained, as before builder 0.19.2."""
    from litert_lm_builder import litertlm_builder as builder

    if hasattr(builder, "DEFAULT_WEIGHTS_IN_MODEL_GRAPH"):
        return file_builder.build(stream, weights_in_model_graph=True)
    return file_builder.build(stream)


def pack_bundle(toml, dst):
    """Repack existing sections without introducing any new runtime requirement."""
    from litert_lm_builder import litertlm_builder as builder

    if not hasattr(builder, "DEFAULT_WEIGHTS_IN_MODEL_GRAPH"):
        return builder.pack(toml, dst)
    writer = builder.LitertLmFileBuilder.from_toml_file(toml)
    # 0.20.1 bumps the metadata even for pre-existing TFLiteWeights. No
    # weights move in this repack. Preserve the source version on this writer.
    if hasattr(writer, "_with_external_weights_min_runtime_version"):
        writer._with_external_weights_min_runtime_version = lambda sections: sections
    with open(dst, "wb") as stream:
        build_bundle(writer, stream)
    return dst


def inline_pack_flags(cli):
    """Probe the selected CLI, which can be older than this Python environment."""
    help_text = subprocess.run([cli, "pack", "--help"], check=True, capture_output=True, text=True).stdout
    return ["--weights-in-model-graph=true"] if "--weights-in-model-graph" in help_text else []


def export_bundle(*, exporter=None, **options):
    """Apply the converter's text export defaults to stock and family exporters."""
    from dataclasses import replace
    from unittest.mock import patch
    from litert_torch.generative.export_hf.core import litert_lm_builder
    from litert_torch.generative.export_hf.export import export
    from quant_recipes import legacy_quantization

    options["externalize_weights"] = False
    options.setdefault("apply_gpu_composites", False)
    options.setdefault("prefill_logits", False)
    options.setdefault("litert_lm_llm_metadata_override", None)
    options.setdefault("llm_metadata_max_num_tokens_override", 0)
    options.setdefault("use_jinja_template", True)
    populate = litert_lm_builder._populate_sampler_params

    def sampler(source, config, generation, metadata):
        # Use the loaded model's generation config (do_sample cleared), as
        # before 0.11 saved a second copy of the checkpoint's sampler defaults.
        return populate(replace(source, generation_config=None), config, generation, metadata)

    with legacy_quantization(), patch.object(litert_lm_builder, "_populate_sampler_params", sampler):
        return (exporter or export)(**options)

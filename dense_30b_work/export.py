"""Export the prefill and decode graphs from a float32 checkpoint.

With a layer count, the export shares the weights of one layer across all layers."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
from common import family  # noqa: E402

name, src, out = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
out.mkdir(parents=True, exist_ok=True)
lean.install(src)
if sys.argv[4:]:
    import tied  # noqa: E402
    tied.install(name, int(sys.argv[4]))

from litert_torch.generative.export_hf import model_ext  # noqa: E402
from litert_torch.generative.export_hf.core import export_lib, litert_lm_builder  # noqa: E402


def granite():
    from litert_torch.generative.export_hf.export import export
    from granite_t import GraniteTokenExtension
    load = export_lib._load_tokenizer

    def tokenizer(*args, **kwargs):  # only so that the exporter's own metadata step has a template it can parse
        tok = load(*args, **kwargs)
        tok.chat_template = (HERE / "granite42_think.jinja").read_text()
        tok.bos_token = None
        return tok

    def defer_bundle(builder, export_config, exported_model_artifacts, output_dir, work_dir):
        flags = {k: v for k, v in vars(export_config).items() if isinstance(v, (bool, int, str, list, tuple, type(None)))}
        (out / "flags.json").write_text(json.dumps(flags, indent=1, default=str))
        for key in ("apply_gpu_composites", "use_rope_composite", "fuse_qkv", "fuse_gate_up", "use_sdpa_composite",
                    "use_swiglu_composite"):
            assert flags[key] is True, key
        assert flags["use_qkv_norm_rope_composite"] is False and flags["prefill_logits"] is False
        return exported_model_artifacts

    with patch.object(export_lib, "_load_tokenizer", tokenizer), patch.object(
            litert_lm_builder, "_build_litert_lm_file", defer_bundle):
        export(model=str(src), output_dir=str(out), prefill_lengths=[1024, 256, 64, 16, 4, 1], cache_length=4096,
               llm_metadata_max_num_tokens_override=4096, prefill_logits=False, use_jinja_template=False,
               litert_lm_llm_metadata_override=None, quantization_recipe="none", externalize_embedder=True,
               externalize_weights=True, apply_gpu_composites=True, model_dtype="float32", use_v2=False,
               trust_remote_code=False, keep_temporary_files=True, bundle_litert_lm=True,
               experimental_lightweight_conversion=True, use_qkv_norm_rope_composite=False,
               model_extension=GraniteTokenExtension())


def k2():
    from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
    model_ext.load_extension_modules(["k2_ext"])
    # The rope composite knows a base alone; 0.9B's YaRN cos and sin are tables read by position (rotary.RopeTable).
    rope = json.loads((src / "config.json").read_text())["rope_parameters"]["rope_type"] == "default"
    cfg = ExportableModuleConfig(
        model=str(src), work_dir=str(out), extension_modules=["k2_ext"], trust_remote_code=True, model_dtype="float32",
        cache_length=4096, prefill_lengths=[128, 1024], prefill_logits=False, experimental_lightweight_conversion=True,
        externalize_weights=True, quantization_recipe=None, enable_gpu_dynamic_cache=False, apply_gpu_composites=True,
        use_sdpa_composite=True, use_bool_mask=True, use_rope_composite=rope, use_qkv_norm_rope_composite=False,
        use_short_conv_composite=False, fuse_qkv=True, fuse_gate_up=True, use_swiglu_composite=True,
        extra_kwargs={"group_norm": "composite"})
    art = export_lib.load_model(str(src), cfg, trust_remote_code=True)
    export_lib.export_text_prefill_decode_model(art, cfg, export_lib.ExportedModelArtifacts())


{"granite": granite, "k2": k2}[family(name)]()
if sys.argv[4:]:
    tied.untie(out / "model.tflite")
for p in sorted(out.iterdir()):
    print(p.name, p.stat().st_size)
print("EXPORTED", name, out)

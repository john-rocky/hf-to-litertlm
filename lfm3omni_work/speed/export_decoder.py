"""Build the FP32 graph and executor metadata without a redundant float container."""
import json
from pathlib import Path
from unittest.mock import patch

from litert_torch.generative.export_hf.core import litert_lm_builder
from litert_torch.generative.export_hf.export import export

src = Path("text").resolve()
out = Path("C", "float").resolve()
out.mkdir(parents=True, exist_ok=True)
settings = dict(
    model=str(src), output_dir=str(out), task="text_generation", target="cpu_gpu",
    model_dtype="float32", quantization_recipe="none", cache_length=4096, llm_metadata_max_num_tokens_override=4096,
    prefill_lengths=[1024, 256, 64, 16, 4, 1], enable_gpu_dynamic_cache=False,
    apply_gpu_composites=True, externalize_embedder=True, single_token_embedder=True,
    externalize_weights=False, keep_temporary_files=True, bundle_litert_lm=True,
    use_jinja_template=True, jinja_chat_template_override=str(Path("records/PUB.jinja").resolve()),
    litert_lm_llm_metadata_override=str(Path("records/PUB-0.pb").resolve()),
    tokenizer_path_override=str(src / "tokenizer.json"), experimental_lightweight_conversion=True,
)
print(settings)
(out.parent / "export.json").write_text(json.dumps(settings, indent=2))


def keep_graph(builder, export_config, exported_model_artifacts, output_dir, work_dir):
    # package_model has already generated the executor sidecar at this point.
    print("Keeping float files", output_dir, work_dir, exported_model_artifacts)
    return exported_model_artifacts


with patch.object(litert_lm_builder, "_build_litert_lm_file", keep_graph):
    export(**settings)
for p in sorted(out.iterdir()):
    print(p, p.stat().st_size)
assert (out / "model.tflite").stat().st_size > 6_000_000_000
assert (out / "executor_metadata.pb").stat().st_size

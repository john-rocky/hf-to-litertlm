"""Convert a vetted Coatl-1 snapshot to NAME_{int8,gpu}.litertlm using local data files."""
import argparse
import hashlib
import json
import sys
import tempfile
import zlib
from pathlib import Path

import torch
from coatl_ext import Signature, load, sample_inputs
from coatl_weights import WeightInputs, bind_weights
from coatl_tokenizer import build as build_tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from suppress_logits import suppress_logits
from remote_code import RECIPES, author_template  # noqa: E402

# The analysis channel opens right after the generation prompt and is followed by the final channel's header,
# which stays out of the visible answer.
THOUGHT_START = "<|channel|>analysis<|message|>"
THOUGHT_END = "<|end|><|start|>assistant<|channel|>final<|message|>"


def export_graph(model, prefill, cache, path):
    from litert_torch._convert.interface import Converter
    from litert_torch.generative.export_hf.core.mu import mu_pass_lib
    conv = Converter()
    for name, length, logits in [(f"prefill_{prefill}", prefill, False), ("decode", 1, True)]:
        sig = Signature(model, logits=logits).eval()
        inputs = sample_inputs(model, length, cache)
        inputs["weights"] = {n: p.detach() for n, p in sig.named_parameters() if p.ndim == 2}
        conv.add_signature(name, WeightInputs(sig).eval(), sample_kwargs=inputs)
    with torch.no_grad():
        graph = conv.convert(strict_export=False, lightweight_conversion=True)
    mu_pass_lib.update_model(graph).export(str(path))


def pack(snapshot, shapes, graph, cache, template, tokenizer, tmp, output, *, gpu=False):
    from bundle_types import build_bundle, model_type
    import litert_lm_builder as lb
    from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em, llm_metadata_pb2, sampler_params_pb2
    gen = json.loads((snapshot / "generation_config.json").read_text())
    cfg = json.loads((snapshot / "config.json").read_text())
    md = llm_metadata_pb2.LlmMetadata()
    # The author's chat render starts with the BOS id; the template does not write it.
    md.start_token.token_ids.ids.append(gen.get("bos_token_id", cfg["bos_token_id"]))
    eos = gen.get("eos_token_id", cfg["eos_token_id"])
    for token in eos if isinstance(eos, list) else [eos]:
        md.stop_tokens.add().token_ids.ids.append(token)
    md.pad_token.token_ids.ids.append(gen.get("pad_token_id", cfg["pad_token_id"]))
    md.max_num_tokens = cache
    md.llm_model_type.generic_model.SetInParent()
    if gen.get("do_sample"):
        sp = md.sampler_params
        sp.type = sampler_params_pb2.SamplerParameters.TOP_P
        sp.k = gen.get("top_k", 50) or cfg["vocab_size"]
        sp.p = gen.get("top_p", 1.0)
        sp.temperature = gen.get("temperature", 1.0)
    if gpu:
        graph = suppress_logits(graph, tmp / "suppressed.tflite", gen.get("suppress_tokens"))
    else:
        for token in gen.get("suppress_tokens") or []:
            md.suppress_tokens.ids.append(token)
    md.channels.add(channel_name="thought", start=THOUGHT_START, end=THOUGHT_END, is_reasoning_channel=True)
    md.supports_thinking = True
    md.jinja_prompt_template = template
    ex = em.ExecutorMetadata()
    for name in shapes:
        buf = ex.llm_executor_metadata.state_buffers.add()
        io_name = f"kv_cache_{name}"
        buf.prefill_input_name = buf.prefill_output_name = buf.decode_input_name = buf.decode_output_name = io_name
        buf.type = em.StateBuffer.TYPE_GLOBAL_KEY_CACHE if name.startswith("k_") else em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE
        buf.policy = em.StateBuffer.POLICY_DEFAULT
        buf.sequence_axis, buf.maximum_sequence_length = 2, cache
    (tmp / "llm.pb").write_bytes(md.SerializeToString())
    (tmp / "executor.pb").write_bytes(ex.SerializeToString())
    builder = lb.LitertLmFileBuilder()
    builder.add_llm_metadata(str(tmp / "llm.pb"))
    builder.add_executor_metadata(str(tmp / "executor.pb"))
    builder.add_hf_tokenizer(str(tokenizer))
    builder.add_tflite_model(str(graph), model_type("prefill_decode"), prefer_activation_type="fp32")
    with output.open("wb") as f:
        build_bundle(builder, f)


def verify_tokenizer(bundle, tokenizer):
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType
    sections = read_litertlm_header(str(bundle), sys.stdout).SectionMetadata()
    tokens = [s for i in range(sections.ObjectsLength()) if
              (s := sections.Objects(i)).DataType() == AnySectionDataType.HF_Tokenizer_Zlib]
    section, = tokens
    with bundle.open("rb") as f:
        f.seek(section.BeginOffset())
        packed = f.read(section.EndOffset() - section.BeginOffset())
    raw = zlib.decompress(packed[8:])
    if len(raw) != int.from_bytes(packed[:8], "little") or raw != tokenizer.read_bytes():
        raise ValueError("packed tokenizer differs from the written tokenizer.json")
    return hashlib.sha256(raw).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--recipe", choices=RECIPES["coatl"].recipes, default="int8")
    ap.add_argument("--name", default="Coatl-1")
    ap.add_argument("--prefill", type=int, default=128)
    ap.add_argument("--cache", type=int, default=4096)
    a = ap.parse_args()
    rc = RECIPES["coatl"]
    cfg = json.loads((a.snapshot / "config.json").read_text())
    for key, expected in rc.requires.items():
        if cfg.get(key) != expected:
            raise ValueError(f"unsupported config value for {key}: {cfg.get(key)}")
    if not 1 <= a.prefill <= a.cache or a.cache % cfg["block_size"]:
        ap.error("require 1 <= prefill <= cache, and cache a multiple of block_size")
    names = {p.relative_to(a.snapshot).as_posix() for p in a.snapshot.rglob("*") if p.is_file()}
    if author_template(names, lambda n: (a.snapshot / n).read_text()) is not None:
        raise ValueError("the snapshot carries a chat template; the recipe was checked against the render in code")
    lite = (HERE / "chat_template.lite.jinja").read_text()
    a.out.mkdir(parents=True, exist_ok=True)
    output = a.out / f"{a.name}_{a.recipe}.litertlm"
    with tempfile.TemporaryDirectory(dir=a.out) as work:
        tmp = Path(work)
        tokenizer = tmp / "tokenizer.json"
        tokenizer.write_text(json.dumps(build_tokenizer(a.snapshot / "vocabulary.json"), ensure_ascii=False) + "\n")
        model = load(a.snapshot, defer_matrices=True, gpu=a.recipe == "gpu")
        shapes = model.state_shapes(a.cache)
        export_graph(model, a.prefill, a.cache, tmp / "float.tflite")
        del model
        bind_weights(a.snapshot, tmp / "float.tflite", tmp / "int8.tflite", gpu=a.recipe == "gpu")
        pack(a.snapshot, shapes, tmp / "int8.tflite", a.cache, lite, tokenizer, tmp, tmp / output.name,
             gpu=a.recipe == "gpu")
        digest = verify_tokenizer(tmp / output.name, tokenizer)
        (tmp / output.name).replace(output)
    with output.open("rb") as f:
        bundle_hash = hashlib.file_digest(f, "sha256").hexdigest()
    with (a.snapshot / "vocabulary.json").open("rb") as f:
        vocab_hash = hashlib.file_digest(f, "sha256").hexdigest()
    record = dict(snapshot=str(a.snapshot), bundle=str(output), bytes=output.stat().st_size, bundle_sha256=bundle_hash,
                  recipe=a.recipe, quantization="dynamic_wi8_afp32", prefill=[a.prefill], cache=a.cache,
                  kv_slots=len(shapes)//2, vocabulary_sha256=vocab_hash, tokenizer_sha256=digest,
                  template_sha256=hashlib.sha256(lite.encode()).hexdigest())
    (a.out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{output.name} {record['bytes']} bytes {bundle_hash}", flush=True)


if __name__ == "__main__":
    main()

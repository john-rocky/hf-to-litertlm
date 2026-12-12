"""Convert a vetted local Olala snapshot into a LiteRT-LM quantized bundle."""
import argparse
import hashlib
import json
import multiprocessing
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from chat_template_dual import cases, prove, reference_render, sha
from remote_code import OLALA_BASE, OLALA_TRANSLATE, author_template, olala_recipe


def prove_translate_template(author, tokenizer):
    # Translation training closes the analysis channel in the prompt. Keep explicit effort overrides.
    configured = "{%- set reasoning_effort = reasoning_effort | default('disabled') -%}" + author
    proof, template = prove(configured, tokenizer=tokenizer)
    proof["configured_sha256"] = proof["original_sha256"]
    proof["original_sha256"] = sha(author)
    proof["default_arguments"] = {"reasoning_effort": "disabled"}
    # Bind the byte comparisons to the unmodified author template rendered with the documented option.
    for name, turns, extra in cases(author):
        options = {**extra, **proof["default_arguments"]}
        reference = reference_render(author, turns, "string", options, tokenizer=tokenizer)
        if not reference["ok"] or proof["cases"][name]["reference"].get("sha256") != sha(reference["text"]):
            proof["pass"] = False
            proof["reason"] = f"{name}: prompt differs from the source tokenizer with reasoning disabled"
            break
    return proof, template


def graph(model, prefill, cache, output):
    import torch
    from litert_torch._convert.interface import Converter
    from litert_torch.generative.export_hf.core.mu import mu_pass_lib
    from olala_model import Signature, inputs

    conv = Converter()
    if prefill is not None:
        conv.add_signature(f"prefill_{prefill}", Signature(model, False).eval(),
                           sample_kwargs=inputs(model, prefill, cache))
    conv.add_signature("decode", Signature(model, True).eval(), sample_kwargs=inputs(model, 1, cache))
    with torch.no_grad():
        exported = conv.convert(strict_export=False, lightweight_conversion=True)
        mu_pass_lib.update_model(exported).export(str(output))


def export_graph(snapshot, prefill, cache, output, gpu):
    from olala_model import load

    model = load(snapshot, quantize_experts=not gpu, gpu=gpu)
    graph(model, prefill, cache, output)
    return model.state_shapes(cache)


def pack(snapshot, graph_path, shapes, cache, template, tmp, output, *, olala_chat, tokenizer_eos, turn_end_ids=()):
    from litert_lm_builder import LitertLmFileBuilder, TfLiteModelType
    from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em, llm_metadata_pb2

    gen = json.loads((snapshot / "generation_config.json").read_text())
    md = llm_metadata_pb2.LlmMetadata(max_num_tokens=cache, jinja_prompt_template=template)
    md.llm_model_type.generic_model.SetInParent()
    md.pad_token.token_ids.ids.append(gen["pad_token_id"])
    eos = gen["eos_token_id"]
    stop_ids = list(eos) if isinstance(eos, list) else [eos]
    if tokenizer_eos is not None and tokenizer_eos not in stop_ids:
        stop_ids.append(tokenizer_eos)
    for token in stop_ids:
        md.stop_tokens.add().token_ids.ids.append(token)
    if olala_chat:
        md.channels.add(channel_name="thought", start="<|channel_start|>analysis<|content|>",
                        end="<|channel_end|>", is_reasoning_channel=True)
        md.channels.add(channel_name="final_header", start="<|channel_start|>final", end="<|content|>")
        if turn_end_ids:
            # A disabled-reasoning prompt ends with channel_end. Opening a hidden channel
            # there would capture the entire final answer. Stop on the complete turn ending.
            md.stop_tokens.add().token_ids.ids.extend(turn_end_ids)
        else:
            md.channels.add(channel_name="turn_end", start="<|channel_end|>", end="<|im_end|>")
        md.supports_thinking = True
    ex = em.ExecutorMetadata()
    for name in shapes:
        kind = name.rsplit("_", 1)[0]
        b = ex.llm_executor_metadata.state_buffers.add()
        b.prefill_input_name = b.prefill_output_name = b.decode_input_name = b.decode_output_name = f"kv_cache_{name}"
        b.policy = em.StateBuffer.POLICY_DEFAULT
        b.type = {"k": em.StateBuffer.TYPE_GLOBAL_KEY_CACHE, "v": em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE}.get(
            kind, em.StateBuffer.TYPE_LINEAR_ATTENTION)
        if kind in ("k", "v"):
            b.sequence_axis, b.maximum_sequence_length = 2, cache
    (tmp / "llm.pb").write_bytes(md.SerializeToString())
    (tmp / "executor.pb").write_bytes(ex.SerializeToString())
    builder = LitertLmFileBuilder()
    builder.add_llm_metadata(str(tmp / "llm.pb"))
    builder.add_executor_metadata(str(tmp / "executor.pb"))
    builder.add_hf_tokenizer(str(snapshot / "tokenizer.json"))
    builder.add_tflite_model(str(graph_path), TfLiteModelType.PREFILL_DECODE, prefer_activation_type="fp32")
    with output.open("wb") as f:
        builder.build(f)


def main():
    from ai_edge_quantizer import quantizer, recipe
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", default="Olala-v1.0-mini-7A1B")
    p.add_argument("--recipe", choices=["int8", "gpu", "int4"], default="int8")
    p.add_argument("--cache", type=int, default=2048)
    p.add_argument("--prefill", type=int, default=4)
    p.add_argument("--source-id", help="repo@revision for a revision-specific recipe")
    a = p.parse_args()
    rc = olala_recipe(a.source_id)
    if a.recipe not in rc.recipes:
        p.error(f"{a.recipe} is unavailable for this source")
    cfg = json.loads((a.snapshot / "config.json").read_text())
    for key, want in rc.requires.items():
        if cfg.get(key) != want:
            p.error(f"unsupported config value for {key}: {cfg.get(key)!r}")
    if not 1 <= a.prefill <= a.cache <= min(cfg["max_position_embeddings"], cfg["slw_wsize"]):
        p.error("prefill and cache must fit the source attention window")
    names = {p.relative_to(a.snapshot).as_posix() for p in a.snapshot.rglob("*") if p.is_file()}
    author = author_template(names, lambda name: (a.snapshot / name).read_text(), a.source_id)
    digest = hashlib.sha256(author.encode()).hexdigest() if author else None
    if digest != rc.template_sha256:
        p.error("unsupported source chat template")
    tokenizer = AutoTokenizer.from_pretrained(a.snapshot, trust_remote_code=False)
    turn_end_ids = ()
    if a.source_id == OLALA_TRANSLATE:
        proof, template = prove_translate_template(author, tokenizer)
        turn_end_ids = tokenizer.encode("<|channel_end|><|im_end|>", add_special_tokens=False)
    else:
        proof, template = prove(author, tokenizer=tokenizer)
    if not proof["pass"]:
        p.error(f"template render differs from the source: {proof}")
    a.out.mkdir(parents=True, exist_ok=True)
    bundle = a.out / f"{a.name}_{a.recipe}.litertlm"
    with tempfile.TemporaryDirectory(dir=a.out) as work:
        tmp = Path(work)
        print("Exporting Olala prefill and decode", flush=True)
        # Release the exporter's native allocations before mapping the graph
        # and creating a second weight buffer for quantization.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
            shapes = worker.submit(export_graph, a.snapshot, a.prefill, a.cache, tmp / "model.tflite",
                                   a.recipe in ("gpu", "int4")).result()
        rules = recipe.dynamic_wi8_afp32()
        if a.recipe == "int4":
            rules += recipe.dynamic_wi4c_afp32(
                regex=r"olala_model\.ExpertBank_", operation_name=recipe.TFLOperationName.EMBEDDING_LOOKUP)
        qt = quantizer.Quantizer(tmp / "model.tflite", rules)
        qt.quantize(serialize_to_path=str(tmp / "quantized.tflite"))
        del qt
        (tmp / "model.tflite").unlink()
        pack(a.snapshot, tmp / "quantized.tflite", shapes, a.cache, template, tmp, tmp / bundle.name,
             olala_chat=a.source_id != OLALA_BASE, tokenizer_eos=tokenizer.eos_token_id, turn_end_ids=turn_end_ids)
        (tmp / "quantized.tflite").unlink()
        (tmp / bundle.name).replace(bundle)
    build = dict(prefill=[a.prefill], cache=a.cache,
                 quantization={"gpu": "dynamic_wi8_afp32, int8 embedding and expert row lookups",
                               "int4": "dynamic_wi8_afp32 with channelwise int4 expert row lookups",
                               "int8": "int8 per-row experts + dynamic_wi8_afp32"}[a.recipe],
                 template=proof, state_buffers=len(shapes))
    (a.out / "build.json").write_text(json.dumps(build, indent=2) + "\n")
    print(f"{bundle.name} {bundle.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()

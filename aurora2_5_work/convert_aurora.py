"""Convert a vetted Aurora snapshot into a LiteRT-LM bundle."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "nanbeige_work")]
from chat_template_dual import prove
from remote_code import AURORA2_QAT, RECIPES, aurora2_recipe, author_template, verify_snapshot
from suppress_logits import suppress_logits


def pack(snapshot, graph, shapes, cache, gen, template, tmp, output, add_start, *, gpu=False):
    from bundle_types import build_bundle, model_type
    from litert_lm_builder import LitertLmFileBuilder
    from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em, llm_metadata_pb2

    md = llm_metadata_pb2.LlmMetadata(max_num_tokens=cache)
    # The generic conversation template passes text through when this field is
    # absent. An explicitly empty Jinja template discards every message.
    if template:
        md.jinja_prompt_template = template
    md.llm_model_type.generic_model.SetInParent()
    if add_start:
        md.start_token.token_ids.ids.append(gen["bos_token_id"])
    if gen.get("do_sample"):
        from litert_lm_builder.runtime.proto import sampler_params_pb2
        md.sampler_params.type = sampler_params_pb2.SamplerParameters.TOP_P
        md.sampler_params.k = gen.get("top_k", 50)
        md.sampler_params.p = gen.get("top_p", 1.0)
        md.sampler_params.temperature = gen.get("temperature", 1.0)
    md.pad_token.token_ids.ids.append(gen["pad_token_id"])
    end = gen["eos_token_id"]
    for token in end if isinstance(end, list) else [end]:
        md.stop_tokens.add().token_ids.ids.append(token)
    if gpu:
        from aurora2_5_work.check_gpu import inspect
        graph = Path(suppress_logits(graph, tmp / "suppressed.tflite", gen.get("suppress_tokens")))
        errors = inspect(graph, verbose=False)
        if errors:
            raise ValueError(f"GPU graph check failed: {errors[:8]}")
    else:
        md.suppress_tokens.ids.extend(gen.get("suppress_tokens", []))
    ex = em.ExecutorMetadata()
    for name in shapes:
        b = ex.llm_executor_metadata.state_buffers.add()
        io = f"kv_cache_{name}"
        b.prefill_input_name = b.decode_input_name = b.prefill_output_name = b.decode_output_name = io
        b.policy = em.StateBuffer.POLICY_DEFAULT
        if name == "history":
            b.type = em.StateBuffer.TYPE_LINEAR_ATTENTION
            continue
        b.type = (em.StateBuffer.TYPE_GLOBAL_KEY_CACHE if name.startswith("k_")
                  else em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE)
        b.sequence_axis, b.maximum_sequence_length = 2, cache
    (tmp / "llm.pb").write_bytes(md.SerializeToString())
    (tmp / "executor.pb").write_bytes(ex.SerializeToString())
    builder = LitertLmFileBuilder()
    builder.add_llm_metadata(str(tmp / "llm.pb"))
    builder.add_executor_metadata(str(tmp / "executor.pb"))
    builder.add_hf_tokenizer(str(snapshot / "tokenizer.json"))
    builder.add_tflite_model(str(graph), model_type("prefill_decode"), prefer_activation_type="fp32")
    with output.open("wb") as f:
        build_bundle(builder, f)


def main():
    from transformers import AutoTokenizer
    from aurora2_5_work.aurora_model import load
    from convert_nanbeige import export_graph, verify_tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--recipe", choices=["int8", "gpu", "int4"], default="int8")
    ap.add_argument("--name", default="Aurora2.5-400M-A20M-SFT")
    ap.add_argument("--source-id", help="required for Aurora2: repo@full_commit_sha to verify against the Hub")
    args = ap.parse_args()
    snapshot = args.snapshot
    cfg = json.loads((snapshot / "config.json").read_text())
    if cfg["model_type"] == "aurora2" and not args.source_id:
        ap.error("Aurora2 requires --source-id REPO@FULL_COMMIT_SHA")
    rc = aurora2_recipe(args.source_id) if cfg["model_type"] == "aurora2" else RECIPES["aurora2_5"]
    if args.recipe not in rc.recipes:
        ap.error(f"{args.recipe} is unavailable for this checkpoint")
    for key, expected in rc.requires.items():
        if cfg.get(key) != expected:
            ap.error(f"unsupported config value for {key}: {cfg.get(key)!r}")
    names = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    if args.source_id is not None:
        try:
            verify_snapshot(snapshot, names, args.source_id, optional_prefixes=("bf16/", "fp16/"))
        except (ValueError, OSError, httpx.HTTPError) as e:
            ap.error(f"cannot verify snapshot against {args.source_id}: {e}")
    author = author_template(names, lambda n: (snapshot / n).read_text())
    if (hashlib.sha256(author.encode()).hexdigest() if author is not None else None) != rc.template_sha256:
        ap.error("unsupported chat template")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False)
    gen = json.loads((snapshot / "generation_config.json").read_text())
    if gen["bos_token_id"] != tokenizer.bos_token_id:
        ap.error("expected the tokenizer's BOS")
    if cfg["model_type"] == "aurora2.5" and gen.get("do_sample"):
        ap.error("expected greedy generation")
    # Aurora2 SFT writes a literal BOS. Aurora2.5 references the runtime's empty
    # bos_token variable. Raw-text sessions also need the start id in metadata.
    add_start = cfg["model_type"] == "aurora2.5" or author is None
    proof, template = None, ""
    if author is not None:
        proof, template = prove(author, tokenizer=tokenizer, start_token=tokenizer.bos_token if add_start else "")
        if not proof["pass"]:
            ap.error(proof["reason"])

    prefill, cache = 4, cfg["max_position_embeddings"]
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = args.out / f"{args.name}_{args.recipe}.litertlm"
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        tmp = Path(work)
        gpu = args.recipe == "gpu"
        int4 = args.recipe == "int4"
        model = load(snapshot, quantized=not (gpu or int4), gpu=gpu or int4, half_experts=gpu)
        if int4:
            from aurora2_work.int4 import prepare_int4, quantize_experts
            prepare_int4(model)
        shapes = model.state_shapes(cache)
        description = "int8 per-row routed experts, float32 shared weights and activations"
        graph = tmp / "export.tflite"
        if gpu:
            from gpu_export import export_gpu
            export_gpu(model, prefill, cache, graph, quantize_dense=True)
        else:
            export_graph(model, prefill, cache, graph)
        del model
        if int4:
            qat_embedding = args.source_id == AURORA2_QAT
            floor = quantize_experts(graph, tmp / "dynamic.tflite", cfg, qat_embedding=qat_embedding)
            graph.unlink()
            graph = tmp / "dynamic.tflite"
            description = "dynamic blockwise-32 int4 expert FCs, channelwise int8 dense layers, float32 activations"
            if qat_embedding:
                description += ", blockwise-32 int4 token embedding (min/max)"
        if args.recipe == "int8" and cfg["model_type"] == "aurora2":
            from convert_nanbeige import quantize
            quantize(graph, tmp / "dynamic.tflite")
            graph.unlink()
            graph = tmp / "dynamic.tflite"
            description = "int8 per-row routed experts and dynamic int8 dense layers, float32 activations"
        if gpu:
            description = "float16 routed experts, dynamic int8 dense layers, float32 activations"
        pack(snapshot, graph, shapes, cache, gen, template, tmp, tmp / bundle.name, add_start, gpu=gpu)
        graph.unlink()
        digest = verify_tokenizer(tmp / bundle.name, snapshot / "tokenizer.json")
        (tmp / bundle.name).replace(bundle)
    record = dict(prefill=[prefill], cache=cache, template=proof, tokenizer_sha256=digest,
                  quantization=description)
    if int4:
        record["int4_scale_floor"] = floor
    (args.out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{bundle.name} {bundle.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()

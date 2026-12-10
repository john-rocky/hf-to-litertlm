"""Convert a vetted Aurora2.5 snapshot into an int8 LiteRT-LM bundle."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "nanbeige_work")]
from chat_template_dual import prove
from remote_code import RECIPES, author_template


def pack(snapshot, graph, shapes, cache, gen, template, tmp, output):
    from litert_lm_builder import LitertLmFileBuilder, TfLiteModelType
    from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em, llm_metadata_pb2

    md = llm_metadata_pb2.LlmMetadata(max_num_tokens=cache, jinja_prompt_template=template)
    md.llm_model_type.generic_model.SetInParent()
    md.start_token.token_ids.ids.append(gen["bos_token_id"])
    md.pad_token.token_ids.ids.append(gen["pad_token_id"])
    end = gen["eos_token_id"]
    for token in end if isinstance(end, list) else [end]:
        md.stop_tokens.add().token_ids.ids.append(token)
    md.suppress_tokens.ids.extend(gen.get("suppress_tokens", []))
    ex = em.ExecutorMetadata()
    for name in shapes:
        b = ex.llm_executor_metadata.state_buffers.add()
        io = f"kv_cache_{name}"
        b.prefill_input_name = b.decode_input_name = b.prefill_output_name = b.decode_output_name = io
        b.type = (em.StateBuffer.TYPE_GLOBAL_KEY_CACHE if name.startswith("k_")
                  else em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE)
        b.policy = em.StateBuffer.POLICY_DEFAULT
        b.sequence_axis, b.maximum_sequence_length = 2, cache
    (tmp / "llm.pb").write_bytes(md.SerializeToString())
    (tmp / "executor.pb").write_bytes(ex.SerializeToString())
    builder = LitertLmFileBuilder()
    builder.add_llm_metadata(str(tmp / "llm.pb"))
    builder.add_executor_metadata(str(tmp / "executor.pb"))
    builder.add_hf_tokenizer(str(snapshot / "tokenizer.json"))
    builder.add_tflite_model(str(graph), TfLiteModelType.PREFILL_DECODE, prefer_activation_type="fp32")
    with output.open("wb") as f:
        builder.build(f)


def main():
    from transformers import AutoTokenizer
    from aurora_model import load
    from convert_nanbeige import export_graph, verify_tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--recipe", choices=["int8"], default="int8")
    ap.add_argument("--name", default="Aurora2.5-400M-A20M-SFT")
    args = ap.parse_args()
    snapshot = args.snapshot
    rc = RECIPES["aurora2_5"]
    cfg = json.loads((snapshot / "config.json").read_text())
    for key, expected in rc.requires.items():
        if cfg.get(key) != expected:
            ap.error(f"unsupported config value for {key}: {cfg.get(key)!r}")
    names = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    author = author_template(names, lambda n: (snapshot / n).read_text())
    if author is None or hashlib.sha256(author.encode()).hexdigest() != rc.template_sha256:
        ap.error("unsupported chat template")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False)
    gen = json.loads((snapshot / "generation_config.json").read_text())
    if gen["bos_token_id"] != tokenizer.bos_token_id or gen.get("do_sample"):
        ap.error("expected the tokenizer's BOS and greedy generation")
    proof, template = prove(author, tokenizer=tokenizer, start_token=tokenizer.bos_token)
    if not proof["pass"]:
        ap.error(proof["reason"])

    prefill, cache = 4, cfg["max_position_embeddings"]
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = args.out / f"{args.name}_{args.recipe}.litertlm"
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        tmp = Path(work)
        model = load(snapshot, quantized=True)
        shapes = model.state_shapes(cache)
        # The expert banks hold 392M of 399M parameters. Keep the small shared
        # path, router and tied embeddings at source precision.
        export_graph(model, prefill, cache, tmp / "int8.tflite")
        del model
        pack(snapshot, tmp / "int8.tflite", shapes, cache, gen, template, tmp, tmp / bundle.name)
        (tmp / "int8.tflite").unlink()
        digest = verify_tokenizer(tmp / bundle.name, snapshot / "tokenizer.json")
        (tmp / bundle.name).replace(bundle)
    record = dict(prefill=[prefill], cache=cache, template=proof, tokenizer_sha256=digest,
                  quantization="int8 per-row routed experts, float32 shared weights and activations")
    (args.out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{bundle.name} {bundle.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()

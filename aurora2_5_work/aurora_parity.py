"""Compare all logits at each prompt position against the pinned upstream float32 model.

Run source SNAPSHOT logits.pt, export SNAPSHOT float.tflite, then
compare float.tflite logits.pt. Only source needs the vetted upstream Python files.
For Aurora2, give source the pinned --source-id ORG/MODEL@REVISION.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "nanbeige_work")]
from remote_code import RECIPES, aurora2_recipe, author_template, vet

PROMPTS = ("The capital of France is", "How much is 17 plus 25?", "Bonjour, je m'appelle")


def load_source(snapshot, source_id):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads((snapshot / "config.json").read_text())
    rc = aurora2_recipe(source_id) if cfg["model_type"] == "aurora2" else RECIPES["aurora2_5"]
    blobs = {}
    for name in rc.code_blobs:
        data = (snapshot / name).read_bytes()
        blobs[name] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    names = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    template = author_template(names, lambda n: (snapshot / n).read_text())
    vet(cfg["model_type"], cfg, blobs, "text-generation", template, source_id)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False)
    config = AutoConfig.from_pretrained(snapshot, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, config=config, dtype=torch.float32, trust_remote_code=True)
    return tokenizer, model.eval()


def save_reference(snapshot, path, source_id=None):
    tokenizer, model = load_source(snapshot, source_id)
    rows = []
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        logits = model(torch.tensor([ids]), use_cache=False).logits[0]
        rows.append((ids, logits.contiguous()))
        print(f"{prompt!r} positions={len(ids)} vocab={logits.shape[-1]}")
    torch.save(rows, path)


def export_float(snapshot, output, gpu=False):
    from aurora2_5_work.aurora_model import load
    from convert_nanbeige import export_graph

    model = load(snapshot, quantized=False, gpu=gpu)
    if gpu:
        from gpu_export import export_gpu
        export_gpu(model, 4, model.cfg["max_position_embeddings"], output, quantize_dense=False)
    else:
        export_graph(model, 4, 64, output)


def run_prompt(decode, prefill, ids, partial=False):
    import numpy as np

    state = {k: np.zeros(d["shape"], dtype=d["dtype"])
             for k, d in decode.get_input_details().items() if k.startswith("kv_cache_")}
    cache = decode.get_input_details()["mask"]["shape"][-1]
    bucket = prefill.get_input_details()["tokens"]["shape"][1] if prefill else 1
    # Leave at least one token for decode, the only signature that returns logits.
    start_decode = (len(ids) - 1) // bucket * bucket if prefill else 0
    if partial:
        # End on a partial prefill so padded token IDs cannot enter the n-gram history.
        start_decode = max(1, start_decode - 1)
    outputs = []
    pos = 0
    while pos < len(ids):
        use_prefill = pos < start_decode
        length = bucket if use_prefill else 1
        count = min(start_decode - pos, length) if use_prefill else 1
        positions = np.zeros(length, dtype=np.int32)
        positions[:count] = np.arange(pos, pos + count)
        tokens = np.full((1, length), 2, dtype=np.int32)
        tokens[0, :count] = ids[pos:pos + count]
        mask = np.where(np.arange(cache) > positions[:, None], -1e30, 0).astype(np.float32)
        state = (prefill if use_prefill else decode)(
            tokens=tokens, input_pos=positions, mask=mask[None, None],
            **state)
        if not use_prefill:
            outputs.append(torch.from_numpy(state.pop("logits")[0, 0]))
        pos += count
    return torch.stack(outputs), start_decode


def compare(graph, path):
    from ai_edge_litert.interpreter import Interpreter

    runtime = Interpreter(model_path=str(graph), num_threads=4)
    decode = runtime.get_signature_runner("decode")
    prefill = runtime.get_signature_runner("prefill_4")
    rows = torch.load(path, weights_only=True)
    passed = True
    modes = [("decode", None, False), ("prefill+decode", prefill, False)]
    if "kv_cache_history" in decode.get_input_details():
        modes.append(("padded-prefill+decode", prefill, True))
    for prompt, (ids, reference) in zip(PROMPTS, rows, strict=True):
        for mode, runner, partial in modes:
            actual, first = run_prompt(decode, runner, ids, partial)
            ref = reference[first:]
            delta = (actual - ref).abs()
            matches = int((actual.argmax(-1) == ref.argmax(-1)).sum())
            cosine = float(torch.nn.functional.cosine_similarity(actual, ref).min())
            print(f"{mode} {prompt!r} argmax {matches}/{len(ref)}, max abs {delta.max():.6g}, "
                  f"mean abs {delta.mean():.6g}, min cosine {cosine:.8f}")
            passed &= matches == len(ref) and cosine >= 0.999
    return passed


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("source", "export", "compare"))
    parser.add_argument("model", type=Path, help="local snapshot, or .tflite for compare")
    parser.add_argument("file", type=Path, help="reference logits, or output .tflite for export")
    parser.add_argument("--source-id", help="pinned repo@revision used by source")
    parser.add_argument("--gpu", action="store_true", help="export the GPU graph with float32 weights")
    args = parser.parse_args()
    if args.mode == "source":
        save_reference(args.model, args.file, args.source_id)
    elif args.mode == "export":
        export_float(args.model, args.file, args.gpu)
    else:
        sys.exit(0 if compare(args.model, args.file) else 1)


if __name__ == "__main__":
    main()

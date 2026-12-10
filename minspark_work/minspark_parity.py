"""Run the reviewed author's Python on CPU and measure the medium-effort float32 decoder.

python minspark_work/minspark_parity.py SNAPSHOT REPO@SHA OUTPUT_DIR
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from transformers import AutoTokenizer

from convert_minspark import PREFILL, export_graph
from minspark_model import load
from remote_code import author_template, vet
from verify_continuation import NEW_TOKENS, OPENINGS


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def decode_positions(graph, author, prompts):
    it = Interpreter(model_path=str(graph), num_threads=torch.get_num_threads())
    decode = it.get_signature_runner("decode")
    details = decode.get_input_details()
    positions = np.arange(details["mask"]["shape"][-1])
    rows = []
    for prompt, ids in prompts:
        ref = author(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
        state = {k: np.zeros(d["shape"], d["dtype"]) for k, d in details.items() if k.startswith("kv_cache_")}
        got = []
        for i, token in enumerate(ids):
            mask = np.where(positions <= i, 0, -1.e30).astype(np.float32).reshape(1, 1, 1, -1)
            state = decode(tokens=np.array([[token]], np.int32), input_pos=np.array([i], np.int32),
                           mask=mask, **state)
            got.append(torch.from_numpy(state.pop("logits")[0, 0]))
        logits = torch.stack(got)
        rows.append(dict(prompt=prompt, ids=ids, source_top=ref.argmax(-1).tolist(),
                         graph_top=logits.argmax(-1).tolist(), max_abs_diff=(ref - logits).abs().max().item()))
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("source", help="pinned repo@revision")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    snap = args.snapshot.resolve()
    cfg = json.loads((snap / "config.json").read_text())
    names = {p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()}
    template = author_template(names, lambda n: (snap / n).read_text())
    vet("minspark", cfg, {p.name: git_blob(p) for p in snap.glob("*.py")}, "text-generation", template, args.source)
    # Only this measurement tool imports the reviewed local model code.
    sys.path.insert(0, str(snap))
    from modeling_minspark import MinSparkConfig, MinSparkForCausalLM
    author, info = MinSparkForCausalLM.from_pretrained(snap, config=MinSparkConfig.from_pretrained(snap),
                                                       dtype=torch.float32, output_loading_info=True)
    if any(info.values()):
        raise ValueError(f"incomplete author weight load: {info}")
    author.eval()
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
    start = cfg["doc_mask_eos"]
    eos = author.generation_config.eos_token_id
    prompts = []
    for opening in OPENINGS:
        ids = tok.encode(opening, add_special_tokens=False)
        # generate() inserts EOS internally. Record all positions used in prefill.
        new = author.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=NEW_TOKENS)[0, len(ids):].tolist()
        prompts.append(dict(prompt=opening, source_prompt_ids=[start] + ids, source_generated_ids=new,
                            source_text=tok.decode([t for t in new if t != eos])))
    ref = dict(kind="continuation_reference", source=args.source, dtype="float32", device="cpu",
               new_tokens=NEW_TOKENS, stop=[eos], prompts=prompts)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reference.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False) + "\n")

    # Exercise the document boundary inside a sequence as well as at its start.
    texts = [OPENINGS[0], OPENINGS[4], "Once upon a time<eos>A new story began"]
    examples = [(s, [start] + tok.encode(s, add_special_tokens=False)) for s in texts]
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        graph = Path(work) / "float.tflite"
        export_graph(load(snap), PREFILL, cfg["max_seq_len"], graph)
        rows = decode_positions(graph, author, examples)
    (args.out / "parity.json").write_text(json.dumps(dict(source=args.source, prompts=rows), indent=2) + "\n")
    for row in rows:
        print(f"{row['prompt']!r}: {len(row['ids'])} positions, max |logit difference| {row['max_abs_diff']:.3g}")
    return 0 if all(r["source_top"] == r["graph_top"] and np.isfinite(r["max_abs_diff"]) for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

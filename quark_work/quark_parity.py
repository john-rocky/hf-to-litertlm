"""Compare the float32 LiteRT prefill/decode graph with the reviewed author's PyTorch model.

Run with a local snapshot including both pinned Python files. Pass --graph to
measure an existing float32 export, or let the script export one temporarily.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from remote_code import RECIPES, author_template, vet


def references(snapshot):
    from transformers import AutoTokenizer
    cfg = json.loads((snapshot / "config.json").read_text())
    blobs = {}
    for name in RECIPES["quark"].code_blobs:
        raw = (snapshot / name).read_bytes()
        blobs[name] = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    template = author_template({p.name for p in snapshot.iterdir()}, lambda n: (snapshot / n).read_text())
    vet("quark", cfg, blobs, "text-generation", template)
    # Load the two reviewed modules locally. No dynamic tokenizer or other repo code is needed.
    for name in ("configuration_quark", "modeling_quark"):
        spec = importlib.util.spec_from_file_location(name, snapshot / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    model = sys.modules["modeling_quark"].QuarkForCausalLM.from_pretrained(
        snapshot, dtype=torch.float32, attn_implementation="eager").eval()
    tok = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False)
    prompts = {"capital": "What is the capital of Japan?", "arithmetic": "What is 17 plus 25?",
               "opposite": "What is the opposite of hot?",
               "window": "blue " * cfg["sliding_window"] + "What color was repeated?"}
    prompts["cache_end"] = "blue " * 1024
    rows = {}
    for label, prompt in prompts.items():
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      tokenize=True, return_dict=False)
        if label == "cache_end":
            ids = ids[:1024]
        else:
            # Include teacher-forced reply tokens as well as the generation prefix.
            ids += tok.encode("The answer is", add_special_tokens=False)
        # Decode the three short prompts from position zero. The two long
        # cases exercise prefill and compare the six following decode steps.
        keep = 6 if label in ("window", "cache_end") else len(ids)
        logits = model(torch.tensor([ids]), use_cache=False, logits_to_keep=keep).logits[0].detach()
        rows[label] = ids, logits
    return rows


def compare(graph, rows):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(graph), num_threads=int(os.environ.get("OMP_NUM_THREADS", 4)))
    prefill_name, = (n for n in it.get_signature_list() if n.startswith("prefill_"))
    prefill, decode = it.get_signature_runner(prefill_name), it.get_signature_runner("decode")
    width = int(prefill_name.split("_")[1])
    desc = decode.get_input_details()
    cache = desc["mask"]["shape"][-1]
    passed = True
    for label, (ids, ref) in rows.items():
        states = {n: np.zeros(d["shape"], d["dtype"]) for n, d in desc.items() if n.startswith("kv_cache_")}
        if len(ids) > cache:
            raise ValueError(f"{label} needs {len(ids)} positions (cache {cache})")

        def step(run, start, tokens, size):
            pos = np.zeros(size, np.int32)
            pos[:len(tokens)] = np.arange(start, start + len(tokens))
            mask = np.where(np.arange(cache) <= pos[:, None], 0, -1.e30).astype(np.float32)
            padded = np.full((1, size), 1, np.int32)
            padded[0, :len(tokens)] = tokens
            return run(tokens=padded, input_pos=pos, mask=mask[None, None], **states)

        # Include a partially padded prefill before decode to check the conv history.
        end = len(ids) - len(ref)
        start = 0
        if label == "cache_end":
            # Start the next prefill off the chunk boundary (as in multi-turn chat).
            # The last padded call then extends past the cache before the six decodes.
            start = min(3, width)
            states = step(prefill, 0, ids[:start], width)
        for start in range(start, end, width):
            states = step(prefill, start, ids[start:min(start + width, end)], width)
        actual = []
        for start in range(end, len(ids)):
            states = step(decode, start, ids[start:start + 1], 1)
            actual.append(torch.from_numpy(states.pop("logits")[0, 0]))
        actual = torch.stack(actual)
        err = (actual - ref).abs()
        same = (actual.argmax(-1) == ref.argmax(-1)).sum().item()
        cos = torch.nn.functional.cosine_similarity(actual, ref).min().item()
        print(f"{label}: tokens {len(ids)}, argmax {same}/{len(ref)}, max abs {err.max():.6g}, "
              f"mean abs {err.mean():.6g}, min cosine {cos:.8f}", flush=True)
        passed &= same == len(ref) and cos >= 0.999 and err.max().item() < 0.005
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--graph", type=Path, help="existing float32 prefill/decode .tflite")
    a = p.parse_args()
    with torch.inference_mode():
        rows = references(a.snapshot)
    if a.graph:
        return compare(a.graph, rows)
    from convert_quark import export_graph, load
    with tempfile.TemporaryDirectory() as work:
        graph = Path(work) / "float.tflite"
        export_graph(load(a.snapshot, 1024), 16, 1024, graph)
        return compare(graph, rows)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

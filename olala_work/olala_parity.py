"""Measure Olala prompt logits in separate processes, on the same token IDs.

source requires a local, pinned copy of the author Python and einops. writer
checks the float32 exported program. float-graph writes its LiteRT decode
signature. tflite checks that signature against the same source logits.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from remote_code import RECIPES, author_template, vet

PROMPTS = ("The capital of France is", "How much is 17 plus 25?", "Bonjour, je m'appelle")


def source(snapshot, output, source_id=None, continuations=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    blobs = {}
    for name in RECIPES["olala"].code_blobs:
        data = (snapshot / name).read_bytes()
        blobs[name] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    names = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    template = author_template(names, lambda name: (snapshot / name).read_text(), source_id)
    cfg = json.loads((snapshot / "config.json").read_text())
    vet("olala", cfg, blobs, "text-generation", template, source_id)
    os.environ.update(OLALA_TORCH_MAMBA3="1", OLALA_TORCH_MOE="1", OLALA_ATTN_IMPL="eager")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32, trust_remote_code=True).eval()
    rows = []
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        y = model(torch.tensor([ids]), use_cache=False).logits[0].detach()
        rows.append((ids, y.contiguous()))
        print(f"{prompt!r} {len(ids)} positions, final argmax {int(y[-1].argmax())}", flush=True)
    torch.save(rows, output)
    if continuations:
        from source_reference import stop_ids
        from verify_continuation import NEW_TOKENS, OPENINGS

        gen = json.loads((snapshot / "generation_config.json").read_text())
        stop = stop_ids(gen, cfg, tokenizer.eos_token_id)
        prompts = []
        for prompt in OPENINGS:
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            result = model.generate(torch.tensor([ids]), do_sample=False, use_cache=True,
                                    eos_token_id=stop, pad_token_id=gen["pad_token_id"],
                                    max_new_tokens=NEW_TOKENS)
            new = result[0, len(ids):].tolist()
            text = tokenizer.decode([token for token in new if token not in stop])
            prompts.append(dict(prompt=prompt, source_prompt_ids=ids, source_generated_ids=new, source_text=text))
            print(f"{prompt!r} -> {text!r}", flush=True)
        reference = dict(source=source_id, kind="continuation_reference", dtype="float32", device="cpu",
                         new_tokens=NEW_TOKENS, stop=stop, prompts=prompts)
        continuations.write_text(json.dumps(reference, indent=2, ensure_ascii=False) + "\n")


def writer(snapshot, rows):
    from olala_model import Signature, load, inputs
    model = load(snapshot, quantize_experts=False)
    # Check the actual float32 ExportedProgram used for lowering.
    kwargs = inputs(model, 1, 64)
    decode = torch.export.export(Signature(model, True).eval(), (), kwargs=kwargs, strict=False).module()
    for ids, reference in rows:
        kwargs = inputs(model, 1, 64)
        state = kwargs["kv_cache"]
        actual = []
        for pos, token in enumerate(ids):
            kwargs["tokens"].fill_(token)
            kwargs["input_pos"].fill_(pos)
            kwargs["mask"][..., pos + 1:] = -1e30
            kwargs["mask"][..., :pos + 1] = 0
            out = decode(**dict(kwargs, kv_cache=state))
            state = out["kv_cache"]
            actual.append(out["logits"][0, 0])
        yield torch.stack(actual), reference


def tflite(graph, rows):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    interpreter = Interpreter(model_path=str(graph), num_threads=int(os.getenv("OMP_NUM_THREADS", 8)))
    run = interpreter.get_signature_runner("decode")
    for ids, reference in rows:
        args = {k: np.zeros(v["shape"], dtype=v["dtype"]) for k, v in run.get_input_details().items()}
        actual = []
        for pos, token in enumerate(ids):
            args["tokens"].fill(token)
            args["input_pos"].fill(pos)
            args["mask"].fill(0)
            args["mask"][..., pos + 1:] = -1e30
            out = run(**args)
            actual.append(torch.from_numpy(out.pop("logits")[0, 0]))
            args.update(out)
        yield torch.stack(actual), reference


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["source", "writer", "float-graph", "tflite"])
    p.add_argument("model", type=Path, help="local snapshot or decode .tflite")
    p.add_argument("reference", type=Path, help="logits file written by source, or the output TFLite file for float-graph")
    p.add_argument("--source-id", help="repo@revision for a revision-specific recipe")
    p.add_argument("--continuations", type=Path, help="also measure raw-text reference rows in source mode")
    a = p.parse_args()
    if a.mode == "source":
        source(a.model, a.reference, a.source_id, a.continuations)
        return
    if a.mode == "float-graph":
        from convert_olala import graph
        from olala_model import load
        graph(load(a.model, quantize_experts=False), None, 64, a.reference)
        return
    rows = torch.load(a.reference, weights_only=True)
    passed = True
    for prompt, (actual, ref) in zip(PROMPTS, (writer if a.mode == "writer" else tflite)(a.model, rows), strict=True):
        delta = (actual - ref).abs()
        equal = (actual.argmax(-1) == ref.argmax(-1)).sum().item()
        cosine = torch.nn.functional.cosine_similarity(actual, ref).min().item()
        print(f"{prompt!r} argmax {equal}/{len(ref)}, max abs {delta.max():.6g}, "
              f"mean abs {delta.mean():.6g}, min cosine {cosine:.8f}", flush=True)
        passed &= equal == len(ref) and cosine >= 0.999
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

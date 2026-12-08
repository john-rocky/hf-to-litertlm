#!/usr/bin/env python3
"""raon_parity.py SNAPSHOT REFERENCE_DIR OUT_DIR [--questions 0,1] [--steps 64] [--window 16]

raon_ext.py (the static writer, PyTorch, float32) against the author's model,
read from raon_reference.py's records (reference.json and logits_<n>.pt): the author's code is not loaded here.
  - teacher-forced logits on every prompt position, the prompt fed in prefill windows of --window rows the way
    LiteRT-LM drives the graph (the last window padded with position 0): max |author - writer| and argmax agreement;
  - greedy decoding from there (prefill windows over the prompt but its last token, then decode steps) for --steps
    tokens: the ids against the author's reply ids.
Writes OUT_DIR/parity.json.
"""
import argparse
import importlib.util
import json
import os
import sys
import time


import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("raon_ext", os.path.join(HERE, "raon_ext.py"))
oe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oe)


def causal_mask(input_pos, cache):
  t = input_pos.shape[0]
  ok = torch.arange(cache).reshape(1, cache) <= input_pos.reshape(t, 1)
  return torch.where(ok, 0.0, -0.7 * torch.finfo(torch.float32).max).reshape(1, 1, t, cache)


def window(ids, start, t):
  n = len(ids)
  tok = torch.tensor([ids + [0] * (t - n)], dtype=torch.int32)
  pos = torch.tensor([start + i for i in range(n)] + [0] * (t - n), dtype=torch.int32)
  return tok, pos


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("snap")
  ap.add_argument("ref_dir")
  ap.add_argument("out")
  ap.add_argument("--questions", default="0,1")
  ap.add_argument("--steps", type=int, default=64)
  ap.add_argument("--window", type=int, default=16)
  ap.add_argument("--cache", type=int, default=1024)
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  cfg = json.load(open(os.path.join(a.snap, "config.json")))
  ref = json.load(open(os.path.join(a.ref_dir, "reference.json")))
  t0 = time.time()
  model = oe.RaonStatic(cfg, [a.window]).eval()
  oe.load(model, a.snap)
  load_s = round(time.time() - t0)
  print(f"writer loaded in {load_s} s", flush=True)
  rows = []
  for qi in [int(x) for x in a.questions.split(",")]:
    r = ref["prompts"][qi]
    ids = r["prompt_ids"]
    want_logits = torch.load(os.path.join(a.ref_dir, f"logits_{qi}.pt"))
    state = {k: torch.zeros(v) for k, v in model.state_shapes(a.cache).items()}
    got_logits = []
    t1 = time.time()
    with torch.no_grad():
      for s in range(0, len(ids), a.window):
        tok, pos = window(ids[s:s + a.window], s, a.window)
        out = model.run(tok, pos, causal_mask(pos, a.cache), state, decode=False, all_logits=True)
        got_logits.append(out["logits"][0, :min(a.window, len(ids) - s)])
        # the window's states; a second pass for the greedy below starts from scratch
        state = out["kv_cache"]
    got_logits = torch.cat(got_logits, 0)
    diff = (got_logits - want_logits).abs().max().item()
    agree = (got_logits.argmax(-1) == want_logits.argmax(-1)).float().mean().item()
    t_tf = round(time.time() - t1)
    # greedy: prefill all but the last prompt token, then decode
    state = {k: torch.zeros(v) for k, v in model.state_shapes(a.cache).items()}
    body, cur, p = ids[:-1], ids[-1], len(ids) - 1
    new = []
    t1 = time.time()
    with torch.no_grad():
      for s in range(0, len(body), a.window):
        tok, pos = window(body[s:s + a.window], s, a.window)
        state = model.run(tok, pos, causal_mask(pos, a.cache), state, decode=False)["kv_cache"]
      for _ in range(min(a.steps, len(r["reply_ids"]))):
        pos = torch.tensor([p], dtype=torch.int32)
        out = model.run(torch.tensor([[cur]], dtype=torch.int32), pos, causal_mask(pos, a.cache), state, decode=True)
        state = out["kv_cache"]
        cur = int(out["logits"][0, -1].argmax())
        new.append(cur)
        p += 1
    want = r["reply_ids"][:len(new)]
    first = next((i for i, (x, y) in enumerate(zip(new, want)) if x != y), None)
    rows.append({"label": r["label"], "prompt_tokens": len(ids), "max_abs_logit_diff": diff, "argmax_agreement": agree,
                 "greedy_steps": len(new), "greedy_identical": new == want, "first_divergence": first,
                 "teacher_forced_seconds": t_tf, "greedy_seconds": round(time.time() - t1)})
    print(json.dumps(rows[-1]), flush=True)
    json.dump({"window": a.window, "cache": a.cache, "load_seconds": load_s,
               "prompts": rows}, open(os.path.join(a.out, "parity.json"), "w"), indent=1)
  print("PARITY_DONE")
  return 0


if __name__ == "__main__":
  sys.exit(main())

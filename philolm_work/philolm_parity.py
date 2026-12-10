#!/usr/bin/env python3
"""philolm_parity.py SNAPSHOT OUT_DIR [--cache 4096] [--long-new-tokens 48]

THIS RUNS THE REPO'S PYTHON: it imports the snapshot's model.py and decode.py (the files modeling_philolm.py
wraps) to build the author's model. Read them first and run this only on a machine meant for that.
convert_philolm.py never does this.

Checks philolm_ext.py (the static writer, in PyTorch, float32, before any conversion) against the author's model on
scripts/verify_continuation.py's eight openings and on two long texts (past the 256-token local window and across
several 128-token prefill windows). Each prompt is `[0] + ids`, as the author's generate.py starts a text:
  - teacher-forced logits on every prompt position: max |author - writer| and argmax agreement;
  - greedy decoding the way LiteRT-LM drives the graph (prefill windows of 128 over the prompt but its last token,
    then decode steps from the last token on) against the author's cached Decoder (decode.py, what
    modeling_philolm.py runs for one sequence) and against the author's full forward pass at every step: the token
    ids must be identical.
Writes OUT_DIR/parity.json and OUT_DIR/reference_continuation.json: the author's greedy continuations of the eight
openings in the rows scripts/verify_continuation.py --reference reads. Exit 0 = identical ids everywhere.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from verify_continuation import NEW_TOKENS, OPENINGS  # noqa: E402

_spec = importlib.util.spec_from_file_location("philolm_ext", os.path.join(HERE, "philolm_ext.py"))
pe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe)

T = 128
LONG = {"long_6x": " ".join(OPENINGS * 6), "long_10x": "\n\n".join(OPENINGS * 10)}


def author_modules(snap):
  sys.path.insert(0, snap)
  import decode  # noqa: E402  pylint: disable=import-outside-toplevel
  import model  # noqa: E402  pylint: disable=import-outside-toplevel
  return model, decode


def causal_mask(input_pos, cache):
  t = input_pos.shape[0]
  cols = torch.arange(cache).reshape(1, cache)
  ok = cols <= input_pos.reshape(t, 1)
  return torch.where(ok, 0.0, -0.7 * torch.finfo(torch.float32).max).reshape(1, 1, t, cache)


def zero_state(model, cache):
  return {k: torch.zeros(v) for k, v in model.state_shapes(cache).items()}


def window(ids, start):
  n = len(ids)
  tok = torch.tensor([ids + [pe.PAD_ID] * (T - n)], dtype=torch.int32)
  pos = torch.tensor([start + i for i in range(n)] + [0] * (T - n), dtype=torch.int32)
  return tok, pos


def writer_logits(model, ids, cache):
  """Teacher-forced logits for every prompt position, prefill window by prefill window."""
  state, out = zero_state(model, cache), []
  for s in range(0, len(ids), T):
    chunk = ids[s:s + T]
    tok, pos = window(chunk, s)
    res = model.run(tok, pos, causal_mask(pos, cache), state, decode=False, all_logits=True)
    state = res["kv_cache"]
    out.append(res["logits"][0, :len(chunk)])
  return torch.cat(out)


def writer_greedy(model, prompt, stop, max_new, cache):
  state = zero_state(model, cache)
  body, last = prompt[:-1], prompt[-1]
  for s in range(0, len(body), T):
    tok, pos = window(body[s:s + T], s)
    state = model.run(tok, pos, causal_mask(pos, cache), state, decode=False)["kv_cache"]
  cur, p, new = last, len(prompt) - 1, []
  for _ in range(max_new):
    pos = torch.tensor([p], dtype=torch.int32)
    out = model.run(torch.tensor([[cur]], dtype=torch.int32), pos, causal_mask(pos, cache), state, decode=True)
    state = out["kv_cache"]
    cur = int(out["logits"][0, -1].argmax())
    new.append(cur)
    p += 1
    if cur in stop:
      break
  return new


def author_greedy_cached(dec_mod, author, prompt, stop, max_new):
  d = dec_mod.Decoder(author)
  logits = d.prefill(prompt)
  new = []
  for _ in range(max_new):
    cur = int(logits.argmax())
    new.append(cur)
    if cur in stop:
      break
    logits = d.step(cur)
  return new


def author_greedy_full(author, prompt, stop, max_new):
  ids, new = list(prompt), []
  for _ in range(max_new):
    cur = int(author(torch.tensor([ids]), last_only=True)[0, -1].argmax())
    new.append(cur)
    if cur in stop:
      break
    ids.append(cur)
  return new


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("snap")
  ap.add_argument("out")
  ap.add_argument("--cache", type=int, default=4096)
  ap.add_argument("--long-new-tokens", type=int, default=48)
  a = ap.parse_args()
  from safetensors.torch import load_file
  from transformers import AutoTokenizer
  os.makedirs(a.out, exist_ok=True)
  torch.manual_seed(0)
  snap = os.path.abspath(a.snap)
  cfg = json.load(open(os.path.join(snap, "config.json")))
  gen = json.load(open(os.path.join(snap, "generation_config.json")))
  stop = sorted({int(e) for e in (gen.get("eos_token_id"), cfg.get("eos_token_id")) if e is not None})
  tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
  start = [tok.bos_token_id]
  assert start == [pe.EOS], start

  model_mod, dec_mod = author_modules(snap)
  author = model_mod.Transformer(cfg["model"], cfg["vocab_size"])
  author.load_state_dict(load_file(os.path.join(snap, "model.safetensors")))
  author.eval()
  writer = pe.PhiloLMStatic(cfg, [T], a.cache).eval()
  pe.load(writer, snap)

  cases = [(p, p, NEW_TOKENS) for p in OPENINGS] + [(k, v, a.long_new_tokens) for k, v in LONG.items()]
  rows, ref_rows = [], []
  with torch.no_grad():
    for label, text, budget in cases:
      ids = start + tok.encode(text, add_special_tokens=False)
      ref = author(torch.tensor([ids]))[0].float()
      got = writer_logits(writer, ids, a.cache)
      diff = (ref - got).abs().max().item()
      agree = (ref.argmax(-1) == got.argmax(-1)).float().mean().item()
      t0 = time.time()
      cached = author_greedy_cached(dec_mod, author, ids, stop, budget)
      full = author_greedy_full(author, ids, stop, budget)
      t_a = time.time() - t0
      t0 = time.time()
      w_new = writer_greedy(writer, ids, stop, budget, a.cache)
      t_w = time.time() - t0
      row = {"label": label[:40], "prompt_tokens": len(ids), "max_abs_logit_diff": diff, "argmax_agreement": agree,
             "author_cached_equals_full": cached == full, "greedy_identical": w_new == cached == full,
             "new_tokens": len(cached),
             "first_divergence": next((i for i, (x, y) in enumerate(zip(cached, w_new)) if x != y), None),
             "author_text": tok.decode([x for x in cached if x not in stop]),
             "writer_text": tok.decode([x for x in w_new if x not in stop]),
             "author_seconds": round(t_a, 2), "writer_seconds": round(t_w, 2)}
      rows.append(row)
      print(f"{row['label']:40s} {len(ids):4d} tok  diff {diff:.3g}  argmax {agree:.3f}  greedy "
            f"{'==' if row['greedy_identical'] else '!='} ({len(cached)} new, first diff {row['first_divergence']}) "
            f"| {row['author_text'][:60]!r}", flush=True)
      if label in OPENINGS:
        # scripts/verify_continuation.py's references(): the ids generate() returns, the stop ids dropped in the text
        ref_rows.append(dict(prompt=text, source_prompt_ids=ids, source_generated_ids=cached,
                             source_text=tok.decode([t for t in cached if t not in stop], skip_special_tokens=False)))
  ok = all(r["greedy_identical"] for r in rows)
  res = {"snapshot": snap, "dtype": "float32", "torch": torch.__version__, "prefill_window": T, "cache": a.cache,
         "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in rows),
         "min_argmax_agreement": min(r["argmax_agreement"] for r in rows), "greedy_identical_all": ok, "prompts": rows}
  json.dump(res, open(os.path.join(a.out, "parity.json"), "w"), indent=1, ensure_ascii=False)
  json.dump({"kind": "continuation_reference", "dtype": "float32", "device": "cpu",
             "source": "the author's model.py and decode.py, greedy (philolm_work/philolm_parity.py)",
             "new_tokens": NEW_TOKENS, "stop": stop, "prompts": ref_rows},
            open(os.path.join(a.out, "reference_continuation.json"), "w"), indent=1, ensure_ascii=False)
  print(("IDENTICAL" if ok else "NOT IDENTICAL") + f": max |logit diff| {res['max_abs_logit_diff']:.3g}, "
        f"min argmax agreement {res['min_argmax_agreement']:.4f}")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())

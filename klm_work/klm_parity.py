#!/usr/bin/env python3
"""klm_parity.py SNAPSHOT OUT_DIR [--max-new-tokens N] [--cache 2048]

THIS RUNS THE REPO'S PYTHON (trust_remote_code=True) to load the author's KLM: read modeling_klm.py and
configuration_klm.py first and run it only on a machine meant for that. convert_klm.py never does this.

Checks klm_ext.py (the static writer, in PyTorch, fp32, before any conversion) against the author's model on the
eight chat questions of verify_quality.py or the eight raw-text openings of verify_continuation.py:
  - teacher-forced logits on every prompt position (one prefill window): max |author - writer|, argmax agreement;
  - greedy decoding the way LiteRT-LM drives the graph (prefill windows of T over the prompt but its last token,
    then decode steps from the last token on), with generation_config.json's suppress_tokens applied to both,
    against the author's generate(do_sample=False): the token ids must be identical.
Writes OUT_DIR/parity.json and OUT_DIR/reference.json (the author's chat answers or raw continuation IDs).
Exit 0 requires identical greedy IDs on every prompt.
With --graph, also compare the float32 LiteRT decode logits after padded prefill against the author's forward.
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
from verify_quality import QUESTIONS, SUFFIX  # noqa: E402
from verify_continuation import OPENINGS, NEW_TOKENS  # noqa: E402

_spec = importlib.util.spec_from_file_location("klm_ext", os.path.join(HERE, "klm_ext.py"))
ke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ke)

T = 128


def causal_mask(input_pos, cache):
  t = input_pos.shape[0]
  cols = torch.arange(cache).reshape(1, cache)
  ok = cols <= input_pos.reshape(t, 1)
  return torch.where(ok, 0.0, -0.7 * torch.finfo(torch.float32).max).reshape(1, 1, t, cache)


def zero_state(model, cache):
  return {k: torch.zeros(v) for k, v in model.state_shapes(cache).items()}


def window(ids, start):
  """One prefill window: ids padded with the pad id, positions continuing then 0 for pads (the executor's fill)."""
  n = len(ids)
  tok = torch.tensor([ids + [ke.PAD_ID] * (T - n)], dtype=torch.int32)
  pos = torch.tensor([start + i for i in range(n)] + [0] * (T - n), dtype=torch.int32)
  return tok, pos


def writer_greedy(model, prompt, eos, suppress, max_new, cache, state):
  body, last = prompt[:-1], prompt[-1]
  with torch.no_grad():
    for s in range(0, len(body), T):
      tok, pos = window(body[s:s + T], s)
      state = model.run(tok, pos, causal_mask(pos, cache), state, decode=False)["kv_cache"]
    cur, p, new = last, len(prompt) - 1, []
    for _ in range(max_new):
      pos = torch.tensor([p], dtype=torch.int32)
      out = model.run(torch.tensor([[cur]], dtype=torch.int32), pos, causal_mask(pos, cache), state, decode=True)
      state = out["kv_cache"]
      logits = out["logits"][0, -1].clone()
      logits[suppress] = float("-inf")
      cur = int(logits.argmax())
      new.append(cur)
      p += 1
      if cur in eos:
        break
  return new, state


@torch.inference_mode()
def check_graph(path, author, prompts, replies, suppress):
  import numpy as np
  from ai_edge_litert.interpreter import Interpreter
  it = Interpreter(model_path=path, num_threads=torch.get_num_threads())
  prefill = it.get_signature_runner(f"prefill_{T}")
  decode = it.get_signature_runner("decode")
  details = decode.get_input_details()
  cache = int(details["mask"]["shape"][-1])
  state = {n: np.zeros(d["shape"], d["dtype"]) for n, d in details.items() if n.startswith("kv_cache_")}
  rows = []
  for ids, reply in zip(prompts, replies, strict=True):
    # Teacher-force the author's reply and compare every logit used to select a token.
    sequence = ids + reply[:-1]
    ref = author(input_ids=torch.tensor([sequence]), use_cache=False).logits[0, len(ids) - 1:]
    if len(ids) > 1:
      tok, pos = window(ids[:-1], 0)
      state = prefill(tokens=tok.numpy(), input_pos=pos.numpy(), mask=causal_mask(pos, cache).numpy(), **state)
    logits = []
    for i in range(len(ids) - 1, len(sequence)):
      pos = torch.tensor([i], dtype=torch.int32)
      state = decode(tokens=np.array([[sequence[i]]], np.int32), input_pos=pos.numpy(),
                     mask=causal_mask(pos, cache).numpy(), **state)
      logits.append(torch.from_numpy(state.pop("logits")[0, 0]))
    got = torch.stack(logits)
    diff = (got - ref).abs().max().item()
    got[:, suppress] = -torch.inf
    matched = got.argmax(-1).tolist() == reply
    print(f"exported decode: {len(reply)} positions, max |logit diff| {diff:.3g}, greedy IDs match {matched}")
    rows.append(dict(positions=len(reply), max_abs_logit_diff=diff, greedy_identical=matched))
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("snap")
  ap.add_argument("out")
  ap.add_argument("--max-new-tokens", type=int, help="default: 1024 for chat, 12 for raw text")
  ap.add_argument("--cache", type=int, default=2048)
  ap.add_argument("--graph", help="also check this exported float32 prefill_128/decode .tflite")
  a = ap.parse_args()
  from transformers import AutoModelForCausalLM, AutoTokenizer
  os.makedirs(a.out, exist_ok=True)
  torch.manual_seed(0)
  cfg = json.load(open(os.path.join(a.snap, "config.json")))
  gen = json.load(open(os.path.join(a.snap, "generation_config.json")))
  eos = gen.get("eos_token_id", cfg["eos_token_id"])
  eos = set(eos if isinstance(eos, list) else [eos])
  suppress = list(gen.get("suppress_tokens") or [])
  tok = AutoTokenizer.from_pretrained(a.snap, trust_remote_code=False)
  if tok.chat_template is None:
    labels = OPENINGS
    prompts = [tok.encode(text, add_special_tokens=False) for text in OPENINGS]
  else:
    labels = [label for label, _, _ in QUESTIONS]
    messages = [[{"role": "user", "content": q + SUFFIX}] for _, q, _ in QUESTIONS]
    prompts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True, return_dict=False)
               for m in messages]
  if a.max_new_tokens is None:
    a.max_new_tokens = NEW_TOKENS if tok.chat_template is None else 1024
  assert max(len(p) for p in prompts) <= T

  author = AutoModelForCausalLM.from_pretrained(a.snap, trust_remote_code=True, dtype=torch.float32).eval()
  writer = ke.KLMStatic(cfg, [T]).eval()
  ke.load(writer, a.snap)

  rows = []
  replies = []
  raw_reference = []
  # Start each prompt at position zero on the previous prompt's buffers, as when an Engine is reused.
  state = zero_state(writer, a.cache)
  for label, ids in zip(labels, prompts, strict=True):
    with torch.no_grad():
      ref = author(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
      tok_w, pos_w = window(ids, 0)
      got = writer.forward_logits(tok_w, pos_w, causal_mask(pos_w, a.cache), state)[0, :len(ids)]
    diff = (ref - got).abs().max().item()
    agree = (ref.argmax(-1) == got.argmax(-1)).float().mean().item()
    t0 = time.time()
    with torch.no_grad():
      g = author.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=a.max_new_tokens,
                          suppress_tokens=suppress or None, eos_token_id=sorted(eos), pad_token_id=ke.PAD_ID)
    a_new = g[0, len(ids):].tolist()
    replies.append(a_new)
    t_a = time.time() - t0
    t0 = time.time()
    w_new, state = writer_greedy(writer, ids, eos, suppress, a.max_new_tokens, a.cache, state)
    t_w = time.time() - t0
    rows.append({"label": label, "prompt_tokens": len(ids), "max_abs_logit_diff": diff, "argmax_agreement": agree,
                 "greedy_identical": a_new == w_new, "author_tokens": len(a_new), "writer_tokens": len(w_new),
                 "first_divergence": next((i for i, (x, y) in enumerate(zip(a_new, w_new)) if x != y), None),
                 "author_text": tok.decode([x for x in a_new if x not in eos]),
                 "writer_text": tok.decode([x for x in w_new if x not in eos]),
                 "author_seconds": round(t_a, 1), "writer_seconds": round(t_w, 1)})
    r = rows[-1]
    if tok.chat_template is None:
      raw_reference.append(dict(prompt=label, source_prompt_ids=ids, source_generated_ids=a_new,
                                source_text=r["author_text"]))
    print(f"{label:18s} diff {diff:.3g} argmax {agree:.3f} greedy {'==' if r['greedy_identical'] else '!='} "
          f"({r['author_tokens']} / {r['writer_tokens']} tok, first diff {r['first_divergence']}) "
          f"| {r['author_text'][-80:]!r}", flush=True)
  ok = all(r["greedy_identical"] for r in rows)
  res = {"snapshot": os.path.abspath(a.snap), "dtype": "float32", "torch": torch.__version__, "chunk": ke.CHUNK,
         "prefill_window": T, "cache": a.cache, "max_new_tokens": a.max_new_tokens,
         "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in rows), "greedy_identical_all": ok,
         "prompts": rows}
  if a.graph:
    res["exported_decode"] = check_graph(a.graph, author, prompts, replies, suppress)
    ok &= all(r["greedy_identical"] and r["max_abs_logit_diff"] < 0.005 for r in res["exported_decode"])
  json.dump(res, open(os.path.join(a.out, "parity.json"), "w"), indent=1, ensure_ascii=False)
  ref = {"dtype": "float32", "source": "author code (trust_remote_code), greedy, klm_work/klm_parity.py"}
  if tok.chat_template is None:
    ref.update(kind="continuation_reference", device="cpu", new_tokens=a.max_new_tokens,
               stop=sorted(eos), prompts=raw_reference)
  else:
    ref["max_new_tokens"] = a.max_new_tokens
    ref["prompts"] = [{"messages": m, "decoded_text": r["author_text"]} for m, r in zip(messages, rows)]
  with open(os.path.join(a.out, "reference.json"), "w") as f:
    json.dump(ref, f, indent=1, ensure_ascii=False)
    f.write("\n")
  print(("IDENTICAL" if ok else "NOT IDENTICAL") + f": max |logit diff| {res['max_abs_logit_diff']:.3g}")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())

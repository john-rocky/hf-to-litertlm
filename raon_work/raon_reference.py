#!/usr/bin/env python3
"""raon_reference.py SNAPSHOT OUT_DIR [--max-new-tokens 1536] [--questions all|LABEL,...]

THIS RUNS THE REPO'S PYTHON (trust_remote_code=True) to load KRAFTON/Raon-1-nano: read
modeling_raon1_nano.py and configuration_raon1_nano.py first and run it only on a machine meant for that.

The author's model in float32 on CPU, on the chat-rendered 8 questions of scripts/verify_quality.py:
  - its greedy reply (generate(do_sample=False), cache on, the generation_config.json presence penalty switched
    off: the 8-question check decodes plainly greedy), the token ids and the text;
  - the logits at every prompt position (float32; saved as .pt per question) for a later check of a writer.
Writes OUT_DIR/reference.json (verify_quality.py --reference format, plus the prompt and reply ids) and
OUT_DIR/logits_<n>.pt.
"""
import argparse
import json
import os
import sys
import time

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from verify_quality import QUESTIONS, SUFFIX  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("snap")
  ap.add_argument("out")
  ap.add_argument("--max-new-tokens", type=int, default=1536)
  ap.add_argument("--questions", default="all")
  a = ap.parse_args()
  from transformers import AutoModelForCausalLM, AutoTokenizer
  os.makedirs(a.out, exist_ok=True)
  torch.manual_seed(0)
  tok = AutoTokenizer.from_pretrained(a.snap)
  gen = json.load(open(os.path.join(a.snap, "generation_config.json")))
  eos = gen.get("eos_token_id")
  eos = sorted(set(eos if isinstance(eos, list) else [eos]))
  t0 = time.time()
  model = AutoModelForCausalLM.from_pretrained(a.snap, trust_remote_code=True, dtype=torch.float32).eval()
  load_s = round(time.time() - t0)
  pick = None if a.questions == "all" else set(a.questions.split(","))
  rows = []
  for n, (label, q, _) in enumerate(QUESTIONS):
    if pick and label not in pick:
      continue
    msgs = [{"role": "user", "content": q + SUFFIX}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
    ids = list(ids["input_ids"]) if isinstance(ids, dict) else list(ids)
    x = torch.tensor([ids])
    t0 = time.time()
    with torch.no_grad():
      logits = model(input_ids=x, use_cache=False).logits[0].float()
      torch.save(logits, os.path.join(a.out, f"logits_{n}.pt"))
      import copy
      gc = copy.deepcopy(model.generation_config)
      gc.presence_penalty = 0.0
      gc.do_sample, gc.temperature = False, None
      g = model.generate(x, attention_mask=torch.ones_like(x), generation_config=gc, max_new_tokens=a.max_new_tokens,
                         use_cache=True, eos_token_id=eos, pad_token_id=gen.get("pad_token_id"))
    new = g[0, len(ids):].tolist()
    text = tok.decode([t for t in new if t not in eos])
    rows.append({"label": label, "messages": msgs, "prompt_ids": ids, "reply_ids": new, "decoded_text": text,
                 "seconds": round(time.time() - t0)})
    print(f"{label:18s} {len(ids)} prompt, {len(new)} new tokens, {rows[-1]['seconds']} s | {text[-120:]!r}", flush=True)
    json.dump({"model": "KRAFTON/Raon-1-nano", "dtype": "float32",
               "source": "author code (trust_remote_code), greedy without the presence penalty, raon_work/raon_reference.py",
               "max_new_tokens": a.max_new_tokens, "load_seconds": load_s, "torch": torch.__version__,
               "prompts": rows}, open(os.path.join(a.out, "reference.json"), "w"), indent=1, ensure_ascii=False)
  print("REFERENCE_DONE", len(rows))
  return 0


if __name__ == "__main__":
  sys.exit(main())

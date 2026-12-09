"""Float32 reference answers for a Qwen3.5 fast_vlm conversion.

Runs the full HF path (M-RoPE, dynamic-res processor pinned to 512x512 inputs)
greedily on 3 fixtures x 3 prompts, with the SAME think contract as the bundle
(enable_thinking=False -> empty <think> block scaffold). Optionally the 1-D
position ablation (POS1D=1): all M-RoPE channels sequential — what the fast_vlm
runtime contract can express (northmv's fold1d analog; no deepstack here, and
the raster/merge rewrite is numerically exact, so 1-D positions are the ONLY
contract cost).

    MODEL=<snapshot> FIXTURES=<directory> python qwen35vl_work/hf_oracle_gen.py [out.json]
"""
import json
import os
import sys

import torch
from PIL import Image
from fixtures import IMAGES, PROMPTS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-2B")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "hf_oracle.json")
POS1D = os.environ.get("POS1D") == "1"
N_NEW = int(os.environ.get("N_NEW", "64"))
FIXTURES = os.environ.get("FIXTURES", os.path.join(ROOT, "northmv_work", "fixtures"))
IMGS = os.environ.get(
    "FIXTURE_FILES", ",".join(IMAGES)).split(",")
if os.environ.get("PROMPTS_FILE"):
  PROMPTS = json.load(open(os.environ["PROMPTS_FILE"]))

from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

DEVICE = os.environ.get("ORACLE_DEVICE", "cpu")  # "mps" makes the naive
# gated-delta fallback path tractable for long generations; fp32 either way.
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.float32, low_cpu_mem_usage=True,
    attn_implementation="eager").eval().to(DEVICE)
processor = AutoProcessor.from_pretrained(MODEL)
if processor.chat_template is None:
  # Same fallback as scripts/vlm_route.py: the template may live only in tokenizer_config.json.
  processor.chat_template = processor.tokenizer.chat_template
GREEDY = dict(do_sample=False, num_beams=1, repetition_penalty=1.0, top_k=0, top_p=1.0, temperature=1.0)

if os.environ.get("TEXT_REFERENCE"):
  sys.path.insert(0, os.path.join(ROOT, "scripts"))
  from verify_quality import QUESTIONS, SUFFIX
  rows = []
  for _, question, _ in QUESTIONS:
    messages = [{"role": "user", "content": question + SUFFIX}]
    inputs = processor.tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, enable_thinking=False,
        return_dict=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
      out = model.generate(**inputs, max_new_tokens=512, **GREEDY)
    answer = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    rows.append({"messages": messages, "decoded_text": answer})
  with open(os.environ["TEXT_REFERENCE"], "w") as f:
    json.dump({"model": MODEL, "dtype": "float32", "generation": GREEDY, "prompts": rows}, f, indent=2)

if POS1D:
  # All M-RoPE channels = sequential text positions (the fast_vlm contract).
  orig = model.model.get_rope_index

  def seq_rope_index(*a, **kw):
    pos3, delta = orig(*a, **kw)          # pos3 [n_ch, B, S]
    S = pos3.shape[-1]
    seq = torch.arange(S, device=pos3.device).view(1, 1, S).expand_as(pos3)
    return seq.contiguous(), torch.zeros_like(delta)

  model.model.get_rope_index = seq_rope_index

res = {"model": MODEL, "pos1d": POS1D, "n_new": N_NEW, "generation": GREEDY, "cases": []}
for img_name in IMGS:
  im = Image.open(os.path.join(FIXTURES, img_name)).convert("RGB")
  assert im.size == (512, 512), im.size
  for prompt in PROMPTS:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": im},
        {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=False).to(DEVICE)
    with torch.no_grad():
      out = model.generate(**inputs, max_new_tokens=N_NEW, **GREEDY)
    text = processor.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True)
    res["cases"].append({"image": img_name, "prompt": prompt, "text": text})
    print(f"[{img_name} | {prompt}]\n{text}\n", flush=True)

with open(OUT, "w") as f:
  json.dump(res, f, indent=2, ensure_ascii=False)
print("ORACLE_DONE", OUT)

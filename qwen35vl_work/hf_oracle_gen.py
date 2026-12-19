"""Float32 reference answers for a Qwen3.5 fast_vlm conversion.

Run the source model on the same fixed-size photos as the bundle, with
thinking off. POS1D=1 reproduces the reference for older sequential decoders.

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
SIZE = tuple(int(os.environ.get(key, "512")) for key in ("IMG_W", "IMG_H"))
N_NEW = int(os.environ.get("N_NEW", "64"))
FIXTURES = os.environ.get("FIXTURES", os.path.join(ROOT, "northmv_work", "fixtures"))
IMGS = os.environ.get(
    "FIXTURE_FILES", ",".join(IMAGES)).split(",")
if os.environ.get("PROMPTS_FILE"):
  PROMPTS = json.load(open(os.environ["PROMPTS_FILE"]))

from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

DEVICE = os.environ.get("ORACLE_DEVICE", "cpu")  # "mps" makes the naive
# gated-delta fallback path tractable for long generations; fp32 either way.


def image_inputs(processor, im, prompt):
  messages = [{"role": "user", "content": [
      {"type": "image", "image": im},
      {"type": "text", "text": prompt}]}]
  text = processor.apply_chat_template(
      messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
  # Match apply_chat_template's special-token handling while keeping the fixed grid.
  bos = processor.tokenizer.bos_token
  options = {"add_special_tokens": False} if bos is not None and text.startswith(bos) else {}
  inputs = processor(text=text, images=[im], do_resize=False, return_tensors="pt", **options)
  assert inputs["image_grid_thw"].tolist() == [[1, im.height // 16, im.width // 16]]
  return inputs


def main():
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
    # All M-RoPE channels = sequential text positions.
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
    im = im.resize(SIZE, Image.Resampling.BICUBIC)
    for prompt in PROMPTS:
      inputs = image_inputs(processor, im, prompt).to(DEVICE)
      with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=N_NEW, **GREEDY)
      text = processor.decode(out[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True)
      res["cases"].append({"image": img_name, "prompt": prompt, "text": text})
      print(f"[{img_name} | {prompt}]\n{text}\n", flush=True)

  with open(OUT, "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
  print("ORACLE_DONE", OUT)


if __name__ == "__main__":
  main()

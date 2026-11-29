#!/usr/bin/env python3
"""Read a picture with OvisOCR3's LiteRT-LM file (fast_vlm, one picture of 768 x 1344 per request).

  python ocr_ovisocr3.py OvisOCR3_int8.litertlm picture.jpg
      [--task document_markdown|plain_ocr|formula_recognition|kie_fields] [--keys date,total,...] [--prompt TEXT]
      [--backend cpu|gpu] [--vision-backend cpu|gpu] [--threads N] [--max-output-tokens N] [--cache-dir DIR]
      [--keep-picture OUT.png]

Needs litert-lm (pip install litert-lm==0.20.0) and Pillow. The file takes one picture of 768 wide x 1344 tall per
request, so this script applies the picture's EXIF orientation, pastes it centred on the smallest white canvas of that
tall 4:7 shape that holds it, and resizes the canvas to 768 x 1344 (bicubic) before it calls the runtime. The task
prompts are four of the model's prompt files (ATH-MaaS/OvisOCR3, prompts/*.txt), used as its model card uses them;
--task kie_fields puts the keys of --keys, as a JSON array, in place of {keys_json}.
Decoding is greedy (top-k 1), like the model card's temperature 0. On the CPU, the text decoder runs 4 threads unless
--threads says otherwise. One Engine per call: on other files whose text decoder carries a recurrent state, as this
one's does, a second conversation on the same Engine continued from the first one's state before LiteRT-LM 0.20.0
(LiteRT-LM issue #3165; not run with this file).
"""
import argparse
import json
import os
import sys
import tempfile

from PIL import Image, ImageOps

H, W = 1344, 768   # the file's picture: FastVlm image_tensor_height x image_tensor_width (1,008 image tokens)
CTX = 4096         # the file's KV cache length (tokens): picture + prompt + answer

# prompts/document_markdown.txt, prompts/plain_ocr.txt and prompts/formula_recognition.txt of ATH-MaaS/OvisOCR3
TASKS = {
    "document_markdown":
        "Extract all readable content from the image in natural human reading order and output the result as a "
        "single Markdown document. For charts or images, represent them using an HTML image tag: "
        "<img src=\"images/bbox_{left}_{top}_{right}_{bottom}.jpg\" />, where left, top, right, bottom are bounding "
        "box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
        "Transcribe all other text as standard Markdown. Preserve the original text without translation or "
        "paraphrasing.",
    "plain_ocr":
        "Read all the text in the image. Directly output the content.\n\nRules:\n"
        "1. Preserve the original text exactly without translation, paraphrasing, correction, or completion.\n"
        "2. Follow the natural human reading order.\n"
        "3. Output plain text only. Use spaces and line breaks only to preserve text separation and reading order.\n"
        "4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, explanations, or code fences.",
    "formula_recognition":
        "Recognize and transcribe every mathematical expression in the image as LaTeX. Directly output the formula "
        "content.\n\nRules:\n"
        "1. Preserve every visible symbol, operator, delimiter, superscript, subscript, accent, matrix row, "
        "alignment, and line break without translation, paraphrasing, correction, completion, or omission.\n"
        "2. Wrap each standalone or display expression as `$$ ... $$`.\n"
        "3. If multiple standalone expressions are visible, output one `$$ ... $$` block per expression in natural "
        "reading order, separated by a single line break.\n"
        "4. Use one decoded backslash for a LaTeX command and two decoded backslashes for a LaTeX row break. JSON "
        "serialization may escape these backslashes on disk, but the decoded target must retain valid LaTeX "
        "semantics.\n"
        "5. Output formula content only. Do not output prose, explanations, translations, Markdown code fences, "
        "HTML, document-level table markup, or JSON.",
}
# prompts/kie_fields.txt of ATH-MaaS/OvisOCR3
KIE_FIELDS = ("Extract the values for the following keys from the image: {keys_json}. Return a JSON object using "
              "exactly these keys. Keep the values exactly as shown, use empty strings for missing values, and use "
              "arrays for repeated values. Output JSON only.")


def kie_prompt(keys):
  """The model card's specified-field prompt: the keys as a JSON array, put in by literal replacement."""
  return KIE_FIELDS.replace("{keys_json}", json.dumps(keys, ensure_ascii=False))


def pad_to(img, h=H, w=W):
  """Centre img on the smallest white canvas that holds it in the shape of a w-wide, h-tall picture (one side rounded
  to whole pixels), then resize the canvas to w wide x h tall."""
  if img.height * w > img.width * h:      # taller than the canvas shape: keep the full height
    ch, cw = img.height, round(img.height * w / h)
  else:                                   # wider: keep the full width
    cw, ch = img.width, round(img.width * h / w)
  canvas = Image.new("RGB", (cw, ch), "white")
  canvas.paste(img, ((cw - img.width) // 2, (ch - img.height) // 2))
  return canvas.resize((w, h), Image.BICUBIC)


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("model", help="the .litertlm file")
  ap.add_argument("image")
  ap.add_argument("--task", choices=sorted(TASKS) + ["kie_fields"], default="document_markdown")
  ap.add_argument("--keys", default=None, help="comma-separated keys for --task kie_fields")
  ap.add_argument("--prompt", default=None, help="your own prompt (overrides --task)")
  ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
  ap.add_argument("--vision-backend", choices=("cpu", "gpu"), default=None, help="default: the --backend value")
  ap.add_argument("--threads", type=int, default=4,
                  help="CPU threads of the text decoder (default 4; in the source of LiteRT-LM 0.19.0 and 0.20.0 the "
                       "vision encoder's CPU path sets 4 threads itself)")
  ap.add_argument("--max-output-tokens", type=int, default=2880,
                  help=f"the most tokens an answer may take (default 2,880); the KV cache holds {CTX:,} tokens, and a "
                       "picture and the prompt took 1,077-1,207 of them in our tests")
  ap.add_argument("--cache-dir", default=None,
                  help="where the runtime writes its caches (default: beside the model); made if missing")
  ap.add_argument("--keep-picture", default=None,
                  help="also save, as a PNG, the 768 x 1344 picture this script sends to the runtime")
  a = ap.parse_args()

  if a.prompt is not None:
    prompt = a.prompt
  elif a.task == "kie_fields":
    keys = [k.strip() for k in (a.keys or "").split(",") if k.strip()]
    if not keys:
      sys.exit("--task kie_fields needs --keys, e.g. --keys store_name,date,total")
    prompt = kie_prompt(keys)
  else:
    prompt = TASKS[a.task]
  if a.threads < 1:
    sys.exit(f"--threads must be 1 or more, got {a.threads}")
  if not os.path.isfile(a.model):
    sys.exit(f"no such model file: {a.model!r}")
  try:
    img = ImageOps.exif_transpose(Image.open(a.image)).convert("RGB")
  except (OSError, ValueError) as e:
    sys.exit(f"cannot read the picture {a.image!r}: {e}")
  picture = pad_to(img)
  if a.cache_dir:
    try:
      os.makedirs(a.cache_dir, exist_ok=True)   # create the cache dir before the engine uses it
    except OSError as e:
      sys.exit(f"cannot make the cache dir {a.cache_dir!r}: {e}")

  import litert_lm
  from litert_lm import interfaces

  def backend(name):
    # vision encoder: a CPU backend with the same thread_count; LiteRT-LM 0.19.0 and 0.20.0 set 4 threads on its CPU path
    return interfaces.Backend.CPU(thread_count=a.threads) if name == "cpu" else interfaces.Backend.GPU()

  vision = a.vision_backend or a.backend
  with tempfile.TemporaryDirectory() as tmp:
    path = a.keep_picture or os.path.join(tmp, "picture.png")
    picture.save(path, format="PNG")
    try:
      engine = litert_lm.Engine(a.model, backend=backend(a.backend), vision_backend=backend(vision),
                                max_num_tokens=CTX, max_num_images=1, cache_dir=a.cache_dir)
    except RuntimeError as e:
      sys.exit(f"cannot load the model {a.model!r}: {e}")
    conv = engine.create_conversation(sampler_config=interfaces.SamplerConfig(top_k=1))
    message = {"role": "user", "content": [{"type": "image", "path": path}, {"type": "text", "text": prompt}]}
    print(f"[{img.width}x{img.height} -> {W}x{H}, {a.backend} (vision {vision})]", file=sys.stderr)
    # streamed: in LiteRT-LM 0.18.1 and 0.19.0 a blocking send_message gives up after 10 minutes
    for chunk in conv.send_message_async(message, max_output_tokens=a.max_output_tokens):
      content = chunk.get("content") if isinstance(chunk, dict) else getattr(chunk, "content", None)
      if isinstance(content, list):
        for c in content:
          if isinstance(c, dict) and c.get("type", "text") == "text":
            print(c.get("text", ""), end="", flush=True)
      elif isinstance(content, str):
        print(content, end="", flush=True)
    print()


if __name__ == "__main__":
  main()

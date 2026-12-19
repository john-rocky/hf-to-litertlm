"""Score three photo prompts against source float32 generations on three fixtures.

    python qwen35vl_work/suite_gate_vl.py BUNDLE --litert-lm CLI --backend cpu \
        --tokenizer SNAPSHOT --fixtures DIR --full FULL.json \
        --blank-control --out suite_cpu.json

The cross-photo comparison reuses the same answers. The blank control runs each
prompt once more on a black image. The default scoring window is 48 tokens.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

from fixtures import IMAGES, PROMPTS

HERE = Path(__file__).parent
ROOT = HERE.parent


def score(got, want, n_tok):
  g, w = got[:n_tok], want[:n_tok]
  prefix = n_tok if g == w else next((i for i, (a, b) in enumerate(zip(g, w)) if a != b),
                                      min(len(g), len(w)))
  return {"exact": g == w, "first_div": prefix, "n_ref": len(w),
          "first_id": next(iter(g), None), "reference_first_id": next(iter(w), None)}


def summary(rows, prefixes, allow_empty=False):
  # An empty reply to a black image is a valid control answer (an OCR model may have nothing to read).
  valid = sum(r["rc"] == 0 and "error" not in r and (allow_empty or bool(r["text"].strip())) for r in rows)
  mid = median(prefixes)
  zeros = prefixes.count(0)
  return {"valid": valid, "median_first_div": mid, "first_token_flips": zeros,
          "passed": valid == len(IMAGES) * len(PROMPTS) and zeros <= 1 and mid >= 3}


def image_result(rows, reference="pos1d"):
  result = summary(rows, [r[reference]["first_div"] for r in rows])
  other = [s["first_div"] for r in rows for s in r["other_photos"].values()]
  result["other_photo_median"] = median(other)
  result["passed"] &= result["median_first_div"] > median(other)
  if "blank" in rows[0]:
    blanks = [r["blank"] for r in rows]
    control = summary(blanks, [b["first_div"] for b in blanks], allow_empty=True)
    result["blank_control"] = {**control, "exact": sum(b["exact"] for b in blanks)}
    result["passed"] &= control["valid"] == len(rows) and result["median_first_div"] > control["median_first_div"]
  result["thresholds"] = {
      "valid": {"score": result["valid"], "eq": len(IMAGES) * len(PROMPTS)},
      "first_token_flips": {"score": result["first_token_flips"], "max": 1},
      "median_first_div": {"score": result["median_first_div"], "min": 3,
                           "greater_than_other_photos": result["other_photo_median"]},
  }
  if "blank_control" in result:
    result["thresholds"]["median_first_div"]["greater_than_blank"] = control["median_first_div"]
    result["thresholds"]["valid_blank"] = {"score": control["valid"], "eq": len(rows)}
  return result


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("bundle")
  ap.add_argument("--backend", default="cpu")
  ap.add_argument("--vision-backend", default=None)
  ap.add_argument("--out", default=None)
  ap.add_argument("--fixtures", type=Path, default=ROOT / "northmv_work/fixtures")
  ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-2B")
  ap.add_argument("--pos1d", type=Path, help="sequential-position float32 reference for the image check")
  ap.add_argument("--full", type=Path, help="full M-RoPE reference (additional score when --pos1d is supplied)")
  ap.add_argument("--blank-control", action="store_true", help="compare the same prompts on a black image")
  ap.add_argument("--litert-lm",
                  default=str(ROOT / ".venv-lt016/bin/litert-lm"))
  ap.add_argument("--n-tok", type=int, default=48)
  args = ap.parse_args()
  if (args.pos1d or args.full) and args.vision_backend is None:
    args.vision_backend = args.backend

  from transformers import AutoTokenizer
  tok = AutoTokenizer.from_pretrained(args.tokenizer)

  oracles = {}
  paths = {name: p for name, p in (("pos1d", args.pos1d), ("full", args.full)) if p}
  if not paths:
    paths = {name: p for name in ("pos1d", "full")
             if (p := HERE / f"hf_oracle_{name}.json").exists()}
  for name, path in paths.items():
    d = json.loads(path.read_text())
    if d["pos1d"] is not (name == "pos1d"):
      ap.error(f"{path} is not a {name} float32 reference")
    oracles[name] = {(c["image"], c["prompt"]): c["text"] for c in d["cases"]}
  reference = "pos1d" if "pos1d" in oracles else "full"
  if args.blank_control and reference not in oracles:
    ap.error("--blank-control requires a float32 reference")

  def compare(answer, reference):
    # The CLI's output is stripped, so strip the reference the same way (a trailing newline before
    # the end token would otherwise count as a divergence).
    return score(tok.encode(answer, add_special_tokens=False),
                 tok.encode(reference.strip(), add_special_tokens=False), args.n_tok)

  def generate(path, prompt):
    cmd = [args.litert_lm, "run", args.bundle, "--prompt", prompt,
           "--attachment", str(path), "--backend", args.backend, "--cache", "no",
           "--temperature", "0", "--seed", "0"]
    if args.vision_backend:
      cmd += ["--vision-backend", args.vision_backend]
    start = time.monotonic()
    try:
      pr = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
      return {"text": "", "rc": 124, "sec": round(time.monotonic() - start, 1), "error": "timeout"}
    result = {"text": pr.stdout.strip(), "rc": pr.returncode, "sec": round(time.monotonic() - start, 1)}
    # The CLI can catch an inference exception, print a traceback and exit zero.
    if pr.returncode or "Traceback (most recent call last):" in pr.stderr:
      result["error"] = pr.stderr[-1000:]
    return result

  blanks = {}
  if args.blank_control:
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
      blank = Path(tmp) / "blank.png"
      Image.new("RGB", (512, 512)).save(blank)
      blanks = {prompt: generate(blank, prompt) for prompt in PROMPTS}

  rows = []
  exact = {k: 0 for k in oracles}
  for img in IMAGES:
    for prompt in PROMPTS:
      row = {"image": img, "prompt": prompt, **generate(args.fixtures / img, prompt)}
      text = row["text"]
      if blanks:
        row["blank"] = {**blanks[prompt], **compare(blanks[prompt]["text"], oracles[reference][img, prompt])}
      for k, m in oracles.items():
        s = compare(text, m[(img, prompt)])
        row[k] = s
        exact[k] += s["exact"]
      if reference in oracles:
        row["other_photos"] = {other: compare(text, oracles[reference][other, prompt])
                               for other in IMAGES if other != img}
      rows.append(row)
      print(f"[{img} | {prompt}] rc={row['rc']} "
            + " ".join(f"{k}:fd={row[k]['first_div']}" for k in oracles))
      print(text[:200].replace("\n", " ") + ("…" if len(text) > 200 else ""), flush=True)

  res = {"bundle": args.bundle, "backend": args.backend,
         "vision_backend": args.vision_backend,
         "n_tok": args.n_tok, "exact": exact, "n": len(rows), "cases": rows}
  if reference in oracles:
    res.update(image_result(rows, reference))
  out = args.out or str(HERE / f"suite_{args.backend}.json")
  Path(out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
  print("SUITE_DONE", json.dumps({k: v for k, v in res.items() if k != "cases"}))
  return 1 if (args.pos1d or args.full) and not res["passed"] else 0


if __name__ == "__main__":
  raise SystemExit(main())

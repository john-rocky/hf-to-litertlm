#!/usr/bin/env python3
"""Greedy CTC and logical order adapted from Waraqa ocr.py (Apache-2.0, see NOTICE)."""
import argparse
import importlib.util
import json
from pathlib import Path
import os
import sys

# A checkout and the standalone output both carry this locked CPU environment.
if __name__ == "__main__" and any(importlib.util.find_spec(name) is None
                                  for name in ("cv2", "ai_edge_litert", "PIL", "numpy")):
    project = str(Path(__file__).resolve().parent)
    os.environ.pop("UV_PROJECT_ENVIRONMENT", None)
    os.environ.pop("VIRTUAL_ENV", None)
    os.execvp("uv", ["uv", "run", "--frozen", "--project", project, "python", *sys.argv])

import numpy as np

if __package__:
    from .bidi import logical_from_visual
else:
    from bidi import logical_from_visual


def decode(scores, alphabet):
    best = scores.argmax(-1).tolist()
    ids = [k for k, previous in zip(best, [0] + best) if k and k != previous]
    visual = "".join(alphabet[k - 1] for k in ids)
    return ids, logical_from_visual(visual.strip()).strip()


def run(engine, signature, inputs, classes):
    scores, = engine.get_signature_runner(signature)(**inputs).values()
    if scores.shape != (1, inputs["image"].shape[-1] // 4, classes) or scores.dtype != np.float32:
        raise ValueError(f"unexpected output {scores.shape}, {scores.dtype}")
    if not np.isfinite(scores).all():
        raise ValueError("non-finite output")
    return scores[0, :(int(inputs["width"][0]) + 3) // 4]


def main():
    from ai_edge_litert.interpreter import Interpreter
    from preprocess import prepare

    parser = argparse.ArgumentParser(description="Read one line per image in logical order.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--variant", choices=("int8", "f32"), default="f32")
    args = parser.parse_args()
    spec = json.loads((args.directory / "reader.json").read_text())
    alphabet = json.loads((args.directory / "alphabet.json").read_text())
    engine = Interpreter(model_path=str(args.directory / f"reader-{args.variant}.tflite"), num_threads=4)
    for path in args.images:
        signature, inputs = prepare(path, spec)
        scores = run(engine, signature, inputs, len(alphabet) + 1)
        print(decode(scores, alphabet)[1])


if __name__ == "__main__":
    main()

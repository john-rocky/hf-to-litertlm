"""Compare ordered hypotheses and independently selected alphas on eight photos."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PHOTOS = ("astronaut.png", "camera.png", "chelsea.png", "clock_motion.png",
          "coffee.png", "cola.jpg", "glass.jpg", "rocket.jpg")
SHAPE = (1, 3, 1024, 1024)


def reference(snapshot, fixtures):
    sys.path.insert(0, str(snapshot))
    from ben3 import BEN3, select_hypothesis

    source = BEN3(str(snapshot / "ben3.safetensors"), device="cpu", use_fp16=False)
    inputs = fixtures / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for name in PHOTOS:
        stem = Path(name).stem
        ref = fixtures / "reference" / stem
        ref.mkdir(parents=True, exist_ok=True)
        with Image.open(FIXTURES / name) as image:
            pixels, _, (width, height) = source._pil_to_tensor(image)
        pixels = pixels.unsqueeze(0)
        pixels.numpy().astype("<f4").tofile(inputs / f"{stem}.f32")
        masks, logits = source.predict_hypotheses(pixels)
        masks.numpy().astype("<f4").tofile(ref / "masks.f32")
        logits.numpy().astype("<f4").tofile(ref / "logits.f32")
        alpha = source._postprocess_one(select_hypothesis(masks, logits), (height, width))
        Image.fromarray(alpha).save(ref / "alpha.png")


def compare(snapshot, fixtures, model_path):
    sys.path.insert(0, str(snapshot))
    from ben3 import BEN3
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(model_path), num_threads=torch.get_num_threads())
    signature = {"serving_default": {"inputs": ["pixels"], "outputs": ["logits", "masks"]}}
    if interpreter.get_signature_list() != signature:
        raise ValueError(f"Unexpected segmentation signature {interpreter.get_signature_list()}")
    run = interpreter.get_signature_runner("serving_default")
    rows = []
    for name in PHOTOS:
        stem = Path(name).stem
        ref = fixtures / "reference" / stem
        pixels = np.fromfile(fixtures / "inputs" / f"{stem}.f32", "<f4").reshape(SHAPE)
        result = run(pixels=pixels)
        masks, logits = result["masks"], result["logits"]
        if (masks.shape != SHAPE or logits.shape != (1, 3)
                or masks.dtype != np.float32 or logits.dtype != np.float32):
            raise ValueError(f"Incorrect output shape or dtype for {stem}")
        rm = np.fromfile(ref / "masks.f32", "<f4").reshape(SHAPE)
        rl = np.fromfile(ref / "logits.f32", "<f4").reshape(1, 3)
        if not all(np.isfinite(x).all() for x in (masks, logits, rm, rl)):
            raise ValueError(f"Nonfinite output for {stem}")
        with Image.open(ref / "alpha.png") as image:
            expected_alpha = np.array(image)
        idx = int(logits.argmax())
        alpha = BEN3._postprocess_one(torch.from_numpy(masks[:, idx]), expected_alpha.shape)
        fg, expected_fg = alpha >= 128, expected_alpha >= 128
        union = np.count_nonzero(fg | expected_fg)
        row = dict(photo=stem, map_mae=np.abs(masks - rm).mean(axis=(0, 2, 3), dtype=np.float64).tolist(),
                   reference_index=int(rl.argmax()), index=idx, logits=logits.ravel().tolist(),
                   logits_max_abs=float(np.abs(logits - rl).max()),
                   alpha_mae=float(np.abs(alpha.astype(np.int16) - expected_alpha).mean()),
                   iou=np.count_nonzero(fg & expected_fg) / union if union else 1.)
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def passes(row):
    return (max(row["map_mae"]) <= .001 and row["reference_index"] == row["index"]
            and row["alpha_mae"] <= 1 and row["iou"] >= .995)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("reference", "compare"))
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--precision", choices=("float32", "fp16", "int8"))
    args = parser.parse_args()
    if args.stage == "reference":
        reference(args.snapshot, args.fixtures)
    else:
        if not (args.model and args.output and args.precision):
            parser.error("comparison requires --model, --output and --precision")
        rows = compare(args.snapshot, args.fixtures, args.model)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
        if args.precision == "float32" and not all(map(passes, rows)):
            raise SystemExit("BEN3 float32 comparison exceeded the recorded limits")

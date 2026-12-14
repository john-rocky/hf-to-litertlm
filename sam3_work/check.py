"""Compare end-to-end LiteRT predictions with saved Transformers CPU references."""
import argparse
import contextlib
import io
import math
import mmap
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sam3_work.contract import LIMITS, PAIRS, RAW_LIMITS
from sam3_work.segment import postprocess, run
from pixai_work.check import inspect
from scripts.check_gpu_graph import inspect_graph, fb


def box_iou(a, b):
    a, b = a[:, None], b[None, :]
    intersection = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(-1)
    areas = np.maximum(0, a[..., 2:] - a[..., :2]).prod(-1) + np.maximum(0, b[..., 2:] - b[..., :2]).prod(-1)
    return intersection / np.maximum(areas - intersection, 1e-12)


def instance_arrays(result):
    scores, boxes, masks = (np.asarray(result[key]) for key in ("scores", "boxes", "masks"))
    if scores.ndim != 1 or boxes.shape != (scores.size, 4) or masks.ndim != 3 or masks.shape[0] != scores.size:
        raise ValueError("expected one score, xyxy box and 2-D mask per instance")
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError("expected finite scores and boxes")
    if not ((masks == 0) | (masks == 1)).all():
        raise ValueError("expected binary masks")
    return scores.astype(np.float64), boxes.astype(np.float64), masks.astype(bool, copy=False)


def mask_ious(source, actual):
    # Count one pair at a time to bound scratch memory for full-resolution masks.
    area = actual.sum(axis=(1, 2))
    overlaps = np.empty((len(source), len(actual)))
    for i, mask in enumerate(source):
        intersection = np.array([np.count_nonzero(mask & other) for other in actual])
        union = mask.sum() + area - intersection
        overlaps[i] = np.divide(intersection, union, out=np.ones(len(area)), where=union > 0)
    return overlaps


def match_instances(masks, boxes):
    """Maximize total mask IoU, then maximize total box IoU among those assignments."""
    rows, best = linear_sum_assignment(masks, maximize=True)
    best_total = math.fsum(masks[rows, best])
    # A weighted optimum with the same primary total is also optimal on ties.
    # Reducing the secondary weight protects even small differences in mask IoU.
    weight = 1.0
    while True:
        _, cols = linear_sum_assignment(masks + weight * boxes, maximize=True)
        if math.fsum(masks[rows, cols]) == best_total:
            return rows, cols
        weight *= 0.5


def compare(expected, actual, precision):
    limits = LIMITS[precision]
    result = dict(source_count=np.size(expected["scores"]), kept=np.size(actual["scores"]), passed=False,
                  min_iou=None, max_corner_px=None, max_score_error=None)
    try:
        scores, boxes, masks = instance_arrays(expected)
        other_scores, other_boxes, other_masks = instance_arrays(actual)
    except ValueError as error:
        return dict(result, error=str(error))
    if len(scores) != len(other_scores):
        return result
    if masks.shape != other_masks.shape:
        return dict(result, error="different mask shapes")
    if not len(scores):
        return dict(result, passed=True)
    overlaps = mask_ious(masks, other_masks)
    ref, got = match_instances(overlaps, box_iou(boxes, other_boxes))
    iou = float(overlaps[ref, got].min())
    corner = float(np.abs(boxes[ref] - other_boxes[got]).max())
    score = float(np.abs(scores[ref] - other_scores[got]).max())
    passed = iou >= limits["min_iou"] and corner <= limits["max_corner_px"] and score <= limits["max_score_error"]
    return dict(result, min_iou=iou, max_corner_px=corner, max_score_error=score, passed=passed)


def raw_errors(expected, actual):
    if set(expected) != set(actual):
        raise ValueError("different raw output keys")
    rows = {}
    for key, value in actual.items():
        ref = expected[key]
        if ref.shape != value.shape or not np.isfinite(value).all() or not np.isfinite(ref).all():
            raise ValueError(f"invalid {key} values or shape")
        diff = np.abs(ref - value)
        rows[key] = dict(max_abs=float(diff.max()), max_rel=float((diff / np.maximum(abs(ref), 1e-6)).max()))
    return rows


def check(graphs, fixtures, reference, precision, output, tokenizer, threads=4):
    report = dict(precision=precision, limits=LIMITS[precision], raw_limits=RAW_LIMITS[precision], pairs={}, graphs={})
    for path in sorted(graphs.glob("*.tflite")):
        row = inspect(path)
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            listing = io.StringIO()
            with contextlib.redirect_stdout(listing):
                row["violations"] = inspect_graph(fb.Model.GetRootAsModel(data, 0))
        row["violation_details"] = [line for line in listing.getvalue().splitlines() if line.startswith("ERROR")]
        report["graphs"][path.name] = row
    invalid = [name for name, row in report["graphs"].items()
               if (sum(row["direct_int8"].values()) > 0) != (precision == "int8")]
    if invalid or not report["graphs"]:
        report.update(passed=False, error=f"Expected {precision} weights in every inspected graph", invalid_graphs=invalid)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(report["error"], invalid, file=sys.stderr)
        return False
    tokenizer = Tokenizer.from_file(str(tokenizer))
    for name, present, absent in PAIRS:
        image = Image.open(fixtures / (name + ".png"))
        for phrase in (present, absent):
            pair = f"{name}-{phrase.replace(' ', '-')}"
            raw = run(graphs, image, phrase, tokenizer, threads)
            actual = postprocess(raw, image.size[::-1])
            with np.load(reference / pair / "instances.npz") as expected:
                row = compare(expected, actual, precision)
            with np.load(reference / pair / "raw.npz") as expected:
                row["raw"] = raw_errors(expected, raw)
            row["instances_passed"] = row["passed"]
            row["raw_exceeded"] = [key for key, limit in RAW_LIMITS[precision].items()
                                   if row["raw"][key]["max_abs"] > limit]
            row["passed"] = row["instances_passed"] and not row["raw_exceeded"]
            report["pairs"][pair] = row
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(pair, {k: v for k, v in row.items() if k != "raw"}, flush=True)
    report["passed"] = all(row["passed"] for row in report["pairs"].values())
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("graphs", "fixtures", "reference", "output", "tokenizer"):
        parser.add_argument(name, type=Path)
    parser.add_argument("precision", choices=LIMITS)
    sys.exit(0 if check(**vars(parser.parse_args())) else 1)

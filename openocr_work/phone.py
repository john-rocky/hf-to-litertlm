"""Prepare named flat input files and compare the decoded device outputs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from contract import save
from ocr import REC_INPUTS, decode, read_strip, regions
from score import match

RUNS = {
    "det_scene": ("det.tflite", "scene"),
    "det_document": ("det.tflite", "document"),
    **{f"rec_{i}": ("rec.tflite", "ctc") for i in range(3)},
}
RULE = (
    "Five finite outputs with positive counts equal to the recorded counts. "
    "Detector quads match one to one at IoU >= 0.90 for >= 95% of the larger count. "
    "Every decoded CTC line must equal its CPU reference."
)


def read(path):
    return json.loads(path.read_text())


def check_batch(stem, meta, pool):
    """Check crop spans against the pooling weights in the locked input."""
    expected = np.zeros_like(pool)
    end = 0
    for _, left, h, w in meta["batch"]:
        if not (end <= left < left + w <= pool.shape[2] * 4 and 0 < h <= pool.shape[1] * 8
                and left % 4 == w % 4 == h % 8 == 0):
            raise ValueError(f"{stem} invalid strip span")
        end = left + w
        expected[0, :h // 8, left // 4 : end // 4] = 1 / (h // 8)
    if len(meta["batch"]) != meta["count"] or not np.array_equal(expected, pool):
        raise ValueError(f"{stem} batch differs from strip")


def prepare(out, tmp, variant):
    report = read(out / "convert_report.json")
    if report["status"] != "converted_pass" or report["recipe"] != variant:
        raise ValueError(f"expected a passing {variant} pair")
    lock = read(out / Path(report["lock"]).name)
    examples = report["decisions"]["examples"]
    if lock["kind"] != "openocrv2" or lock["recipe"]["id"] != variant:
        raise ValueError("lock and report recipes differ")
    if set(examples) != set(RUNS) or examples != lock["recipe"]["examples"]:
        raise ValueError("incomplete or changed example metadata")
    files = ["det.tflite", "rec.tflite", "characters.json", "basis.npy", "ocr.json"]
    for stem in RUNS:
        files.extend([f"check/{stem}.input.npz", f"check/{stem}.reference.npy"])
    for name in files:
        with (out / name).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if any(digest != record["artifacts"][name]["sha256"] for record in (report, lock)):
            raise ValueError(f"{name} SHA-256 mismatch")
    save(tmp / "examples.json", examples)
    (tmp / "fx").mkdir()
    with (tmp / "runs").open("w") as runs:
        for stem, (model, signature) in RUNS.items():
            meta = examples[stem]
            if (meta["file"], meta["signature"]) != (model, signature):
                raise ValueError(f"{stem} signature mismatch")
            if type(meta["count"]) is not int or meta["count"] <= 0:
                raise ValueError(f"{stem} needs a positive count")
            with np.load(out / "check" / f"{stem}.input.npz") as inputs:
                names = REC_INPUTS if signature == "ctc" else ["rgb"]
                if set(inputs.files) != set(names):
                    raise ValueError(f"{stem} input names differ")
                if signature == "ctc":
                    check_batch(stem, meta, inputs["pool"])
                for name in names:
                    inputs[name].tofile(tmp / "fx" / f"{name}.{stem}.raw")
            print(stem, model, signature, file=runs)


def compare(out, tmp, stem, meta, config, chars, basis):
    row = dict(passed=False, same=0, total=0, cosine=None, max_abs_error=None, error=None)
    try:
        ref = np.load(out / "check" / f"{stem}.reference.npy")
        path = tmp / f"{stem}.f32"
        if path.stat().st_size != ref.nbytes:
            raise ValueError("wrong output size")
        got = np.fromfile(path, dtype="<f4").reshape(ref.shape)
        if not np.isfinite(got).all() or not np.isfinite(ref).all():
            raise ValueError("nonfinite output")
        a, b = [v.ravel().astype(np.float64) for v in (ref, got)]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        row.update(
            cosine=float((a @ b) / denom if denom else np.array_equal(a, b)),
            max_abs_error=float(np.max(np.abs(a - b))),
        )
        if meta["signature"] == "ctc":
            lines = [[s for s, _ in read_strip(v, meta["batch"], chars)] for v in (ref, got)]
            same = sum(x == y for x, y in zip(*lines, strict=True))
            total = len(lines[0])
            ok = same == total == meta["count"] > 0 and any(s.strip() for s in lines[0])
        else:
            boxes = [
                regions(
                    decode(v, np.float32(meta["scale"]), meta["hw"], basis, config["decode"]), meta["shape"]
                )
                for v in (ref, got)
            ]
            same, total = match(*boxes), max(map(len, boxes))
            ok = len(boxes[0]) == len(boxes[1]) == meta["count"] > 0 and same * 100 >= 95 * total
        row.update(passed=ok, same=same, total=total, error=None if ok else "decoded mismatch")
    except (OSError, ValueError, IndexError) as exc:
        row["error"] = str(exc)
    return row


def score(out, tmp, variant, backend, runner, cleanup):
    config, chars = [read(out / name) for name in ("ocr.json", "characters.json")]
    basis = np.load(out / "basis.npy")
    meta = read(tmp / "examples.json")
    images = {stem: compare(out, tmp, stem, meta[stem], config, chars, basis) for stem in RUNS}
    passed = runner == cleanup == "rc=0" and len(images) == 5 and all(row["passed"] for row in images.values())
    report = dict(backend=backend, variant=variant, runner=runner, cleanup=cleanup,
                  passed=passed, rule=RULE, images=images)
    save(out / "check" / f"phone_{variant}_{backend}.json", report)
    print(json.dumps(report, indent=2))
    return int(not passed)


if __name__ == "__main__":
    action, out, tmp, *args = sys.argv[1:]
    try:
        sys.exit({"prepare": prepare, "score": score}[action](Path(out), Path(tmp), *args))
    except (KeyError, OSError, ValueError) as exc:
        sys.exit(f"OpenOCRv2 {action} failed: {exc}")

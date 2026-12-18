"""Prepare raw signature inputs and score complete outputs from the native runner."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from read_lines import decode
from score import edits

RULE = "All scores finite and each valid CTC path identical to the Linux CPU or ONNX reference"


def load_line(check, stem, row, classes):
    with np.load(check / f"{stem}.input.npz") as data:
        image, width = data["image"], data["width"]
    if image.ndim != 4 or image.shape[:2] != (1, 1) or image.dtype != np.float32 or image.shape[-1] % 4:
        raise ValueError(f"{stem}: invalid image")
    if (width.shape != (1,) or width.dtype != np.int32 or not 0 < width[0] <= image.shape[-1]
            or width[0] != row["width"]):
        raise ValueError(f"{stem}: invalid width")
    valid = (int(width[0]) + 3) // 4
    ref = np.load(check / f"{stem}.reference.npy")
    if ref.shape != (valid, classes) or not np.isfinite(ref).all():
        raise ValueError(f"{stem}: expected finite reference of shape {(valid, classes)}")
    return image, width, ref


def stems():
    return {Path(name).stem for name in json.loads(Path(__file__).with_name("lines.json").read_text())}


def prepare(check, work, signatures, cpu, classes):
    if set(cpu) != stems() or signatures != {k: v["signature"] for k, v in cpu.items()}:
        raise ValueError("incomplete or inconsistent line signatures")
    for stem, key in signatures.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", stem) or key not in ("line", "long_line"):
            raise ValueError("unexpected image or signature name")
        image, width, _ = load_line(check, stem, cpu[stem], classes)
        image.tofile(work / f"image.{stem}.raw")
        width.tofile(work / f"width.{stem}.raw")
        print(stem, key)


def score(check, work, cpu, alphabet, variant, backend, runner, cleanup):
    model = hashlib.sha256((check.parent / f"reader-{variant}.tflite").read_bytes()).hexdigest()
    rows = {}
    for stem in cpu:
        row = rows[stem] = dict(passed=False, ids_equal=False, edits=None, max_abs_error=None, error=None)
        try:
            image, _, ref = load_line(check, stem, cpu[stem], len(alphabet) + 1)
            frames = image.shape[-1] // 4
            file = work / f"{stem}.f32"
            if not file.is_file():
                raise ValueError("missing output")
            if file.stat().st_size != frames * (len(alphabet) + 1) * 4:
                raise ValueError("wrong output size")
            scores = np.fromfile(file, "<f4").reshape(frames, -1)
            if not np.isfinite(scores).all():
                raise ValueError("non-finite scores")
            scores = scores[:len(ref)]
            ids, _ = decode(scores, alphabet)
            distance = min(edits(ids, cpu[stem][variant]["ids"]), edits(ids, decode(ref, alphabet)[0]))
            row.update(ids_equal=distance == 0, edits=distance, passed=distance == 0,
                       max_abs_error=float(np.abs(scores.astype(float) - ref).max()),
                       error="CTC path differs" if distance else None)
        except (OSError, ValueError, KeyError) as exc:
            row["error"] = str(exc)
    passed = runner == cleanup == "rc=0" and set(rows) == stems() and all(r["passed"] for r in rows.values())
    report = dict(backend=backend, variant=variant, model_sha256=model, runner=runner, cleanup=cleanup,
                  passed=passed, rule=RULE, images=rows)
    path = check / f"phone_{variant}_{backend}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS" if passed else "FAIL", path)
    return int(not passed)


def completed(out, variant):
    """Run only on a finished conversion: its lock must list this model and this comparison."""
    if json.loads((out / "convert_report.json").read_text()).get("status") != "converted_pass":
        raise ValueError("the last conversion in this folder did not pass")
    files = [f"reader-{variant}.tflite", "check/compare.json"]
    digests = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files}
    for path in out.glob("*.lock.json"):
        try:
            lock = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(lock, dict) or lock.get("task") != "ocr-line-reader":
            continue
        listed = lock.get("artifacts") or {}
        if all(isinstance(listed.get(n), dict) and listed[n].get("sha256") == d for n, d in digests.items()):
            return
    raise ValueError(f"no lock of a passed conversion lists these {' and '.join(files)} files")


if __name__ == "__main__":
    action, root, tmp, *args = sys.argv[1:]
    out = Path(root)
    check = out / "check"
    alphabet = json.loads((out / "alphabet.json").read_text())
    comparison = json.loads((check / "compare.json").read_text())
    cpu = comparison["images"]
    if action == "prepare":
        completed(out, args[0])
        signatures = json.loads((out / "convert_report.json").read_text())["decisions"]["signatures"]
        if signatures != comparison["signatures"]:
            raise ValueError("report and comparison signatures differ")
        prepare(check, Path(tmp), signatures, cpu, len(alphabet) + 1)
    else:
        sys.exit(score(check, Path(tmp), cpu, alphabet, *args))

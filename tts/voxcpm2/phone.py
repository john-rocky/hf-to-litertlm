"""Translate the first gate calls to named float buffers and score the readbacks."""

import json
import sys
from pathlib import Path

import numpy as np

INPUTS = {
    "base_lm_0": dict(row=(1, 1, 2048), cache=(16, 255, 128), mask=(1, 1, 256), cos=(64,), sin=(64,)),
    "diffusion": dict(x=(1, 4, 64), cond=(1, 4, 64), mu=(1, 2, 1024), time=(1, 1, 1024), dt=(1,)),
}
OUTPUTS = {"base_lm_0": {"hidden": 2048, "kv": 2048}, "diffusion": {"next_x": 256}}


def prepare(out, scratch, variant):
    report = json.loads((out / "convert_report.json").read_text())
    decisions = report.get("decisions") or {}
    if (report.get("status") != "converted_pass" or report.get("recipe") != variant
            or decisions.get("route") != "voxcpm2" or decisions.get("task") != "voxcpm2-tts"):
        raise ValueError("expected a passed VoxCPM2 conversion of the selected recipe")
    for graph, fields in INPUTS.items():
        if not (out / variant / f"{graph}.tflite").is_file():
            raise ValueError(f"missing {variant}/{graph}.tflite")
        target = scratch / graph
        target.mkdir()
        with np.load(out / "check" / f"{graph}.input.npz") as inputs:
            if inputs.keys() != fields.keys():
                raise ValueError(f"wrong {graph} inputs")
            for name, shape in fields.items():
                a = inputs[name]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError(f"invalid {graph} input {name}")
                a.tofile(target / f"{name}.raw")
        ref = np.load(out / "check" / f"{graph}.reference.npy")
        if ref.dtype != np.float32 or ref.shape != (sum(OUTPUTS[graph].values()),):
            raise ValueError(f"invalid {graph} reference")


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else None


def measure(ref, path, ports):
    row = dict(passed=False, cosine=None, max_abs_error=None)
    if not path.is_file() or path.stat().st_size != ref.size * 4:
        return row
    got = np.fromfile(path, dtype="<f4").astype(float)
    ref = ref.astype(float)
    if not np.isfinite(got).all() or not np.isfinite(ref).all():
        return row
    scores = {}
    start = 0
    for port, count in ports.items():
        part = slice(start, start + count)
        scores[port] = cosine(ref[part], got[part])
        start += count
    score = cosine(ref, got)
    return dict(cosine=score, outputs=scores, max_abs_error=float(np.max(abs(ref - got))),
                passed=all(c is not None and c >= .999 for c in (score, *scores.values())))


def score(out, scratch, variant, backend, rc):
    check = out / "check"
    images = {}
    for graph, ports in OUTPUTS.items():
        ref = np.load(check / f"{graph}.reference.npy")
        images[graph] = measure(ref, scratch / f"{graph}.f32", ports)
    passed = rc == "rc=0" and all(row["passed"] for row in images.values())
    result = dict(backend=backend, variant=variant, runner=rc, passed=passed, images=images)
    (check / f"phone_{variant}_{backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if passed else 1


if __name__ == "__main__":
    mode, out, scratch, *args = sys.argv[1:]
    sys.exit({"prepare": prepare, "score": score}[mode](Path(out), Path(scratch), *args))

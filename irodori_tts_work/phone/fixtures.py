"""Translate typed gate fixtures to raw files and score a single velocity tensor."""

import json
from pathlib import Path
import sys

import numpy as np


def prepare(out, scratch, variant):
    report = json.loads((out / "convert_report.json").read_text())
    model = out / report["decisions"]["dit_file"]
    if not model.is_file() or report["recipe"] != ("float32" if variant == "f32" else variant):
        raise SystemExit("Select the recipe of the supplied conversion folder")
    with np.load(out / "check/dit_250.input.npz") as inputs:
        for name, array in inputs.items():
            if not name.isidentifier() or array.dtype not in (np.float32, np.int32, np.bool_):
                raise ValueError(f"Unexpected input {name}")
            array.tofile(scratch / "fx" / f"{name}.bin")
    print(model)


def score(out, scratch, variant, backend, rc, graph="dit_250"):
    check = out / "check"
    path = scratch / "output.f32"
    ref = np.load(check / f"{graph}.reference.npy").astype(np.float64).ravel()
    row = dict(passed=False, cosine=None, max_abs_error=None)
    if path.exists() and path.stat().st_size == ref.size * 4:
        got = np.fromfile(path, dtype=np.float32).astype(np.float64)
        if np.isfinite(got).all() and np.isfinite(ref).all():
            denom = np.linalg.norm(ref) * np.linalg.norm(got)
            cosine = float(ref @ got / denom) if denom else None
            row.update(cosine=cosine, max_abs_error=float(np.max(np.abs(ref - got))),
                       passed=cosine is not None and cosine >= 0.999)
    passed = rc == "rc=0" and row["passed"]
    result = dict(backend=backend, variant=variant, runner=rc, passed=passed, images={graph: row})
    (check / f"phone_{variant}_{backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if passed else 1


if __name__ == "__main__":
    mode, out, scratch, *args = sys.argv[1:]
    sys.exit({"prepare": prepare, "score": score}[mode](Path(out), Path(scratch), *args))

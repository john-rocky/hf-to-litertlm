"""Score two independent small float32 forwards against Linux LiteRT."""
import json
from pathlib import Path
import sys

import numpy as np

LIMIT = 1e-3
SIZE = 4 * 1024 * 255 * 4


def compare(reference, output):
    for path in (reference, output):
        if not path.is_file() or path.stat().st_size != SIZE:
            return {"passed": False, "error": f"missing or wrong size: {path.name}"}
    ref, actual = (np.fromfile(p, dtype="<f4").astype(np.float64) for p in (reference, output))
    error = float(np.abs(actual - ref).max())
    if not np.isfinite(error):
        return {"passed": False, "error": "non-finite tensor"}
    return {"passed": error <= LIMIT, "max_abs": error}


def main(check, dumps, rc):
    rows = {s: compare(check / "fixtures" / s / "linux.f32", dumps / (s + ".f32"))
            for s in ("step0", "step1")}
    ok = rc == 0 and all(r["passed"] for r in rows.values())
    report = dict(backend="cpu", variant="f32", runner=rc, max_abs_limit=LIMIT, steps=rows, passed=ok)
    (check / "phone_f32_cpu.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": ok, **{s: r.get("max_abs") for s, r in rows.items()}}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])))

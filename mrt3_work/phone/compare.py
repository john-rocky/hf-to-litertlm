"""Compare pulled ordinal files with the two checked warm fixtures."""
import argparse
import math
import struct
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def compare(directory, clip, float_atol=0.0):
    if not math.isfinite(float_atol) or float_atol < 0:
        raise ValueError("float tolerance must be finite and nonnegative")
    graph, = json.loads((ROOT / "manifest.json").read_text())["graphs"]
    reference = json.loads((ROOT / "host-replay.json").read_text())[clip]
    specs = graph["fixtures"][clip]["outputs"]
    if len(specs) != 188 or {s["name"] for s in specs} != set(reference["outputs"]):
        raise ValueError("Fixture and host replay have different tensor sets")
    expected_files = {Path(s["file"]).name for s in specs}
    found = {p.name for p in directory.iterdir()}
    errors = []
    exact = 0
    max_error = 0.0
    for s in specs:
        checked = ROOT / s["file"]
        actual = directory / checked.name
        if not reference["outputs"][s["name"]]["exact"]:
            raise ValueError(f'Host replay did not certify {s["name"]}')
        with checked.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != s["sha256"]:
                raise ValueError(f"Reference digest mismatch for {checked}")
        if not actual.is_file() or actual.stat().st_size != s["bytes"]:
            errors.append(s["name"])
            continue
        reference_bytes, actual_bytes = checked.read_bytes(), actual.read_bytes()
        if actual_bytes == reference_bytes:
            exact += 1
        elif s["dtype"] == "float32":
            differences = (abs(a - b) for (a,), (b,) in zip(struct.iter_unpack("<f", reference_bytes),
                                                             struct.iter_unpack("<f", actual_bytes), strict=True))
            error = max(d if math.isfinite(d) else math.inf for d in differences)
            max_error = max(max_error, error)
            if not float_atol or error > float_atol:
                errors.append(s["name"])
        else:
            errors.append(s["name"])
    return dict(clip=clip, exact=exact, total=len(specs), mismatches=errors, float_atol=float_atol,
                max_float_abs_error=max_error if math.isfinite(max_error) else "nonfinite",
                unexpected=sorted(found-expected_files), passed=not errors and found==expected_files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=["libri1", "vibeace"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--float-atol", type=float, default=0.0, help="absolute tolerance for float32 outputs")
    args = parser.parse_args()
    result = compare(args.directory, args.clip, args.float_atol)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

"""Compare a pulled ids.i32 with the host's greedy unique IDs, in generation order."""
import argparse
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent
FRAME = struct.Struct("<12i")


def compare(reference, path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        data = b""
    rows = reference["steps"]
    matches = []
    first = None
    for i, row in enumerate(rows):
        offset = i * FRAME.size
        raw = data[offset:offset + FRAME.size]
        values = [n for (n,) in struct.iter_unpack("<i", raw[:len(raw) // 4 * 4])]
        expected = row["ids"]
        if len(expected) != 12 or len(row["top2_margins"]) != 12:
            raise ValueError("Expected twelve host IDs and margins per step")
        equal = sum(a == b for a, b in zip(values, expected))
        matches.append(equal)
        if first is None and equal < 12:
            q = next(q for q, token in enumerate(expected) if q >= len(values) or token != values[q])
            first = {"step": i + 1, "frame": reference["start_frame"] + i, "codebook": q,
                     "host_id": expected[q], "actual_id": values[q] if q < len(values) else None,
                     "host_top2_logit_margin": row["top2_margins"][q]}
    if first is None and len(data) > len(rows) * FRAME.size:
        first = {"step": len(rows) + 1, "reason": "unexpected trailing IDs", "host_top2_logit_margin": None}
    return {"clip": reference["clip"], "prompt": reference["prompt"], "exact_ids_per_step": matches,
            "ids_per_step": 12, "actual_bytes": len(data), "expected_bytes": len(rows) * FRAME.size,
            "first_difference": first, "passed": first is None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=["libri1", "vibeace"])
    parser.add_argument("directory", type=Path, help="rollout tensor directory containing ids.i32")
    args = parser.parse_args()
    reference = json.loads((ROOT / "fixtures" / args.clip / "rollout.json").read_text())
    result = compare(reference, args.directory / "ids.i32")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

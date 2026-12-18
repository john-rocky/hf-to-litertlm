"""Prepare native streaming calls and compare the two complete utterances."""

import json
from pathlib import Path
import sys

import numpy as np

from metrics import energy, floor, snr

CASES = ("short", "long")


def prepare(out, scratch, variant):
    report = json.loads((out / "convert_report.json").read_text())
    decisions = report.get("decisions") or {}
    recipe = "float32" if variant == "f32" else variant
    if (report.get("status") != "converted_pass" or decisions.get("task") != "chotu-tts"
            or decisions.get("route") != "chotu_streaming" or report.get("recipe") != recipe):
        raise ValueError("expected a passed Chotu streaming folder of the selected recipe")
    for case in CASES:
        with np.load(out / "check" / f"{case}.input.npz") as z:
            ids, commits, widths, lengths, voice = (z[k] for k in ("ids", "commits", "widths", "lengths", "voice"))
        if (any(a.ndim != 1 or a.dtype != np.int64 for a in (ids, commits, widths, lengths))
                or len(lengths) == 0 or np.any(lengths <= 0) or voice.dtype != np.float32
                or not np.isfinite(voice).all() or voice.shape != (1, decisions["voice_dim"])
                or commits.sum() != ids.size or lengths.size != commits.size):
            raise ValueError(f"invalid {case} input")
        prefix = scratch / "fx" / case
        voice.tofile(prefix.with_suffix(".voice"))
        with prefix.with_suffix(".txt").open("w") as f:
            print(len(lengths), int(max(lengths)) * 2, file=f)
            pos = 0
            for width, commit in zip(widths, commits, strict=True):
                if not 0 < commit <= width <= len(ids) - pos:
                    raise ValueError("invalid window")
                print(width, commit, *ids[pos:pos + width], file=f)
                pos += commit


def score(out, scratch, variant, backend, rc):
    check = out / "check"
    images = {}
    for case in CASES:
        row = images[case] = dict(passed=False, snr_db=None, chunks=0)
        try:
            with np.load(check / f"{case}.input.npz") as z:
                expected = z["lengths"].tolist()
            prefix = scratch / "fx" / case
            got = np.fromfile(prefix.with_suffix(".f32"), dtype="<f4")
            lengths = list(map(int, prefix.with_suffix(".lengths").read_text().split()))
            row.update(chunks=len(lengths), lengths=lengths, reference_lengths=expected)
            ref = np.load(check / f"{case}.reference.npy")
            row.update(energy(ref, got))
            row.update(snr_db=snr([row]), passed=lengths == expected and sum(lengths) == got.size)
        except (ValueError, OSError) as exc:
            row["error"] = str(exc)
    pooled = snr(images.values()) if all(r["passed"] for r in images.values()) else None
    passed = rc == "rc=0" and pooled is not None and float(pooled) >= floor(variant)
    result = dict(backend=backend, variant=variant, runner=rc, passed=passed, images=images, snr_db=pooled)
    (check / f"phone_{variant}_{backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if passed else 1


if __name__ == "__main__":
    mode, out, scratch, *args = sys.argv[1:]
    sys.exit({"prepare": prepare, "score": score}[mode](Path(out), Path(scratch), *args))

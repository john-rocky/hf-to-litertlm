"""Run the unpadded reference, fixed control and both LiteRT variants in fresh processes."""

import hashlib
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np

from . import run
from .decision import decide, evaluate


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2, ensure_ascii=False) + "\n")


def features(tmp, index, row):
    raw = (tmp / f"clip{index}.wav").read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["wav_sha256"]:
        raise ValueError("changed WAV")
    audio = run.waveform(raw)
    x = run.fbank(audio)
    n = len(x)
    run.validate(x, (n, 80))
    data = np.pad(x, ((0, run.WINDOW - n), (0, 0))).astype("<f4").tobytes()
    row.update(frames=n, samples=len(audio), input_sha256=hashlib.sha256(data).hexdigest())
    (tmp / "check" / f"clip{index}.bin").write_bytes(struct.pack("<ii", n, row["lang_id"]) + data)
    return x


def read_input(path, row):
    raw = path.read_bytes()
    data = raw[8:]
    if (
        raw[:8] != struct.pack("<ii", row["frames"], row["lang_id"])
        or hashlib.sha256(data).hexdigest() != row["input_sha256"]
    ):
        raise ValueError("fixture header or feature hash mismatch")
    x = np.frombuffer(data, "<f4").reshape(run.WINDOW, 80)
    if not np.isfinite(x).all() or x[row["frames"] :].any():
        raise ValueError("invalid features or padding")
    return x[: row["frames"]].copy()


def measure(tmp, stage):
    rows = json.loads((tmp / "rows.json").read_text())
    product = tmp / "product"
    pieces = json.loads((product / "tokens.json").read_text())
    if stage in ("pytorch", "fixed"):
        from .original import build, models

        nets = models(build(tmp / "source"), fixed=stage == "fixed")
    else:
        nets = run.load(product, stage)
    for i, row in enumerate(rows):
        try:
            ref = tmp / f"ref{i}.npy"
            x = (
                features(tmp, i, row)
                if stage == "pytorch"
                else read_input(tmp / "check" / f"clip{i}.bin", row)
            )
            start = time.monotonic()
            result, enc = run.infer(nets, x, row["lang_id"], pieces, padded=stage != "pytorch")
            result["seconds"] = time.monotonic() - start
            if stage == "pytorch":
                np.save(ref, enc)
            else:
                a, b = (v.astype(np.float64).ravel() for v in (np.load(ref, allow_pickle=False), enc))
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                result.update(
                    max_abs=float(np.abs(a - b).max()),
                    cosine=float(a @ b / norm) if norm else None,
                    ids_equal=result["ids"] == row["pytorch"]["ids"],
                )
            row[stage] = result
        except Exception as exc:
            row[stage] = dict(error=f"{type(exc).__name__}: {exc}")
    save(tmp / "rows.json", rows)


def compare(tmp, child):
    stages = []
    for stage in ("pytorch", "fixed", *run.VARIANTS):
        if stage in run.VARIANTS:
            child("export", stage)
        child("check", stage)
        rows = json.loads((tmp / "rows.json").read_text())
        if stage != "pytorch":
            stages.append(stage)
        gate = evaluate(rows, stages)
        if not gate["passed"]:
            break
    else:
        gate = decide(rows)
    save(tmp / "check" / "comparison.json", dict(gate, rows=rows))
    return gate


if __name__ == "__main__":
    measure(Path(sys.argv[1]), sys.argv[2])

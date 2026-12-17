"""Run the shipped path with its own tokenizer, seed, cache and stop decisions."""

import json
from pathlib import Path
import sys

import numpy as np

from caramel_litert import Runner, write_wav


def cosine(ref, got):
    if ref.shape != got.shape or not np.isfinite(ref).all() or not np.isfinite(got).all():
        return None
    a, b = ref.astype(float).ravel(), got.astype(float).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / denom, -1, 1)) if denom else None


def main(kit, evidence, form):
    runner = Runner(kit)
    rows = []
    for i, request in enumerate(json.loads((evidence / "requests.json").read_text())):
        check = None
        if form == "float32" and i == 0:
            check = evidence / "check"
            check.mkdir(exist_ok=True)
        patches = runner.generate(request["text"], request["voice"], request["seed"], check)
        np.save(evidence / f"{form}_{i}.npy", patches)
        write_wav(evidence / f"{form}_{i}.wav", runner.decode(patches))
        ref = np.load(evidence / f"reference_{i}.npy")
        rows.append(dict(reference_frames=len(ref), frames=len(patches), cosine=cosine(ref, patches)))
        print(form, i, rows[-1], flush=True)
    (evidence / f"{form}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

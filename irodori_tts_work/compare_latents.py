"""Run each LiteRT kit with its own duration prediction and the reference noise."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf

import irodori_tts_litert as base
import irodori_pdd


def cosine(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else None


def synthesize(runner, options, noise, check):
    # Capture the actual first conditional evaluation, including all padding and masks.
    original = base.Graph.__call__
    initial = base.initial_noise

    def traced(graph, **inputs):
        nonlocal check
        result = original(graph, **inputs)
        if check is not None and "x_t" in inputs:
            if inputs["x_t"].shape[1] != 250:
                raise ValueError("first utterance does not fit the 250-frame signature")
            check.mkdir(exist_ok=True)
            np.savez(check / "dit_250.input.npz", **inputs)
            np.save(check / "dit_250.reference.npy", result)
            check = None
        return result

    def shared(seed, frames):
        # A different length already fails the gate. Still collect its transcript.
        return noise.copy() if noise.shape[1] == frames else initial(seed, frames)

    with patch.object(base, "initial_noise", shared), patch.object(base.Graph, "__call__", traced):
        return runner.synthesize(**options)


def main(kit, evidence, form):
    cls = irodori_pdd.Runner if (kit / "dit_pdd.tflite").exists() else base.Runner
    runner = cls(kit)
    rows = []
    for i, req in enumerate(json.loads((evidence / "requests.json").read_text())):
        ref = np.load(evidence / f"reference_{i}.npy")
        noise = np.load(evidence / f"noise_{i}.npy")
        options = req.copy()
        if "clone" in options:
            options["ref_wavs"] = [evidence / f"reference_{options.pop('clone')}.wav"]
        check = evidence / "check" if form == "float32" and i == 0 else None
        result = synthesize(runner, options, noise, check)
        score = cosine(ref, result["latents"])
        rows.append(dict(frames=result["frames"], cosine=score, reference_frames=ref.shape[1]))
        print(form, i, rows[-1], flush=True)
        np.save(evidence / f"{form}_{i}.npy", result["latents"])
        sf.write(evidence / f"{form}_{i}.wav", result["audio"], base.SAMPLE_RATE, subtype="FLOAT")
    (evidence / f"{form}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

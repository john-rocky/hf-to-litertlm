"""Compare complete utterances and 80 ms PCM boundaries using shared noise."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
from speak import RATE, Phonon


def snr(reference, candidate):
    # Include a mismatched tail in the error; no time alignment or gain matching.
    n = max(len(reference), len(candidate))
    a = np.pad(reference.astype(np.float64), (0, n - len(reference)))
    b = np.pad(candidate.astype(np.float64), (0, n - len(candidate)))
    error = np.sum((a - b) ** 2)
    return float(10 * np.log10(np.sum(a * a) / max(error, np.finfo(np.float64).tiny)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "reference", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    runner = Phonon(a.kit, a.threads)
    setup = perf_counter() - start
    noise = np.load(a.reference / "noise.npy")
    rows = []
    for i, ref in enumerate(json.loads((a.reference / "reference.json").read_text())):
        ids = [5] * runner.prefix_len + runner.tokenizer.encode(ref["text"].strip()).ids + [4]
        if ids != ref["ids"]:
            raise ValueError(f"Tokenization differs from the reference for sentence {i + 1}")
        wav, rate = sf.read(a.reference / f"ref_{i}.wav", dtype="float32")
        assert rate == RATE
        start = perf_counter()
        samples = np.concatenate(list(runner.stream(ref["text"], noise=noise)))
        elapsed = perf_counter() - start
        sf.write(a.out / f"litert_{i}.wav", samples, RATE, subtype="FLOAT")
        teacher = np.concatenate(list(runner.decode(np.load(a.reference / f"latents_{i}.npy"))))
        if teacher.shape != wav.shape:
            raise ValueError("The streaming decoder changed the number of reference samples")
        # A window either side of every common internal streaming boundary.
        centers = np.arange(1920, min(len(wav), len(samples)) - 16, 1920)
        idx = (centers[:, None] + np.arange(-16, 16)).ravel()
        rows.append(
            dict(
                text=ref["text"],
                samples=len(samples),
                ref_samples=len(wav),
                seconds=elapsed,
                rtf=elapsed * RATE / len(samples),
                snr_db=snr(wav, samples),
                boundary_snr_db=snr(wav[idx], samples[idx]) if len(idx) else None,
                codec_snr_db=snr(wav, teacher),
                codec_boundary_snr_db=snr(wav[idx], teacher[idx]) if len(idx) else None,
            )
        )
        print(i + 1, rows[-1], flush=True)
    result = dict(
        setup_seconds=setup,
        threads=a.threads,
        rows=rows,
        rtf=sum(r["seconds"] for r in rows) * RATE / sum(r["samples"] for r in rows),
    )
    (a.out / "comparison.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

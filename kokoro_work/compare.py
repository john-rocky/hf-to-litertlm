"""Compare independently predicted durations and waveforms with an upstream reference run."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from speak import Kokoro


def compare(model, reference, out, threads, voice_pack=None):
    ref = json.loads((reference / "reference.json").read_text())
    runner = Kokoro(model, threads, voice_pack)
    if runner.config["voice"] != ref["voice"]:
        raise ValueError("model and reference voice differ")
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(ref["rows"]):
        noise = np.load(reference / f"noise_{i}.npy")
        start = time.perf_counter()
        audio, durations = runner.synthesize(row["phonemes"], ref["speed"], ref["seed"], noise)
        elapsed = time.perf_counter() - start
        gold, sr = sf.read(reference / f"ref_{i}.wav")
        if sr != 24000 or audio.shape != gold.shape or not np.isfinite(audio).all():
            raise ValueError(f"invalid waveform for sentence {i + 1}")
        snr = 10 * np.log10(np.sum(gold**2) / np.sum((gold - audio) ** 2))
        sf.write(out / f"litert_{i}.wav", audio, sr, subtype="FLOAT")
        rows.append(
            dict(
                text=row["text"],
                durations=durations.tolist(),
                exact=durations.tolist() == row["durations"],
                samples=len(audio),
                snr_db=float(snr),
                seconds=elapsed,
                rtf=elapsed * sr / len(audio),
            )
        )
        print(i + 1, rows[-1]["exact"], snr, elapsed, flush=True)
    (out / "comparison.json").write_text(json.dumps(dict(threads=threads, rows=rows), indent=2))
    if not all(row["exact"] for row in rows):
        raise ValueError("token durations differ; see comparison.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--voice-pack", type=Path, help="LiteRT enrolled raw pack")
    ap.add_argument("--threads", type=int, default=4)
    compare(**vars(ap.parse_args()))

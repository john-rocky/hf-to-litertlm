"""Free runs and independent checks with reference history and reference frames."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

if __package__:
    from .speak import Runner, tokenize
else:
    from speak import Runner, tokenize


def snr(a, b):
    # Penalize missing or extra samples, never align, rescale or crop.
    for wave in (a, b):
        if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.any():
            raise ValueError("expected a finite, non-silent mono waveform")
    n = max(a.size, b.size)
    diff = np.pad(a.astype(float), (0, n - a.size)) - np.pad(b.astype(float), (0, n - b.size))
    return float(10 * np.log10(np.sum(a.astype(float) ** 2) / max(1e-30, np.sum(diff**2))))


def agreement(a, b):
    n = min(len(a), len(b))
    x, y = a[:n].astype(float), b[:n].astype(float)

    def cosine(x, y):
        return float(np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y)))

    return {
        "overlap": n,
        "cosine": cosine(x, y),
        "frame_cosine": cosine(x[:, -1], y[:, -1]),
        "step_cosine": [cosine(x[:, j], y[:, j]) for j in range(x.shape[1])],
        "max_abs": float(np.max(abs(x - y))),
        "rmse": float(np.mean((x - y) ** 2) ** 0.5),
    }


def trace(runner, ids, trajectory, mu):
    for steps, hidden in runner.generate(ids):
        trajectory.append(steps)
        mu.append(hidden)
        yield steps[-1]


def capture(graph, check, name, outputs):
    """Record the first invocation before the host updates its cache in place."""
    saved = False

    def call(**inputs):
        nonlocal saved
        result = graph(**inputs)
        if not saved:
            np.savez(check / f"{name}.input.npz", **inputs)
            ref = np.concatenate([result[key].ravel() for key in outputs])
            np.save(check / f"{name}.reference.npy", ref)
            saved = True
        return result

    return call


def compare(kit, ref, out, check=None):
    import soundfile as sf

    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(kit)
    if check is not None:
        check.mkdir(exist_ok=True)
        runner.base[0] = capture(runner.base[0], check, "base_lm_0", ("hidden", "kv"))
        runner.diffusion = capture(runner.diffusion, check, "diffusion", ("next_x",))
    meta = json.loads((ref / "reference.json").read_text())
    for key in ("steps", "seed"):
        if meta[key] != runner.cfg[key]:
            raise ValueError(f"{key} mismatch")
    rows = []
    for i, src in enumerate(meta["rows"]):
        r = np.load(ref / f"{i}.npz")
        wav, rate = sf.read(ref / f"{i}.wav", dtype="float32")
        assert rate == 48000
        start = time.perf_counter()
        ids = tokenize(runner.tokenizer, src["text"])
        if not np.array_equal(ids, r["ids"]):
            raise ValueError("tokenizer mismatch")
        trajectory, mu = [], []

        pcm = np.concatenate(list(runner.decode(trace(runner, ids, trajectory, mu))))
        elapsed = time.perf_counter() - start
        steps = np.stack(trajectory)
        sf.write(out / f"{i}.wav", pcm, rate, subtype="FLOAT")
        np.savez(out / f"{i}.npz", steps=steps, frames=steps[:, -1], mu=mu, ids=ids)
        codec = np.concatenate(list(runner.decode(r["frames"])))
        if not np.array_equal(steps[:, 0], runner.noise[: len(steps), 0]) or not np.array_equal(
            r["steps"][:, 0], runner.noise[: len(r["steps"]), 0]
        ):
            raise ValueError("initial noise mismatch")
        row = {
            "text": src["text"],
            "patches": len(steps),
            "ref_patches": len(r["frames"]),
            "seconds": elapsed,
            "rtf": elapsed * rate / len(pcm),
            "free": agreement(r["steps"], steps),
            "snr_db": snr(wav, pcm),
            "codec_snr_db": snr(wav, codec),
        }
        print("free", i, row, flush=True)
        rows.append(row)
    rtf = sum(x["seconds"] for x in rows) / (0.16 * sum(x["patches"] for x in rows))
    for i, row in enumerate(rows):
        r = np.load(ref / f"{i}.npz")
        steps, mu = zip(*runner.generate(r["ids"], force=r["frames"]))
        row["forced"] = agreement(r["steps"], np.stack(steps))
        row["forced"]["mu_max_abs"] = float(np.max(abs(r["mu"] - mu)))
        np.savez(out / f"forced_{i}.npz", steps=steps, mu=mu)
        print("forced", i, row["forced"], flush=True)
    (out / "comparison.json").write_text(json.dumps({"rows": rows, "rtf": rtf}, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "ref", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--check", type=Path)
    compare(**vars(parser.parse_args()))

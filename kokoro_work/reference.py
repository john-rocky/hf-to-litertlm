"""Run the pinned upstream CPU model. Capture the random excitation for paired comparisons."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from kokoro import KModel, KPipeline
from phonemizer.backend.espeak.wrapper import EspeakWrapper


def reference(source, texts, out, voice, speed, seed, voice_pack=None):
    out.mkdir(parents=True, exist_ok=True)
    model = (
        KModel(
            repo_id="hexgrad/Kokoro-82M",
            config=str(source / "config.json"),
            model=str(source / "kokoro-v1_0.pth"),
        )
        .cpu()
        .eval()
    )
    pipeline = KPipeline(lang_code=voice[0], repo_id=model.repo_id, model=False)
    if voice_pack is None:
        pack = torch.load(source / "voices" / f"{voice}.pt", weights_only=True)
    else:
        pack = torch.from_numpy(np.fromfile(voice_pack, dtype="<f4").reshape(510, 1, 256))
    rows = []
    for i, text in enumerate(json.loads(texts.read_text())):
        (segment,) = pipeline(text)
        phones = segment.phonemes
        # Upstream uses randn_like on a non-contiguous harmonic tensor. Record the
        # actual random input so different runtimes compare the same synthesis.
        noise = []
        randn_like = torch.randn_like

        def capture(x, *args, **kwargs):
            result = randn_like(x, *args, **kwargs)
            if x.shape[-1] == 9:
                noise.append(result.numpy().copy())
            return result

        torch.manual_seed(seed)
        start = time.perf_counter()
        with torch.inference_mode(), patch.object(torch, "randn_like", capture):
            result = model(phones, pack[len(phones) - 1], speed, return_output=True)
        elapsed = time.perf_counter() - start
        samples = result.audio.numpy()
        sf.write(out / f"ref_{i}.wav", samples, 24000, subtype="FLOAT")
        np.save(out / f"noise_{i}.npy", noise[0].reshape(-1, 9))
        rows.append(
            dict(
                text=text,
                phonemes=phones,
                durations=result.pred_dur.tolist(),
                samples=len(samples),
                seconds=elapsed,
            )
        )
    meta = dict(
        voice=voice,
        speed=speed,
        seed=seed,
        threads=torch.get_num_threads(),
        espeak_ng=".".join(map(str, EspeakWrapper().version)),
        packages={
            p: version(p)
            for p in ["kokoro", "misaki", "espeakng-loader", "en-core-web-sm", "torch", "transformers"]
        },
        rows=rows,
    )
    (out / "reference.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "texts", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--voice-pack", type=Path, help="upstream enrolled raw pack")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    reference(**vars(ap.parse_args()))

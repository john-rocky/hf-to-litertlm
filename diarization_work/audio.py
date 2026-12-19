"""Reproduce the corpus. Build the short mixtures with the reference environment."""

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
DATA = HERE / "audio"
VOX = "https://huggingface.co/datasets/ggfox00000/dia-voxconverse-test/resolve/7e3ea2807400b9ed79451e20513f7a50ac4fd846"
VOICES = ("bjruf", "bidnq", "dgvwu")
MIX = ("brief", "single", "pauses", "overlap", "bilingual")
NAMES = VOICES + MIX


def phone_files(pipeline):
    suffixes = ["wav", "reference.npy", "reference.rttm", "truth.rttm"]
    if pipeline:
        suffixes.append("inputs.npz")
    return [f"check/{VOICES[0]}.{suffix}" for suffix in suffixes]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, name, sha):
    from hub_retry import urlopen

    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "diarization"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "ATTRIBUTION.md", cache / "ATTRIBUTION.md")
    path = cache / name
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            with urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, tmp)
        Path(tmp.name).replace(path)
    if digest(path) != sha:
        raise ValueError(f"wrong SHA-256 for {name}")
    return path


def prepare(root):
    from diarization_work.score import parse
    from diarization_work.run import rttm

    pins = json.loads((DATA / "pins.json").read_text())
    for name in VOICES:

        def get(kind, ext):
            f = name + "." + ext
            return fetch(f"{VOX}/{kind}/test/{f}", f, pins[f])

        rate, samples = wavfile.read(get("audio", "wav"))
        if rate != 16000 or len(samples) < 220 * rate or samples.ndim != 1:
            raise ValueError("incomplete VoxConverse recording " + name)
        wavfile.write(root / (name + ".wav"), rate, samples[: 220 * rate])
        turns = parse(get("rttm", "rttm").read_text())
        clipped = [(a, min(b, 220), s) for a, b, s in turns if a < 220]
        (root / (name + ".rttm")).write_text(rttm(name, clipped))
    for name in MIX:
        for ext in (".wav", ".rttm"):
            shutil.copyfile(DATA / (name + ext), root / (name + ext))
    for name in NAMES:
        for ext in (".wav", ".rttm"):
            f = name + ext
            if digest(root / f) != pins["recordings"][f]:
                raise ValueError("recording checksum mismatch: " + f)


def build():
    import pyarrow.parquet as pq
    import soundfile as sf
    from diarization_work.run import rttm

    manifest = json.loads((HERE.parent / "asr/fleurs_test.json").read_text())
    clips = {}
    for lang in ("en_us", "fr_fr"):
        url = f"https://huggingface.co/datasets/google/fleurs/resolve/{manifest['revision']}/parquet-data/{lang}/test-00000-of-00001.parquet"
        file = fetch(url, lang + ".parquet", manifest["sha256"][lang])
        for batch in pq.ParquetFile(file).iter_batches(batch_size=16, use_threads=False):
            for row in batch.to_pylist():
                key = (lang, row["gender"])
                x, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if key in clips or len(x) < 7 * rate:
                    continue
                if rate != 16000 or x.ndim != 1:
                    raise ValueError("invalid FLEURS WAV")
                voiced = np.flatnonzero(abs(x) > 0.02 * abs(x).max())
                if len(voiced) and voiced[-1] - voiced[0] >= rate * 7:
                    print(key, row["audio"]["path"])
                    clips[key] = x[voiced[0] : voiced[-1] + 1]
            if len([k for k in clips if k[0] == lang]) == 2:
                break
    a, b, c, d = (clips[k] for k in sorted(clips))
    # Each source utterance is one turn. Repeated utterances retain their label.
    recipes = [[a], [b, b, b], [c, d, c], [a, b, a, b], [a, d, c, b]]
    for name, recipe, gap, pad in zip(MIX, recipes, [0, 0.6, 1, -1.2, -0.55], [0, 0, 2, 0, 0.4]):
        track = np.zeros(40 * 16000, "f")
        start = round(pad * 16000)
        turns = []
        for x in recipe:
            clip = x[: 7 * 16000]
            stop = start + len(clip)
            track[start:stop] += clip
            speaker = next(i for i, y in enumerate((a, b, c, d)) if y is x)
            turns.append((start / 16000, stop / 16000, f"reader{speaker}"))
            start = stop + round(gap * 16000)
        track = track[: stop + round(pad * 16000)]
        wavfile.write(DATA / (name + ".wav"), 16000, np.rint(track / abs(track).max() * 30000).astype("<i2"))
        (DATA / (name + ".rttm")).write_text(rttm(name, turns))


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "scripts")]
    build()

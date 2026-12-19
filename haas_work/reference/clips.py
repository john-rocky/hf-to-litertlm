"""Fixed selection from the checked FLEURS test parquet. No recognition results enter selection."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf


def prepare(path, digest, folder, speaker):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("FLEURS test parquet SHA-256 differs")
    data = pq.read_table(path, columns=["id", "audio", "gender", "raw_transcription"], use_threads=False)
    features = json.loads(data.schema.metadata[b"huggingface"])["info"]["features"]
    names = features["gender"]["names"]
    pool = []
    for batch in data.to_batches(max_chunksize=16):
        for row in batch.to_pylist():
            audio = row["audio"]
            x, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
            if rate != 16000 or x.ndim != 1:
                raise ValueError("expected mono 16 kHz FLEURS audio")
            key = Path(audio["path"]).stem
            pool.append((dict(id=key, prompt=row["id"], text=row["raw_transcription"],
                              gender=names[row["gender"]].upper(), samples=len(x),
                              sha256=hashlib.sha256(audio["bytes"]).hexdigest()), x))
    pool.sort(key=lambda pair: (pair[0]["prompt"], pair[0]["id"]))
    manifest, used = [], set()

    def save(name, x, text, parts):
        if not 320 <= len(x) <= 480000:
            raise ValueError(f"invalid length for {name}")
        np.save(folder / name, x)
        manifest.append(dict(id=name, reference=text, sources=parts, samples=len(x),
                             window=10 if len(x) <= 160000 else 30,
                             pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest()))

    for gender, short, count in (("FEMALE", True, 10), ("MALE", True, 26),
                                 ("FEMALE", False, 20), ("MALE", False, 4)):
        for row, x in pool:
            if (row["prompt"] in used or row["gender"] != gender
                    or (len(x) <= 160000) != short or len(x) > 480000):
                continue
            used.add(row["prompt"])
            save(row["id"], x, row["text"], [row])
            count -= 1
            if count == 0:
                break
        if count:
            raise ValueError(f"missing FLEURS recordings for {gender}, short={short}")

    for i in range(5):
        (a, x), (b, y) = next(((a, x), (b, y)) for a, x in pool if a["prompt"] not in used
                               for b, y in pool if b["prompt"] not in used and a["prompt"] != b["prompt"]
                               and 400000 <= len(x) + len(y) <= 480000)
        used.update((a["prompt"], b["prompt"]))
        save(f"join{i}", np.concatenate((x, y)), a["text"] + b["text"], [a, b])

    save("silence", np.zeros(48000, "f"), "", [])
    save("noise", np.random.default_rng(42).normal(0, .02, 48000).astype("f"), "", [])
    save("tone", (.1 * np.sin(2 * np.pi * 440 * np.arange(48000) / 16000)).astype("f"), "", [])
    if speaker:
        by_id = {a["id"]: (a, x) for a, x in pool}
        a, x = by_id["17808260654685775088"]
        b, y = by_id["7913874092090795538"]
        np.save(folder / "enroll", x[:80000])
        def unit(z):
            return z / np.sqrt(np.mean(z * z))
        mix = unit(x[80000:240000]) + unit(y[:160000])
        for name in ("control", "mix"):
            save(name, mix * (.9 / np.max(np.abs(mix))), None, [a, b])
    if len(set(r["id"] for r in manifest)) != len(manifest) or len(used) != 70:
        raise ValueError("duplicate recording or prompt")
    (folder / "clips.json").write_text(json.dumps(manifest, ensure_ascii=False))
    return manifest

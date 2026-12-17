"""Prepare matched mono PCM16 clips in the locked ASR (Parquet) environment."""
import hashlib
import io
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
import soundfile as sf

from smoke import dummy_clips


def fleurs_clips(path, digest):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("FLEURS test parquet sha256 differs")
    # The sentence ID repeats across recordings. Use stable file order for ties.
    data = pq.read_table(path, columns=["id", "audio", "raw_transcription"], use_threads=False)
    ids = data.column("id").to_pylist()
    for i in sorted(range(len(ids)), key=ids.__getitem__)[:30]:
        row = data.slice(i, 1).to_pylist()[0]
        audio = row["audio"]
        x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        yield f"{ids[i]}/{Path(audio['path']).name}", x, sr, row["raw_transcription"]


def main(work):
    plan = json.loads((work / "plan.json").read_text())
    clips, excluded = [], []
    for lang, spec in plan.items():
        n = spec["count"]
        rows = list(dummy_clips(None, n, spec["path"]) if lang == "en" else
                    fleurs_clips(spec["path"], spec["sha256"]))
        if len(rows) != n or len(set(r[0] for r in rows)) != n:
            raise ValueError(f"expected {n} distinct recordings for {lang}")
        for name, x, sr, text in rows:
            if sr != 16000 or x.ndim != 1:
                raise ValueError(f"expected 16 kHz mono for {name}")
            row = dict(id=name, language=lang, samples=len(x), reference=text)
            if len(x) > 30 * sr:
                excluded.append(row)
                continue
            # Use precisely this WAV for both engines (FLEURS stores float WAV).
            row["file"] = f"{len(clips)}.wav"
            sf.write(work / row["file"], x, sr, subtype="PCM_16")
            clips.append(row)
    (work / "clips.json").write_text(json.dumps(dict(clips=clips, excluded=excluded), ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

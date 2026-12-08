#!/usr/bin/env python3
"""TeamUNIVA/ko_asr_benchmarks fleurs_ko (parquet) -> a fixture folder in the form qwen3_asr17_work/common.py reads:
<dir>/meta.json and <dir>/ko/<id>.wav (16 kHz mono PCM16). The first N rows.

    python ko/make_fixture.py <parquet> <out_dir> <N>
"""
import io
import json
import os
import sys
import wave

import pyarrow.parquet as pq

src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = pq.read_table(src).slice(0, n).to_pylist()
os.makedirs(os.path.join(out, "ko"), exist_ok=True)
clips = []
for r in rows:
    data = r["audio"]["bytes"]
    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, r["id"]
        frames = w.getnframes()
    rel = f"ko/{r['id']}.wav"
    with open(os.path.join(out, rel), "wb") as f:
        f.write(data)
    clips.append({"name": r["id"], "path": rel, "source": {"dataset": "TeamUNIVA/ko_asr_benchmarks fleurs_ko"},
                  "duration_s": round(frames / 16000, 3), "num_samples": frames,
                  "reference_text": {"raw_transcription": r["text"], "text_tn": r["text_tn"],
                                     "text_itn": r["text_itn"]}})
json.dump({"clips": clips}, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=1)
print(f"{len(clips)} clips, {sum(c['duration_s'] for c in clips):.1f} s -> {out}")

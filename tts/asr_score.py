"""The TTS gate's intelligibility score: Whisper transcribes the author's audio and the LiteRT audio of the same texts.

    uv run --frozen --project tts python tts/asr_score.py <wav dir> <texts json> --json asr.json [--snapshot DIR]

<wav dir> holds ref_<i>_s<seed>.wav (the author's qwen-tts output, sampled) and <form>_<i>_s<seed>.wav
(tts/gate_qwen3_tts.py's sampled runs of each talker form). A quantized talker does not repeat the float model's
codes frame for frame (a near tie in the 15 residual codes flips, and the run goes its own way), so its audio is
judged the way speech is: word error rate of a fixed ASR model against the text, next to the same score of the
author's audio. Corpus WER = word edits summed over every file of a form / words summed; lowercase, punctuation
removed (the gate's texts have no numbers).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ASR = ("openai/whisper-small.en", "e8727524f962ee844a7319d92be39ac1bd25655a")  # Apache-2.0


def words(s):
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split()


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav_dir")
    ap.add_argument("texts")
    ap.add_argument("--json", required=True)
    ap.add_argument("--snapshot", help="local snapshot of the pinned Whisper scorer")
    a = ap.parse_args()
    import librosa
    import soundfile as sf
    import torch
    from transformers import pipeline

    torch.set_num_threads(8)
    source = {"model": a.snapshot} if a.snapshot else {"model": ASR[0], "revision": ASR[1]}
    asr = pipeline("automatic-speech-recognition", **source, device="cpu")
    texts = json.loads(Path(a.texts).read_text())
    wd = Path(a.wav_dir)
    files = {}  # form -> [(text index, path)], from <form>_<i>[_s<seed>].wav
    for p in sorted(wd.glob("*_*.wav")):
        parts = p.stem.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            files.setdefault(parts[0], []).append((int(parts[1]), p))
    res = {"asr": {"model": ASR[0], "revision": ASR[1]}, "forms": {}}
    for form, items in sorted(files.items()):
        rows, ed, nw = [], 0, 0
        for i, p in items:
            text = texts[i]
            wav, sr = sf.read(str(p), dtype="float32")
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
            hyp = asr({"raw": wav.astype(np.float32), "sampling_rate": 16000})["text"].strip()
            e, n = edits(words(text), words(hyp)), len(words(text))
            ed, nw = ed + e, nw + n
            rows.append({"file": p.name, "text": text, "transcript": hyp, "edits": e, "words": n,
                         "seconds": round(len(wav) / 16000, 2)})
            print(f"{p.stem}: {e}/{n} edits: {hyp!r}", flush=True)
        res["forms"][form] = {"wer": round(ed / max(nw, 1), 4), "edits": ed, "words": nw, "texts": rows}
    Path(a.json).write_text(json.dumps(res, indent=2))
    print("ASR_SCORE " + " ".join(f"{f}={d['wer']}" for f, d in res["forms"].items()))


if __name__ == "__main__":
    main()

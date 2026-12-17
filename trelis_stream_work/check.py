"""Run the same streaming host with either the original float32 layers or LiteRT CPU."""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

CASES = [f"{chapter}-{i:04d}" for chapter in ("1089-134686", "1188-133604", "121-121726", "1221-135766")
         for i in range(10)]
PHONE_CASES = CASES[:10]


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j-1] + (x != y), prev[j] + 1, row[-1] + 1))
    return row[-1]


def score(key, reference, original, litert):
    ref, src, hyp = map(words, (reference, original, litert))
    return dict(id=key, words=len(ref), original_words=len(src), original_edits=edits(ref, src),
                litert_edits=edits(ref, hyp), versus_original=edits(src, hyp),
                lost_text=bool(original.strip() and not litert.strip()))


def totals(rows):
    return {k: sum(r[k] for r in rows) for k in
            ("words", "original_words", "original_edits", "litert_edits", "versus_original", "lost_text")}


def passed(rows):
    """Compare corpus counts before rounding, including equality at both limits."""
    if len(rows) != len(CASES) or {r["id"] for r in rows} != set(CASES):
        return False
    t = totals(rows)
    return (t["words"] > 0 and t["original_words"] > 0 and not t["lost_text"]
            and 100 * (t["litert_edits"] - t["original_edits"]) <= t["words"]
            and 50 * t["versus_original"] <= t["original_words"])


def summary(rows):
    t = totals(rows)
    result = dict(t, threads=4, clips=len(rows), audio_seconds=sum(r["samples"] for r in rows) / 16000,
                  original_wer=t["original_edits"] / t["words"], litert_wer=t["litert_edits"] / t["words"],
                  wer_vs_original=t["versus_original"] / t["original_words"] if t["original_words"] else None)
    result["pass"] = passed(rows)
    for key in ("transcript", "tokens", "decisions"):
        result["identical_" + key] = sum(r["original"][key] == r["litert"][key] for r in rows)
    for engine in ("original", "litert"):
        for clock in ("cpu", "wall"):
            seconds = sum(r[engine][clock + "_seconds"] for r in rows)
            result[f"{engine}_{clock}_seconds_per_audio_second"] = seconds / result["audio_seconds"]
    return result


def timed(engine, mel):
    cpu, wall = time.process_time(), time.perf_counter()
    result = engine.generate(mel)
    result.update(cpu_seconds=time.process_time() - cpu, wall_seconds=time.perf_counter() - wall)
    return result


def original(snapshot, dest, work):
    import numpy as np
    import torch
    from fixed import prepare
    from host import Recognizer
    from transformers import WhisperFeatureExtractor

    class Eager:
        def __init__(self, folder, name):
            self.module = prepare(snapshot, name)[0].eval()

        def __call__(self, signature, *args):
            result = self.module(*(torch.from_numpy(x) for x in args))
            return tuple(t.numpy() for t in (result if isinstance(result, tuple) else (result,)))

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    extractor = WhisperFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    with torch.no_grad():
        engine = Recognizer(dest, Eager)
        rows = {}
        for key in CASES:
            pcm = np.fromfile(work / f"{key}.pcm", "<i2")
            waveform = np.pad(pcm.astype(np.float32) / 32768, (0, -len(pcm) % 7680 + 15360))
            feat = extractor(waveform, sampling_rate=16000, padding=False, truncation=False, return_tensors="np")
            mel = feat.input_features.reshape(128, -1, 48).transpose(1, 0, 2).copy()
            np.save(work / f"{key}.npy", mel)
            rows[key] = timed(engine, mel)
            print("original", key, rows[key]["transcript"], flush=True)
    (work / "original.json").write_text(json.dumps(rows))


def litert(dest, work):
    import numpy as np
    from host import Recognizer

    check = dest / "check"
    check.mkdir()
    (work / "LibriSpeech-LICENSE.txt").replace(check / "LibriSpeech-LICENSE.txt")
    labels = json.loads((work / "labels.json").read_text())
    baseline = json.loads((work / "original.json").read_text())
    engine = Recognizer(dest)
    rows, phone = [], []
    for key in CASES:
        source = baseline[key]
        audio = work / f"{key}.pcm"
        mel = np.load(work / f"{key}.npy")
        result = timed(engine, mel)
        print("litert", key, result["transcript"], flush=True)
        counts = score(key, labels[key], source["transcript"], result["transcript"])
        rows.append(dict(counts, samples=audio.stat().st_size // 2, chunks=len(mel),
                         mel_sha256=hashlib.sha256(mel).hexdigest(), reference=labels[key],
                         original=source, litert=result))
    for key in PHONE_CASES:
        pcm = np.fromfile(work / f"{key}.pcm", "<i2")
        portable = np.fromfile(work / f"{key}.pcm.mel", "<f4").reshape(-1, 128, 48)
        if len(portable) != (len(pcm) + 7679) // 7680 + 2:
            raise ValueError(f"bad portable features for {key}")
        ref = dict(engine.generate(portable), id=key, samples=len(pcm), original=baseline[key]["transcript"],
                   pcm_sha256=hashlib.sha256(pcm).hexdigest(), reference=labels[key])
        phone.append(ref)
        np.savez(check / f"{key}.input.npz", pcm=pcm)
        (check / f"{key}.reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    (dest / "phone/baseline.json").write_text(json.dumps(phone, indent=2) + "\n")
    sizes = {p.name: p.stat().st_size for p in sorted(dest.glob("*.tflite"))}
    report = dict(summary=summary(rows), graph_bytes=sizes, clips=rows)
    (dest / "asr_gate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "original":
        original(*map(Path, sys.argv[2:]))
    else:
        litert(*map(Path, sys.argv[2:]))

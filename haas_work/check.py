"""Compare the exported graphs with the frozen reference on exactly the planned inputs."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from .gate import SILENT, decide
from .transcribe import Pipeline, Text, enroll

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_asr import edits, units


def compare(row, ref, ids, text):
    first = next((i for i, (l, r) in enumerate(zip(ref["ids"], ids)) if l != r),
                 min(len(ids), len(ref["ids"])) if ids != ref["ids"] else None)
    a, b = (units(t, "ja_jp") for t in (ref["text"], text))
    truth = units(row["reference"] or "", "ja_jp")
    return dict(id=row["id"], reference=row["reference"], original=ref["text"], litert=text,
                original_ids=ref["ids"], litert_ids=ids, first_difference=first,
                units=len(truth), original_units=len(a), original_edits=edits(truth, a) if row["reference"] is not None else None,
                litert_edits=edits(truth, b) if row["reference"] is not None else None,
                vs_original=edits(a, b), equal_ids=ids == ref["ids"])


def score(rows, manifest, speaker, neutral):
    expected = [r["id"] for r in manifest if r["sources"] and r["reference"] is not None]
    speech = [r for r in rows if r["id"] in expected]
    totals = {k: sum(row[k] for row in speech) for k in ("units", "original_units", "original_edits",
                                                          "litert_edits", "vs_original", "equal_ids")}
    totals["clips"] = len(speech)
    silence = {r["id"]: bool(r["original"].strip()) == bool(r["litert"].strip())
               for r in rows if r["id"] in SILENT}
    focus = None
    if speaker:
        focus = {r["id"]: r["equal_ids"] and r["original"] == r["litert"]
                 for r in rows if r["id"] in ("control", "mix")}
        focus["neutral"] = neutral
    return decide(totals, expected, [r["id"] for r in speech], silence, focus)


def main(work, variant, seconds):
    settings = json.loads((work / "runner.json").read_text())
    manifest = json.loads((work / "clips.json").read_text())
    refs = [json.loads(line) for line in (work / "reference.jsonl").read_text().splitlines()]
    if [r["id"] for r in refs] != [r["id"] for r in manifest]:
        raise ValueError("incomplete reference")
    text = Text(str(work / "tokenizer.model"))
    voice = None
    neutral = None
    cosine = None
    if settings["speaker"] and seconds == 10:
        voice = enroll(work, np.load(work / "enroll.npy"))
        target = np.load(work / "voiceprint.npy")
        cosine = float(voice.ravel().astype("d") @ target.ravel().astype("d") /
                       (np.linalg.norm(voice.astype("d")) * np.linalg.norm(target.astype("d"))))
    pipe = Pipeline(work, settings, variant, seconds)
    rows = {m: [] for m in settings["modes"]}
    for row, ref in zip(manifest, refs, strict=True):
        if row["window"] != seconds:
            continue
        key = row["id"]
        x = np.load(work / (key + ".npy"))
        if hashlib.sha256(x.tobytes()).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"{key} audio changed")
        start = time.monotonic()
        enc, length = pipe.encode(x, voice if key == "mix" else None, key == "mix")
        if key == "control":
            off, _ = pipe.encode(x, voice, False)
            neutral = all(off[k].tobytes() == enc[k].tobytes() for k in enc)
        for mode in rows:
            ids = pipe.ids(enc, length, mode)
            rows[mode].append(compare(row, ref[mode], ids, text(ids).strip()))
        print(variant, key, round(time.monotonic()-start, 3), flush=True)
    (work / f"{variant}{seconds}.json").write_text(json.dumps(
        dict(neutral=neutral, voiceprint_cosine=cosine, rows=rows), ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))

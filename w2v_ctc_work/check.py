"""Compare the exported runner to the original on the pinned test split."""
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
from huggingface_hub import hf_hub_download

from paired_asr import edits
from . import run
from .decision import decide

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "w2v_ctc_work/reference"
PINS = ROOT / "asr/fleurs_test.json"


def published_counts(path, published, p):
    token_frames = token_matches = 0
    if len(published):
        if len(published) != len(path):
            raise ValueError("external path length mismatch")
        # The union counts insertions as well as omissions and never credits shared blanks.
        active = (published != p["blank_id"]) | (path != p["blank_id"])
        token_frames = int(active.sum())
        token_matches = int(((path == published) & active).sum())
    return token_frames, token_matches


def measure(r, audio, p, vocab, runner, ref):
    ids, spans = run.normalize(r["transcript"], vocab, p)
    columns = sorted(set(ids) | {p["blank_id"]})
    begin = time.monotonic()
    frames, logp = run.emissions(audio, p, columns, runner)
    r["litert_s"] = round(time.monotonic() - begin, 4)
    original = ref["frames"]
    if len(frames) != len(original) or len(frames) != run.frame_count(len(audio), p):
        raise ValueError("frame count differs")
    a, b = [run.greedy(path, vocab, p) for path in (original, frames)]
    path, expected = run.align(ref["logp"], ids, spans, columns, p)
    _, got = run.align(logp, ids, spans, columns, p)
    diff = np.abs(got - expected)
    token_frames, token_matches = published_counts(path, ref["published"], p)
    r.update(original=a, litert=b, normalized=" ".join(w for w, _, _ in spans),
             frames=len(frames), same=int((frames == original).sum()), chars=len(a), edits=edits(a, b),
             same_emptiness=bool(a) == bool(b), boundaries=diff.size, exact=int((diff == 0).sum()),
             within_one=int((diff <= 1).sum()), max_shift=int(diff.max(initial=0)),
             token_frames=token_frames, token_matches=token_matches,
             original_boundaries=expected.tolist(), litert_boundaries=got.tolist())


def compare(cv, report, tmp, child):
    pins = json.loads(PINS.read_text())
    product = tmp / "product"
    vocab = json.loads((product / "vocab.json").read_text())
    chosen = report["decisions"]["languages"]
    plan = {}
    # With no English in the paired test, reserve ten original-only English
    # recordings for the independent test of Viterbi. They never affect paired rates.
    for lang in dict.fromkeys([*chosen, "en_us"]):
        file = f"parquet-data/{lang}/test-00000-of-00001.parquet"
        path = hf_hub_download(pins["repo"], file, repo_type="dataset", token=False, revision=pins["revision"])
        count = max(10, (60 + len(chosen) - 1) // len(chosen)) if lang in chosen else 10
        plan[lang] = dict(count=count, path=path, sha256=pins["sha256"][lang], external_only=lang not in chosen)
    cv.write_json(tmp / "clips.json", plan)
    check = tmp / "check"
    check.mkdir()
    shutil.copyfile(ROOT / "w2v_ctc_work/NOTICE.txt", check / "NOTICE.txt")
    child(cv, report, "reference", [os.environ.get("UV", "uv"), "run", "--frozen", "--project", REF,
                                    "python", "-m", "w2v_ctc_work.original", tmp])
    report["stage"] = "gate"
    cv.write_report(report)
    data = json.loads((tmp / "original.json").read_text())
    rows = data.pop("clips")
    expected = json.loads((tmp / "expected.json").read_text())
    p = json.loads((product / "params.json").read_text())
    runner = run.Runner(product, p)
    for i, r in enumerate(rows):
        try:
            with np.load(tmp / f"{i}.npz") as ref:
                if r["kind"] == "external":
                    ids, spans = run.normalize(r["transcript"], vocab, p)
                    columns = sorted(set(ids) | {p["blank_id"]})
                    path, _ = run.align(ref["logp"], ids, spans, columns, p)
                    frames, matches = published_counts(path, ref["published"], p)
                    r.update(token_frames=frames, token_matches=matches, frames=len(path))
                    continue
                measure(r, np.load(tmp / f"{i}.npy"), p, vocab, runner, ref)
            print("LiteRT", i, r["id"], r["same"], "/", r["frames"], r["edits"], flush=True)
        except Exception as exc:
            r["error"] = str(exc) or type(exc).__name__
            print("error", r["id"], r["error"], flush=True)
    result = decide(rows, expected, chosen)
    for spec in plan.values():
        del spec["path"]
    result.update(fleurs=dict(repo=pins["repo"], revision=pins["revision"], languages=plan),
                  reference=data, runtime=f"{platform.system()} {platform.machine()} CPU",
                  normalization="NFC whitespace words, exact/lower/upper then NFD fallback, skip unsupported",
                  dropped_languages=report["decisions"]["dropped_languages"])
    cv.write_json(check / "comparison.json", dict(result, rows=rows))
    print(json.dumps(result, indent=2))
    return result

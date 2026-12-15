"""Prepare the pinned LibriSpeech clips in asr/ and score the NAR host in the converter environment."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from granite_nar import Recognizer, RATE
from smoke import dummy_clips, edits, words


def prepare(folder, parquet, count):
    for cid, samples, sr, ref in dummy_clips(None, count, parquet):
        if sr != RATE or samples.ndim != 1:
            raise ValueError(f"unexpected audio format for {cid}")
        np.savez(folder / (cid + ".npz"), samples=samples, ref=ref)


def compare(trace, ref):
    """Compare the same positions only. A changed draft changes the input to the editor."""
    errors = {}
    same = np.array_equal(trace["draft"], ref["draft"])
    for name, actual in trace.items():
        if name in ("draft", "preds") or (not same and name in ("editor", "logits")):
            continue
        expected = ref[name]
        if expected.ndim == 3:
            expected = expected[0]
        if expected.shape != actual.shape:
            raise ValueError(f"{name} shape {actual.shape}, expected {expected.shape}")
        errors[name] = float(np.max(np.abs(actual - expected)))
    return {"max_abs": errors, "same_draft": same, "same_tokens": np.array_equal(trace["preds"], ref["preds"])}


def check(folder, model, count, bar, tensors=None):
    baseline = json.loads(Path(__file__).with_name("granite_nar_reference.json").read_text())
    engine = Recognizer(model)
    rows = []
    for cid, ibm in list(baseline.items())[:count]:
        with np.load(folder / (cid + ".npz")) as clip:
            samples, ref = clip["samples"], str(clip["ref"])
        trace = {} if tensors else None
        start = time.perf_counter()
        text = engine.transcribe(samples, trace)
        elapsed = time.perf_counter() - start
        row = dict(id=cid, seconds=len(samples) / RATE, transcribe_s=elapsed, text=text, reference=ref,
                   ref_words=len(words(ref)), edits=edits(words(ref), words(text)),
                   ibm=ibm, ibm_words=len(words(ibm)), edits_vs_ibm=edits(words(ibm), words(text)))
        if tensors:
            with np.load(tensors / (cid + ".npz")) as reference:
                row.update(compare(trace, reference))
        rows.append(row)
        print(cid, text, flush=True)

    def ratio(num, den):
        return sum(r[num] for r in rows) / sum(r[den] for r in rows)

    wer = ratio("edits", "ref_words")
    report = dict(runtime="LiteRT Interpreter CPU, 4 threads", clips=rows, bar=bar,
                  wer=wer, wer_vs_ibm=ratio("edits_vs_ibm", "ibm_words"), rtf=ratio("transcribe_s", "seconds"))
    report["pass"] = len(rows) == count and all(r["text"].strip() for r in rows) and wer <= bar
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path, metavar="PARQUET")
    mode.add_argument("--model", type=Path)
    parser.add_argument("--tensors", type=Path)
    parser.add_argument("--clips", type=int, default=73)
    parser.add_argument("--bar", type=float, default=0.10)
    args = parser.parse_args()
    if args.prepare:
        args.folder.mkdir(exist_ok=True, parents=True)
        prepare(args.folder, args.prepare, args.clips)
    else:
        result = check(args.folder, args.model, args.clips, args.bar, args.tensors)
        (args.model / "asr_gate.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        raise SystemExit(0 if result["pass"] else 1)

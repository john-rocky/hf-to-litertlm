#!/usr/bin/env python3
"""Korean CER of transcripts against a fixture's references, and agreement between two transcript sets.

    python ko/score_cer.py <fixture_dir> <name>=<file> [<name>=<file>]
A file is ko/author_qwen_asr.py's JSON (clips[].name, .text) or runtime_gate.py's JSONL (rows with "name"/"clip" and "text").
CER: characters after removing punctuation and every space, lowercased; per clip the smaller of the errors against
the dataset's raw, TN and ITN transcripts; summed over clips (edits / reference characters).
"""
import json
import re
import sys
import unicodedata


def norm(s):
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[^\w]", "", s)
    return s.replace("_", "")


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def load(path):
    if path.endswith(".json"):
        return {c["name"]: c["text"] for c in json.load(open(path))["clips"]}
    out = {}
    for line in open(path):
        r = json.loads(line)
        n = r.get("name") or r.get("clip")
        if n and "text" in r:
            out[n] = r["text"]
    return out


fix = sys.argv[1]
meta = {c["name"]: c for c in json.load(open(fix + "/meta.json"))["clips"]}
sets = {}
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    sets[name] = load(path)
for name, hyp in sets.items():
    e = n = missing = 0
    for cid, c in meta.items():
        if cid not in hyp:
            missing += 1
            continue
        h = norm(hyp[cid])
        refs = [norm(c["reference_text"].get(k)) for k in ("raw_transcription", "text_tn", "text_itn")]
        best = min(((edits(r, h), len(r)) for r in refs if r), key=lambda t: t[0] / max(t[1], 1))
        e, n = e + best[0], n + best[1]
    print(f"{name}: CER {e / max(n, 1):.4f} over {len(meta) - missing} clips ({missing} missing)")
names = list(sets)
if len(names) == 2:
    a, b = sets[names[0]], sets[names[1]]
    common = [k for k in meta if k in a and k in b]
    same = sum(norm(a[k]) == norm(b[k]) for k in common)
    e = sum(edits(norm(b[k]), norm(a[k])) for k in common)
    n = sum(len(norm(b[k])) for k in common)
    print(f"{names[0]} vs {names[1]}: {same} of {len(common)} clips the same after normalization, "
          f"{e}/{n} character edits ({e / max(n, 1):.4f})")

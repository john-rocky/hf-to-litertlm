#!/usr/bin/env python3
"""extract_section.py FILE.litertlm MODEL_TYPE OUT.tflite: copy the one TFLiteModel section whose model_type item is
MODEL_TYPE (tf_lite_prefill_decode, tf_lite_embedder) to OUT, 64 MiB at a time, and print its index, size and sha256 as
JSON. The section table is read with ../tools/gpu_graph/litertlm_section_swap.py (loaded by path, unchanged). OUT must
not exist."""
import hashlib
import importlib.util
import json
import os
import sys

SWAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "gpu_graph", "litertlm_section_swap.py")
spec = importlib.util.spec_from_file_location("litertlm_section_swap", SWAP)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

src, model_type, out = sys.argv[1:4]
rows, _ = S.table(src)
hits = [r for r in rows if r["type"] == "TFLiteModel" and r["model_type"] == model_type]
if len(hits) != 1:
    raise SystemExit(f"{len(hits)} TFLiteModel sections with model_type {model_type}")
s = hits[0]
h = hashlib.sha256()
left = s["size"]
with open(src, "rb") as f, open(out, "xb") as g:
    f.seek(s["begin"])
    while left:
        block = f.read(min(left, 64 << 20))
        if not block:
            raise SystemExit("short read")
        g.write(block)
        h.update(block)
        left -= len(block)
if h.hexdigest() != s["sha256"]:
    raise SystemExit("the copy's sha256 differs from the section's")
print(json.dumps({"section": s["index"], "model_type": model_type, "bytes": s["size"], "sha256": h.hexdigest(),
                  "out": out}))

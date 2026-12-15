#!/usr/bin/env python3
"""header_hashes.py FILE.litertlm: for every section whose header items carry a sha256 (the litert-lm CLI's pack writes
one per section), compare it with the sha256 of the section's bytes. Prints one line per section and exits 1 when any
item differs. The section table is read with ../tools/gpu_graph/litertlm_section_swap.py (loaded by path, unchanged)."""
import importlib.util
import os
import sys

SWAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "gpu_graph", "litertlm_section_swap.py")
spec = importlib.util.spec_from_file_location("litertlm_section_swap", SWAP)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

rows, _ = S.table(sys.argv[1])
bad = 0
for r in rows:
    item = r["items"].get("sha256")
    if item is None:
        state = "no sha256 item"
    elif item == r["sha256"]:
        state = "item = bytes"
    else:
        state = f"item {item} != bytes"
        bad += 1
    print(f"{r['index']} {r['type']} {r.get('model_type') or '-'} {r['sha256']} {state}")
if bad:
    raise SystemExit(f"{bad} section(s) whose sha256 item differs from their bytes")
print("HEADER_HASHES_OK")

"""check_sections.py FILE.litertlm: is the sha256 that the header holds for every section the hash of that section's bytes? One read of the file, which also gives
the sha256 of the whole file. LiteRT-LM's sync function for apps refuses a file with a stale section hash (v0.21.0, sync/model_sync.cc)."""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metadata

path = sys.argv[1]
rows = metadata.read_sections(path)
whole, parts, pos = hashlib.sha256(), [hashlib.sha256() for _ in rows], 0
with open(path, "rb") as f:
    while b := f.read(1 << 24):
        whole.update(b)
        for r, h in zip(rows, parts):
            lo, hi = max(r["begin"], pos), min(r["end"], pos + len(b))
            if lo < hi:
                h.update(b[lo - pos:hi - pos])
        pos += len(b)
bad = 0
for r, h in zip(rows, parts):
    ok = r.get("sha256") == h.hexdigest()
    bad += not ok
    print("SECTION", r["type"], r["begin"], r["bytes"], h.hexdigest(), "ok" if ok else f"DIFFERS from the header's {r.get('sha256')}")
print("CHECK_SECTIONS", "fail" if bad else "pass", json.dumps({"file": os.path.basename(path), "bytes": pos, "sha256": whole.hexdigest(), "sections": len(rows)}))
sys.exit(bool(bad))

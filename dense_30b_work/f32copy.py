"""f32copy.py MODEL SRC DST --layers N [--shards DIR] [--bf16]: an N-layer float32 copy of the bf16 checkpoint, laid out for the export.

transformers converts a bf16 checkpoint to float32 in RAM (117 GB for Granite 4.2 30B); from a float32 checkpoint it
hands out the mapped file itself. One file per layer, with q, k, v adjacent and gate, up adjacent, so the exporter's
fused projections are views too. BF16 -> F32 is the 16-bit shift, exact: per tensor, sha256(source bytes) must equal
sha256(upper halves of what was written). --layers N writes the N-layer cut (config changed to match).
MANIFEST (DST/../<DST name>_manifest.json) counts non-finite values: lean.py skips the exporter's inf scan on it."""
import argparse
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np

from common import CHUNK, LAYER, MODELS, REST, drop, shapes
from source import Source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--shards", type=Path, help="where the shards are kept while they are read")
    ap.add_argument("--bf16", action="store_true", help="write bfloat16 weights")
    a = ap.parse_args()
    m = MODELS[a.model]
    n = a.layers or m["layers"]
    have = json.loads((a.src / "config.json").read_text())["num_hidden_layers"]
    plan = [(f"model-layer-{i:02d}.safetensors", [f"model.layers.{i}.{k}.weight" for k in LAYER]) for i in range(n)]
    plan.append(("model-rest.safetensors", REST))
    src = Source(a.model, a.src, a.shards or a.src, [keys for _, keys in plan], ahead=1)
    want = {f"model.layers.{i}.{k}.weight" for i in range(have) for k in LAYER} | set(REST)
    assert set(src.map) == want, sorted(set(src.map) ^ want)[:10]
    for k, s in shapes(a.model).items():
        assert src.info(f"model.layers.0.{k}.weight")["shape"] == s, (k, s)
    a.dst.mkdir(parents=True)
    weight_map, rec, nonfinite, total = {}, {}, 0, 0
    for at, (name, keys) in enumerate(plan):
        head, off = {}, 0
        for k in keys:
            i = src.info(k)
            assert i["dtype"] == "BF16", (k, i)
            size = (2 if a.bf16 else 4) * int(np.prod(i["shape"]))
            head[k] = dict(dtype="BF16" if a.bf16 else "F32", shape=i["shape"], data_offsets=[off, off + size])
            off += size
            weight_map[k] = name
        text = json.dumps({"__metadata__": {"format": "pt"}, **head}, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        with open(a.dst / name, "xb", buffering=0) as f:
            f.write(struct.pack("<Q", len(text)) + text)
            for k in keys:
                raw = src.read(k)
                u = np.frombuffer(raw, "<u2")
                back = hashlib.sha256()
                for s in range(0, u.size, CHUNK // 2):
                    part = u[s:s + CHUNK // 2]
                    nonfinite += int(np.count_nonzero((part & 0x7F80) == 0x7F80))
                    out = part.astype("<u4") << 16
                    back.update((out >> 16).astype("<u2").tobytes())
                    mv = memoryview(part.tobytes() if a.bf16 else out.tobytes())
                    while mv:
                        mv = mv[f.write(mv):]
                    os.fdatasync(f.fileno())
                sha = hashlib.sha256(raw).hexdigest()
                assert sha == back.hexdigest(), k
                rec[k] = sha
            os.fdatasync(f.fileno())
            drop(f.fileno())
            assert os.fstat(f.fileno()).st_size == 8 + len(text) + off, name
        src.done(at)
        total += off
        print(name, off, flush=True)
    assert nonfinite == 0, nonfinite
    (a.dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    for p in a.src.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in ("model.safetensors.index.json", "model.sig"):
            shutil.copyfile(p, a.dst / p.name)
    if n != m["layers"]:
        cfg = json.loads((a.dst / "config.json").read_text())
        cfg["num_hidden_layers"] = n
        if "mlp_only_layers" in cfg:
            cfg["mlp_only_layers"] = list(range(n))
        (a.dst / "config.json").write_text(json.dumps(cfg, indent=2))
    (a.dst.parent / f"{a.dst.name}_manifest.json").write_text(json.dumps(
        dict(model=a.model, layers=n, bytes=total, nonfinite=nonfinite, bf16_sha256=rec), indent=1))
    print("F32 PASS", a.dst, total, "B, layers", n, "nonfinite", nonfinite)


main()

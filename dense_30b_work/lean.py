"""Keep the one-layer float32 checkpoint mapped during export.

Use views of adjacent projections for fused weights. Skip the clamp on mapped
tensors after checking the checkpoint for non-finite values. Sample memory use."""
import atexit
import ctypes
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import mkl_warm  # noqa: F401  before any other torch call

STATS = dict(fused_views=0, clamp_skipped=0, clamp_original=0, max_anon_gb=0.0, max_file_gb=0.0)
RANGES, KEEP = [], []


def _status():
    vectors = dict(x.split(":", 1) for x in Path("/proc/self/status").read_text().splitlines() if ":" in x)
    return [int(vectors[k].split()[0]) / 1e6 for k in ("RssAnon", "RssFile")]


def _watch():
    n = 0
    while True:
        anon, file = _status()
        STATS["max_anon_gb"] = max(STATS["max_anon_gb"], round(anon, 2))
        STATS["max_file_gb"] = max(STATS["max_file_gb"], round(file, 2))
        n += 1
        if n % 60 == 0:
            print(f"[mem] {time.strftime('%H:%M:%S')} anon {anon:.1f} GB file {file:.1f} GB max anon {STATS['max_anon_gb']}", flush=True)
        time.sleep(2)


def fuse(parts):
    ws = [m.weight for m in parts.values()]
    if any(m.bias is not None for m in parts.values()) or any(
            w.dtype != torch.float32 or w.dim() != 2 or not w.is_contiguous() for w in ws):
        raise RuntimeError("lean: expected contiguous float32 weights without bias")
    for a, b in zip(ws, ws[1:]):
        if a.data_ptr() + a.nbytes != b.data_ptr():
            raise RuntimeError(f"lean: {list(parts)} are not adjacent in one mapped file")
    vectors, cols = sum(w.shape[0] for w in ws), ws[0].shape[1]
    # Each part has its own storage object over the file's mapping; the view spans them, and KEEP holds the mapping.
    KEEP.append(ws)
    span = (ctypes.c_float * (vectors * cols)).from_address(ws[0].data_ptr())
    view = torch.from_numpy(np.ctypeslib.as_array(span).reshape(vectors, cols))
    r = 0
    for w in ws:
        if not (torch.equal(view[r], w[0]) and torch.equal(view[r + w.shape[0] - 1], w[-1])):
            raise RuntimeError("lean: projection views differ")
        r += w.shape[0]
    fused = torch.nn.Linear(cols, vectors, bias=False, device="meta", dtype=torch.float32)
    fused.weight = torch.nn.Parameter(view, requires_grad=False)
    STATS["fused_views"] += 1
    return fused


def install(checkpoint):
    checkpoint = Path(checkpoint)
    manifest = json.loads((checkpoint.parent / f"{checkpoint.name}_manifest.json").read_text())
    assert manifest["nonfinite"] == 0
    from litert_torch.backend import inline_consts
    from litert_torch.generative.export_hf.core import export_lib, fused_linear
    fused_linear._fuse_float_linears = fuse
    clamp, load = inline_consts._clamp_inf_values, export_lib.load_model

    def clamp_small(t):
        p = t.data_ptr()
        if any(a <= p and p + t.nbytes <= b for a, b in RANGES):
            STATS["clamp_skipped"] += 1
            return t
        STATS["clamp_original"] += 1
        return clamp(t)

    def load_model(*args, **kwargs):
        art = load(*args, **kwargs)
        total = 0
        for name, p in art.model.named_parameters():
            assert p.dtype == torch.float32, name
            RANGES.append((p.data_ptr(), p.data_ptr() + p.nbytes))
            total += p.nbytes
        assert total == manifest["bytes"], (total, manifest["bytes"])
        # Merge neighbours: a fused view spans two or three parameters.
        RANGES.sort()
        merged = [list(RANGES[0])]
        for a, b in RANGES[1:]:
            if a == merged[-1][1]:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        RANGES[:] = merged
        anon, file = _status()
        print(f"lean: loaded {total} B of float32 parameters, RssAnon {anon:.2f} GB, RssFile {file:.2f} GB", flush=True)
        return art

    inline_consts._clamp_inf_values = clamp_small
    export_lib.load_model = load_model
    threading.Thread(target=_watch, daemon=True).start()
    atexit.register(lambda: print("lean:", json.dumps(STATS), flush=True))

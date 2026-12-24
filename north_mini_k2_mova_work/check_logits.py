"""check_logits.py FILE.litertlm [--threads 8]: the file's own graph on the CPU (XNNPACK) against the author's code. ai-edge-litert 2.4.1 refuses
the experts' 16-bit scales; requirements_check.txt has a build that takes them.

FILE.litertlm.work/logits.pt (written by build.py) holds the same token ids' logits from the author's code, once with the source weights
("source"), once with the weights read back from this file ("file"), and once more with the int8 rounding of every plain projection's input
that XNNPACK does ("cpu"). Here the graph gives them again: text 0 token by token through
`decode` (positions 0-127); texts 1-4 as one `prefill_128` and 32 `decode` steps (positions 128-159). At the end the
same 128 token ids go through `prefill_1024` as well, and the largest difference between the two caches is printed (README.md says how large it was).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch, mkl_warm  # noqa: E401,F401  mkl_warm before any other torch call (a CPU without AVX2 can die in MKL otherwise)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metadata

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--texts", type=int, default=4)
ap.add_argument("--shm", default="/dev/shm")
ap.add_argument("--no1024", action="store_true", help="skip the long prefill (slow on the CPU for a whole model)")
a = ap.parse_args()
s = [r for r in metadata.read_sections(a.file) if r["type"] == "TFLiteModel"][0]
tfl = os.path.join(a.shm, "check-" + os.path.basename(a.file) + ".tflite")  # the interpreter wants the section as a file of its own
with open(a.file, "rb") as f, open(tfl, "wb") as g:
    f.seek(s["begin"])
    left = s["bytes"]
    while left:
        b = f.read(min(64 << 20, left))
        g.write(b)
        left -= len(b)
try:
    from ai_edge_litert.interpreter import Interpreter
    t0 = time.time()
    it = Interpreter(model_path=tfl, num_threads=a.threads)
    sig = it.get_signature_list()
    print({k: (len(v["inputs"]), len(v["outputs"])) for k, v in sig.items()}, flush=True)
    dec, p128, p1024 = (it.get_signature_runner(k) for k in ("decode", "prefill_128", "prefill_1024"))
    kv = {n: d["shape"] for n, d in dec.get_input_details().items() if n.startswith("kv_cache")}
    C = int(dec.get_input_details()["mask"]["shape"][3])
    print(f"loaded in {time.time() - t0:.0f}s, cache {C}, {len(kv)} cache tensors", flush=True)
    ref = torch.load(a.file + ".work/logits.pt")
    ids = ref["ids"].numpy()

    def run(r, toks, at, cache):
        T = len(toks)
        pos = np.arange(at, at + T, dtype=np.int32)
        mask = (np.arange(C)[None] <= pos[:, None])[None, None]
        prm = np.array([at, at + T, at + T, 0, 0, 0, 0], np.int32).reshape(1, 1, 1, 7)
        return r(tokens=np.array(toks, np.int32)[None], input_pos=pos, mask=mask, param_tensor=prm, **cache)

    empty = lambda: {n: np.zeros(sh, np.float32) for n, sh in kv.items()}
    got = []
    t0 = time.time()
    cache, rows = empty(), []
    for p in range(128):
        o = run(dec, ids[0, p:p + 1], p, cache)
        rows.append(o.pop("logits").reshape(-1).copy())
        cache = o
    print(f"decode: {(time.time() - t0) / 128:.2f} s a step", flush=True)
    got.append(torch.from_numpy(np.stack(rows)))
    first = None
    for t in range(1, a.texts + 1):
        cache = run(p128, ids[t, :128], 0, empty())
        first = first or {n: v.copy() for n, v in cache.items()}
        rows = []
        for p in range(128, 160):
            o = run(dec, ids[t, p:p + 1], p, cache)
            rows.append(o.pop("logits").reshape(-1).copy())
            cache = o
        got.append(torch.from_numpy(np.stack(rows)))
        print("text", t, f"{time.time() - t0:.0f}s", flush=True)
    big = None if a.no1024 else run(p1024, np.concatenate([ids[1, :128], np.zeros(896, ids.dtype)]), 0, empty())
    gap = 0.0
    for n, v in first.items() if big else ():
        w = big[n]
        x, y = (v[:, :, :128], w[:, :, :128]) if "_k_" in n else (v[..., :128], w[..., :128])
        gap = max(gap, float(np.abs(x - y).max() / np.abs(x).max()))
    res = {"file": os.path.basename(a.file), "prefill_1024_vs_128_cache_rel_gap": gap if big else "not run"}
    label = {"source": "source_weights", "file": "its_own_weights_in_author_code", "cpu": "its_own_weights_and_cpu_input_rounding_in_author_code"}
    for name in [n for n in label if n in ref]:
        r = torch.cat(ref[name][:1 + a.texts])
        g = torch.cat(got)
        lr, lg = torch.log_softmax(r, -1), torch.log_softmax(g, -1)
        per = [int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(ref[name], got)]
        res["against_" + label[name]] = {
            "top1": int((r.argmax(-1) == g.argmax(-1)).sum()), "positions": len(r), "top1_per_text": per,
            "max_logit_gap": float((r - g).abs().max()), "mean_logit_gap": float((r - g).abs().mean()), "kl": float((lr.exp() * (lr - lg)).sum(-1).mean())}
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.file + ".logits.json", "w"), indent=1)
    print("CHECK_LOGITS_DONE")
finally:
    os.remove(tfl)

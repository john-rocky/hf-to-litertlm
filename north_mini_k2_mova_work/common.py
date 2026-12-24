"""common.py: the two checkpoints, one-shard-at-a-time reading (sha256 checked, deleted after use), and the weight quantizers.

Quantizers work on torch float32 [R, C] and return codes (int8) and float16 scales, or int8 codes and float32 row scales:
  q4_ls   symmetric int4 in blocks of 32 along the input: per block, of the clip ratios 1.0, 0.95 .. 0.5 of max|w| / 7 the one
          with the least squared error (codes -8..7), then three rounds of a least-squares scale for the fixed codes and a new
          rounding. The rule of ../qwen3_30b_a3b_work/int4_attention.py.
  q4_mm   the same blocks, scale = max|w| / 7.
  q8      symmetric int8, one float32 scale per row, max|w| / 127.
int4 scales are at least 2^-14 (the smallest normal float16).
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch

import mkl_warm  # noqa: F401  before any other torch call (a CPU without AVX2 can die in MKL otherwise)

FLOOR = 2.0 ** -14
BLOCK = 32
RATIOS = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]

MODELS = {
    "k2": {"repo": "IFM/K2-Horizon-MoVA-36B-A4B", "rev": "920c221b923a368a4d293c4652f6686b4c7fdb13"},
    "nm": {"repo": "CohereLabs/North-Mini-Code-1.0", "rev": "d11e61a842617a22dc328552fa5bb86231ee4f37"},
}
SMALL = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "chat_template.jinja", "model.safetensors.index.json"]


def log(*a):
    print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)


def sha256(path, begin=0, end=None):
    h = hashlib.sha256()
    end = os.path.getsize(path) if end is None else end
    with open(path, "rb") as f:
        f.seek(begin)
        left = end - begin
        while left > 0:
            b = f.read(min(16 << 20, left))
            if not b:
                raise SystemExit(f"{path}: short read")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


class Repo:
    """A pinned public repository, read without a token. LFS files are checked against the sha256 of the Hub's file list.
    folder: where its files pass through. local: folder is a whole checkpoint already (tiny.py makes one); nothing is fetched or deleted."""

    def __init__(self, key, folder, local=False):
        self.key, self.dir, self.local = key, os.path.abspath(folder), local
        m = MODELS[key]
        self.repo, self.rev = m["repo"], m["rev"]
        if local:
            self.config = json.load(open(self.path("config.json")))
            self.weight_map = json.load(open(self.path("model.safetensors.index.json")))["weight_map"]
            return
        os.makedirs(self.dir, exist_ok=True)
        url = f"https://huggingface.co/api/models/{self.repo}/tree/{self.rev}?recursive=true"
        kept = os.path.join(self.dir, "files.json")  # the list of a pinned revision never changes: asked for once
        for wait in (0, 15, 30, 60, 120, 240, 480, None):
            if os.path.exists(kept):
                tree = json.load(open(kept))
                break
            try:
                time.sleep(wait or 0)
                tree = json.load(urllib.request.urlopen(url, timeout=120))
                json.dump(tree, open(kept + ".part", "w"))
                os.replace(kept + ".part", kept)
                break
            except OSError as x:  # HTTPError and URLError are OSErrors
                log("file list:", x)
                if wait is None:
                    raise
        self.files = {x["path"]: x for x in tree if x["type"] == "file"}
        extra = [f for f in self.files if f.endswith(".py") or f == "LICENSE"]
        for f in SMALL + extra:
            if f in self.files:
                self.fetch(f)
        self.config = json.load(open(self.path("config.json")))
        self.weight_map = json.load(open(self.path("model.safetensors.index.json")))["weight_map"]

    def path(self, name):
        return os.path.join(self.dir, name)

    def fetch(self, name):
        if self.local:
            return self.path(name)
        p, meta = self.path(name), self.files[name]
        want = (meta.get("lfs") or {}).get("oid")
        if os.path.exists(p) and os.path.getsize(p) == meta["size"] and (want is None or os.path.exists(p + ".ok")):
            return p
        url = f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{name}"
        for attempt in range(8):
            subprocess.run(["curl", "-sfL", "--retry", "6", "-C", "-", "-o", p + ".part", url], check=False)
            if os.path.exists(p + ".part") and os.path.getsize(p + ".part") == meta["size"]:
                break
            log("again", name, attempt)
            time.sleep(min(600, 10 * 2 ** attempt))  # 10 s to 10 min; curl itself waits 1, 2, 4 ... s and keeps to Retry-After
        else:
            raise SystemExit(f"could not fetch {name}")
        if want:
            got = sha256(p + ".part")
            if got != want:
                os.remove(p + ".part")
                raise SystemExit(f"{name}: sha256 {got}, the Hub says {want}")
        os.replace(p + ".part", p)
        if want:
            open(p + ".ok", "w").write(want)
        return p

    def drop(self, name):
        if self.local:
            return
        for s in ("", ".ok"):
            if os.path.exists(self.path(name) + s):
                os.remove(self.path(name) + s)


def shard_reader(repo, shards, ahead=1):
    """Yields (shard, open safetensors file) in order, fetching `ahead` shards in the background; the caller drops each shard."""
    from safetensors import safe_open
    ex = ThreadPoolExecutor(ahead)
    futs = {}
    for i, s in enumerate(shards):
        for j in range(i, min(i + 1 + ahead, len(shards))):
            if shards[j] not in futs:
                futs[shards[j]] = ex.submit(repo.fetch, shards[j])
        p = futs[s].result()
        yield s, safe_open(p, framework="pt")
    ex.shutdown()


def layer_of(name):
    m = re.match(r"model\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def stream_layers(repo, layers=None):
    """Yields ("top", {names outside the layers}) first, then (layer, {name: tensor}) in layer order; a shard is deleted once all its
    tensors are taken. bf16 tensors stay bf16 until used."""
    n = repo.config["num_hidden_layers"]
    layers = list(range(n)) if layers is None else sorted(layers)
    need = {}
    top_shards = sorted({s for k, s in repo.weight_map.items() if layer_of(k) is None})
    for k, s in repo.weight_map.items():
        l = layer_of(k)
        if l is None or l in layers:
            need.setdefault(s, set()).add(k)
    from safetensors import safe_open
    top = {}
    for s in top_shards:
        with safe_open(repo.fetch(s), framework="pt") as f:
            for k in sorted(need[s]):
                if layer_of(k) is None:
                    top[k] = f.get_tensor(k).clone()
                    need[s].discard(k)
        if not need[s]:
            repo.drop(s)
    yield "top", top
    del top
    want = {l: {k for k in repo.weight_map if layer_of(k) == l} for l in layers}
    rest = [s for s in sorted(need) if need[s]]
    have = {}
    nxt = 0
    for s, f in shard_reader(repo, rest):
        for k in sorted(need[s]):
            have.setdefault(layer_of(k), {})[k] = f.get_tensor(k).clone()
        del f
        repo.drop(s)
        while nxt < len(layers) and set(have.get(layers[nxt], {})) == want[layers[nxt]]:
            yield layers[nxt], have.pop(layers[nxt])
            nxt += 1
    if nxt != len(layers):
        raise SystemExit(f"layers left: {layers[nxt:]}")


# ------------------------------------------------------------------------------------------------------------ quantizers

def _s16(s):
    return torch.clamp(s, min=FLOOR).to(torch.float16)


def q4_mm(w):
    R, C = w.shape
    b = w.reshape(R, C // BLOCK, BLOCK)
    s = _s16(b.abs().amax(-1) / 7.0)
    q = torch.clamp(torch.round(b / s.float()[..., None]), -8, 7).to(torch.int8)
    return q.reshape(R, C), s


def q4_ls(w):
    R, C = w.shape
    b = w.reshape(R, C // BLOCK, BLOCK)
    bound = torch.clamp(b.abs().amax(-1, keepdim=True), min=1e-9)
    best_err = torch.full_like(bound, float("inf"))
    best = torch.zeros_like(bound)
    for c in RATIOS:
        s = torch.clamp(bound * (c / 7.0), min=FLOOR)
        q = torch.clamp(torch.round(b / s), -8, 7)
        err = ((b - q * s) ** 2).sum(-1, keepdim=True)
        take = err < best_err
        best_err = torch.where(take, err, best_err)
        best = torch.where(take, s, best)
    s = best
    q = torch.clamp(torch.round(b / s), -8, 7)
    for _ in range(3):
        num, den = (b * q).sum(-1, keepdim=True), (q * q).sum(-1, keepdim=True)
        s = torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), s)
        s = torch.clamp(s, min=FLOOR)
        q = torch.clamp(torch.round(b / s), -8, 7)
    s16 = _s16(s[..., 0])
    q = torch.clamp(torch.round(b / s16.float()[..., None]), -8, 7).to(torch.int8)
    return q.reshape(R, C), s16


def q8(w):
    s = torch.clamp(w.abs().amax(-1) / 127.0, min=1e-9)
    q = torch.clamp(torch.round(w / s[:, None]), -127, 127).to(torch.int8)
    return q, s


def deq4(q, s):
    R, C = q.shape
    return (q.reshape(R, C // BLOCK, BLOCK).float() * s.float()[..., None]).reshape(R, C)


def deq8(q, s):
    return q.float() * s.float()[:, None]


QUANT = {"q4_mm": (q4_mm, deq4), "q4_ls": (q4_ls, deq4), "q8": (q8, deq8)}


def quant_rows(kind, w, pool, rows=512):
    """w [R, C] in pieces of `rows` rows on the pool's threads -> (codes, scales)."""
    f = QUANT[kind][0]
    parts = list(pool.map(lambda i: f(w[i:i + rows].float()), range(0, w.shape[0], rows)))
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def pack4(q):
    """int8 codes [R, C] -> uint8 [R, C / 2], the first value in the low nibble (TFLite's int4)."""
    u = q.to(torch.uint8) & 0x0F
    return u[:, 0::2] | (u[:, 1::2] << 4)


def unpack4(p):
    lo = (p & 0x0F).to(torch.int8)
    hi = (p >> 4).to(torch.int8)
    q = torch.stack([lo, hi], -1).reshape(p.shape[0], -1)
    return torch.where(q > 7, q - 16, q)


if __name__ == "__main__":  # common.py k2|nm [DIR]: only the small files (config, code, tokenizer, template)
    r = Repo(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ckpt_" + sys.argv[1])
    print(r.repo, r.rev, sorted(os.listdir(r.dir)))

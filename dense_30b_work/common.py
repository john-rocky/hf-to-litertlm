"""The models of this folder and small file helpers. Standard library only."""
import json
import os
import struct
from pathlib import Path

MODELS = {
    "granite": dict(repo="ibm-granite/granite-4.2-30b", rev="9e668ce1c538387ef24d3644e9b0606647762636",
                    layers=64, hidden=4096, mlp=32768, vocab=100352, heads=32, kv=8, head_dim=128),
    "k2xs": dict(repo="IFM/K2-Horizon-0.9B", rev="d667db32e733f611f7451679bda97bbd1baa710f",
                 layers=28, hidden=1536, mlp=5120, vocab=64256, heads=32, kv=8, head_dim=64),
}


def family(name):
    return "k2" if name.startswith("k2") else name


if os.environ.get("TINY_MODEL"):  # tiny.py: a self-test of the steps
    for model in MODELS.values():
        model.update(layers=3, hidden=256, mlp=1024, heads=4, head_dim=64, kv=2, vocab=512)
CHUNK = 64 << 20
# The order inside each layer's float32 file: q, k, v adjacent and gate, up adjacent, so the exporter's fused weights
# are views of the mapped file (lean.py).
LAYER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm"]
REST = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]


def shapes(m):
    c = MODELS[m]
    h, q, k = c["hidden"], c["heads"] * c["head_dim"], c["kv"] * c["head_dim"]
    return {"self_attn.q_proj": [q, h], "self_attn.k_proj": [k, h], "self_attn.v_proj": [k, h],
            "self_attn.o_proj": [h, q], "mlp.gate_proj": [c["mlp"], h], "mlp.up_proj": [c["mlp"], h],
            "mlp.down_proj": [h, c["mlp"]], "input_layernorm": [h], "post_attention_layernorm": [h]}


def drop(fd, start=0, length=0):
    """Give the pages back: drop the cached pages after reading."""
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, start, length, os.POSIX_FADV_DONTNEED)


def put(fd, data, at):
    """Write in chunks and flush each full chunk."""
    mv = memoryview(data).cast("B")
    while mv:
        k = os.pwrite(fd, mv[:CHUNK], at)
        if k == CHUNK:
            os.fdatasync(fd)
        mv, at = mv[k:], at + k


class Tensors:
    """Read tensors of a safetensors folder by name with pread."""

    def __init__(self, folder):
        self.dir = Path(folder)
        self.files = {}
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            self.map = json.loads(idx.read_text())["weight_map"]
        else:
            self.map = {k: "model.safetensors" for k in self._open("model.safetensors")[2]}

    def _open(self, name):
        if name not in self.files:
            fd = os.open(self.dir / name, os.O_RDONLY)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            h = json.loads(os.pread(fd, n, 8))
            h.pop("__metadata__", None)
            self.files[name] = (fd, 8 + n, h)
        return self.files[name]

    def info(self, key):
        return self._open(self.map[key])[2][key]

    def read(self, key):
        fd, base, h = self._open(self.map[key])
        a, b = h[key]["data_offsets"]
        buf = bytearray(b - a)
        mv, off = memoryview(buf), 0
        while off < len(buf):
            got = os.preadv(fd, [mv[off:off + CHUNK]], base + a + off)
            if not got:
                raise IOError(f"short read of {key}")
            off += got
        drop(fd, base + a, b - a)
        return buf


ROLES = {"qkv": LAYER[:3], "o": LAYER[3:4], "gate_up": LAYER[4:6], "down": LAYER[6:7]}


def role_shape(m, role):
    s = shapes(m)
    return [sum(s[k][0] for k in ROLES[role]), s[ROLES[role][0]][1]]


def layout(m, layers, block):
    """Where quant_layers.py puts each layer's codes and scales: {(layer, role): (code offset, bytes, scale offset, bytes)}
    and the two totals. Codes are 64-byte aligned like the builder's; scales are float32 per output channel or float16 per block."""
    out, w, s = {}, 0, 0
    for i in range(layers):
        for role in ROLES:
            r, c = role_shape(m, role)
            nw, ns = (r * c // 2, r * c // block * 2) if block else (r * c, r * 4)
            out[i, role] = (w, nw, s, ns)
            w, s = (w + nw + 63) // 64 * 64, s + ns
    return out, w, s


def norm_tag(m, layer, which):
    """The stand-in for a layer's norm weight in the shared export: unlike any other constant, replaced by fill.py."""
    import numpy as np
    return np.random.default_rng([30, layer, which]).random(MODELS[m]["hidden"], np.float32) + np.float32(1)

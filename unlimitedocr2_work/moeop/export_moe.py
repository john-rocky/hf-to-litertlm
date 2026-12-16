"""Export the ring decoder with LiteRT MoE placeholders for the expert weights."""

import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "original")
import litert_torch

import moe_lowering  # Registers the PyTorch op and its LiteRT lowering.
import export_ring
import uocr_ring as ring

ud = ring.ud
FIRST_PROJECTION = "gate_proj".removesuffix("_proj")
PROBE_TOKENS = (
    [67, 1778, 29827, 128828, 44359, 61, 15525, 14, 223, 25753, 14, 223, 31906, 14, 223, 23529],
    [14, 223, 23189, 63, 128829, 201, 128828, 10253, 61, 22073, 14, 223, 25498, 14, 223, 32262],
    [223, 19749, 14, 223, 14082, 63, 128829, 52, 33885, 107150, 14167, 37884, 3674, 56, 23638, 327],
)


class Sparse(nn.Module):
    def __init__(self, mlp, layer):
        super().__init__()
        self.router, self.shared = mlp.router, mlp.shared
        c = mlp.cfg
        self.dims = c.n_experts, c.top_k, c.hidden, c.moe_inter
        assert self.dims == (64, 6, 1280, 896) and not c.shared_in_experts
        for i, name in enumerate((FIRST_PROJECTION, "up", "down")):
            self.register_buffer(name, torch.full((4,), float(layer * 1000 + 10 * i)))
        self.register_buffer("scale", torch.ones(1, 1, 1, c.n_experts))

    def forward(self, x):
        e, k, d, h = self.dims
        t = x.shape[1]
        flat = x.reshape(t, d)
        scores = torch.softmax(self.router(flat), dim=-1)
        w, ids = torch.topk(scores, k, dim=-1)
        y = torch.ops.kimi.moe_silu(x, w.reshape(1, t, k), ids.int().reshape(1, t, k),
                                    getattr(self, FIRST_PROJECTION), self.up, self.down, self.scale, e, k, d, h)
        # Keep two consumers of the custom op output through delegate fusion.
        half = y * 0.5
        return self.shared(flat).reshape(1, t, d) + (half + (y - half))


@torch.no_grad()
def probe():
    model = os.environ["MODEL"]
    c = ud.Cfg.from_hf(path=os.path.join(model, "config.json"), cache=4096, extra_k_heads=1)
    get, _ = ud.hf_tensor_reader(model)
    dec = ring.RingDecoder(c, 2).eval()
    for i, layer in enumerate(dec.layers):
        ring.UD.load_dash_layer(layer, c, i, get)
    ref = dec.layers[1].mlp
    xs = []
    hook = ref.register_forward_pre_hook(lambda module, args: xs.append(args[0].clone()))
    emb = get("model.embed_tokens.weight")
    for tokens in PROBE_TOKENS:
        kw = ring.sample_kwargs(c, 16, 2)
        pos = kw["input_pos"]
        mask = kw["mask"].masked_fill(torch.arange(c.cache) > pos[:, None], ud.MASK_NEG)
        dec(emb[tokens].float()[None], pos, mask, [kw[f"kv_cache_k_{i}"] for i in range(2)],
            [kw[f"kv_cache_v_{i}"] for i in range(2)], False)
    hook.remove()

    data = {}
    for t in (16, 1):
        for sample, x in enumerate(xs):
            x = x[:, :t].contiguous()
            data[f"x{t}_{sample}"] = x.numpy()
            data[f"ref{t}_{sample}"] = ref(x).numpy()
    np.savez("probe.npz", **data)
    mod = Sparse(ref, 1).eval()
    conv = litert_torch.signature("tokens16", mod, sample_kwargs={"x": xs[0]})
    conv.signature("tokens1", mod, sample_kwargs={"x": xs[0][:, :1].contiguous()}).convert().export(
        "probe_stub.tflite")


def full():
    cfg, dec, _, used = export_ring.build(4096)
    for i in range(1, cfg.n_layers):
        dec.layers[i].mlp = Sparse(dec.layers[i].mlp, i).eval()
    print("layers", len(dec.layers), "weights", len(used), cfg)
    ring.export_tflite(dec, None, cfg, [280], "ring_stub.tflite")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(0)
    {"probe": probe, "full": full}[sys.argv[1]]()

"""Static medium-effort min-spark decoder, using the checkpoint's module names."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from tfl_ops import tfl_gather
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quark_work.quark_model import RMSNorm, write_cache


class LoRA(nn.Module):
    def __init__(self, cfg, inputs, outputs):
        super().__init__()
        loops, rank = cfg["max_loops"], cfg["lora_rank"]
        self.down = nn.ModuleList(nn.Linear(inputs, rank, bias=False) for _ in range(loops))
        self.up = nn.ModuleList(nn.Linear(rank, outputs, bias=False) for _ in range(loops))

    def forward(self, x, loop):
        return self.up[loop](self.down[loop](x))


def project(linear, x, adapters, target, loop):
    y = linear(x)
    if adapters is not None:
        y = y + adapters[target](x, loop)
    return y


def rotate(x, cos, sin):
    # Fold batch and heads so interleaving each rotary pair only needs four axes.
    heads = x.flatten(0, 1)
    even, odd = heads[..., ::2], heads[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).reshape_as(x)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["dim"]
        self.heads, self.kv = cfg["n_heads"], cfg["n_kv_heads"]
        self.dim = width // self.heads
        self.qkv = nn.Linear(width, width + 2 * self.kv * self.dim, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, rope, mask, start, keys, values, adapters, loop):
        _, t, width = x.shape
        kv_width = self.kv * self.dim
        qkv = project(self.qkv, x, adapters, "qkv", loop)
        q, k, v = qkv.split((width, kv_width, kv_width), dim=-1)
        q = rotate(q.reshape(1, t, self.heads, self.dim).transpose(1, 2), *rope)
        k = rotate(k.reshape(1, t, self.kv, self.dim).transpose(1, 2), *rope)
        keys = write_cache(keys, k, start)
        values = write_cache(values, v.reshape(1, t, self.kv, self.dim).transpose(1, 2), start)
        q = q.reshape(1, self.kv, -1, self.dim)
        scores = (q @ keys.transpose(2, 3)) * (self.dim ** -0.5)
        probs = (scores.reshape(1, self.heads, t, -1) + mask).softmax(-1)
        y = probs.reshape(1, self.kv, q.shape[2], -1) @ values
        y = y.reshape(1, self.heads, t, self.dim).transpose(1, 2).reshape(1, t, width)
        return project(self.out, y, adapters, "attn_out", loop), keys, values


class FFN(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, adapters, loop):
        gate, up = project(self.gate_up, x, adapters, "ffn_in", loop).chunk(2, dim=-1)
        return project(self.down, F.silu(gate) * up, adapters, "ffn_out", loop)


class DeepDelta(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["dim"]
        self.eps = cfg["ddl_k_eps"] ** 2 / width
        self.scale = width ** -0.5
        self.v_scale = cfg["ddl_v_sigmoid_scale"]
        self.beta = nn.Linear(width, 1)
        self.v_proj = nn.Linear(width, 1)

    def forward(self, x, y, context):
        k = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        beta = 2 * self.beta(context).sigmoid()
        proj = (k * x).sum(-1, keepdim=True) * self.scale
        v = self.v_proj(x).sigmoid() * self.v_scale
        return x + ((beta * (v - proj)) * self.scale) * k


class Block(nn.Module):
    def __init__(self, cfg, *, body=False):
        super().__init__()
        width = cfg["dim"]
        eps = torch.finfo(torch.float32).eps
        self.attn_norm = RMSNorm(width, eps)
        self.ffn_norm = RMSNorm(width, eps)
        self.attn = Attention(cfg)
        self.ffn = FFN(width, cfg["ffn_hidden"])
        if body:
            self.ddl_attn = DeepDelta(cfg)
            self.ddl_ffn = DeepDelta(cfg)

    def forward(self, x, rope, mask, start, keys, values, loop_emb=0, adapters=None, loop=0):
        h = self.attn_norm(x + loop_emb)
        y, keys, values = self.attn(h, rope, mask, start, keys, values, adapters, loop)
        x = x + y if adapters is None else self.ddl_attn(x, y, h)
        h = self.ffn_norm(x + loop_emb)
        y = self.ffn(h, adapters, loop)
        x = x + y if adapters is None else self.ddl_ffn(x, y, h)
        return x, keys, values


class MinSpark(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        width, hidden = cfg["dim"], cfg["ffn_hidden"]
        dim = width // cfg["n_heads"]
        self.embed = nn.Embedding(cfg["vocab_size"], width)
        self.loop_embed = nn.Embedding(cfg["max_loops"], width)
        self.prelude = nn.ModuleList(Block(cfg) for _ in range(cfg["prelude_layers"]))
        self.coda = nn.ModuleList(Block(cfg) for _ in range(cfg["coda_layers"]))
        self.body = nn.ModuleList(Block(cfg, body=True) for _ in range(cfg["body_blocks"]))
        dims = dict(qkv=(width, width + 2 * cfg["n_kv_heads"] * dim), attn_out=(width, width),
                    ffn_in=(width, 2 * hidden), ffn_out=(hidden, width))
        self.loop_lora = nn.ModuleList(nn.ModuleDict({key: LoRA(cfg, *shape) for key, shape in dims.items()})
                                       for _ in self.body)
        self.final_norm = RMSNorm(width, torch.finfo(torch.float32).eps)
        inv = 1 / cfg["rope_base"] ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angles = torch.outer(torch.arange(cfg["max_seq_len"], dtype=torch.float32), inv)
        self.register_buffer("rotary", torch.cat((angles.cos(), angles.sin()), -1), persistent=False)

    def passes(self):
        for b in self.prelude:
            yield b, 0, None, 0
        for loop in range(self.cfg["train_loops"]):
            for b, adapters in zip(self.body, self.loop_lora):
                yield b, self.loop_embed.weight[loop], adapters, loop
        for b in self.coda:
            yield b, 0, None, 0

    def state_shapes(self, cache):
        cfg = self.cfg
        shape = (1, cfg["n_kv_heads"], cache, cfg["dim"] // cfg["n_heads"])
        return {"eos": (1, 1, cache, 1),
                **{f"{kind}_{i}": shape for i, _ in enumerate(self.passes()) for kind in ("k", "v")}}

    def run(self, tokens, input_pos, mask, kv_cache, logits):
        zero = torch.zeros_like(input_pos[0])
        start = [zero, zero, input_pos[0], zero]
        # Exclusive EOS scan: EOS itself belongs to the preceding document.
        flags = (tokens == self.cfg["doc_mask_eos"]).float().reshape(1, 1, -1, 1)
        eos = write_cache(kv_cache["eos"], flags, start)
        flat = eos.reshape(-1)
        docs = flat.cumsum(0) - flat
        # index_select lowers to GATHER_ND; both position lookups are axis-zero gathers.
        same = tfl_gather(docs, input_pos, 0)[:, None] == docs[None, :]
        mask = torch.where(same, mask, -1.e30)
        cos, sin = tfl_gather(self.rotary, input_pos, 0).chunk(2, dim=-1)
        x = self.embed(tokens)
        new = {"eos": eos}
        for i, (block, emb, adapters, loop) in enumerate(self.passes()):
            k, v = f"k_{i}", f"v_{i}"
            x, new[k], new[v] = block(x, (cos, sin), mask, start, kv_cache[k], kv_cache[v], emb, adapters, loop)
        out = {"kv_cache": new}
        if logits:
            out["logits"] = F.linear(self.final_norm(x), self.embed.weight)
        return out


def load(snapshot):
    model = MinSpark(json.loads((snapshot / "config.json").read_text()))
    model.load_state_dict(load_file(snapshot / "model.safetensors"), strict=True)
    return model.eval()

"""Nanbeige 4.3 text decoder. Checkpoint names match the physical layers."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from litert_torch.generative.custom_ops.dynamic_update_slice import dynamic_update_slice
from safetensors import safe_open
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cfg["hidden_size"]))
        self.eps = cfg["rms_norm_eps"]

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps))


def rotary(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg["hidden_size"]
        self.heads, self.kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.d = cfg["head_dim"]
        self.q_proj = nn.Linear(h, self.heads * self.d, bias=False)
        self.k_proj = nn.Linear(h, self.kv_heads * self.d, bias=False)
        self.v_proj = nn.Linear(h, self.kv_heads * self.d, bias=False)
        self.o_proj = nn.Linear(self.heads * self.d, h, bias=False)

    def forward(self, x, cos, sin, start, mask, keys, values):
        t = x.shape[1]
        q = self.q_proj(x).view(1, t, self.heads, self.d).transpose(1, 2)
        k = self.k_proj(x).view(1, t, self.kv_heads, self.d).transpose(1, 2)
        v = self.v_proj(x).view(1, t, self.kv_heads, self.d).transpose(1, 2)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        keys = dynamic_update_slice(keys, k, start)
        values = dynamic_update_slice(values, v, start)
        # Each KV head serves adjacent groups of query heads. Fold group into
        # time for the matmuls, so the cache never needs to be repeated.
        q = q.reshape(1, self.kv_heads, -1, self.d)
        scores = torch.matmul(q, keys.transpose(-1, -2)) / math.sqrt(self.d)
        scores = scores.reshape(1, self.heads, t, -1) + mask
        probs = F.softmax(scores, dim=-1).reshape(1, self.kv_heads, q.shape[2], -1)
        out = torch.matmul(probs, values).reshape(1, self.heads, t, self.d)
        return self.o_proj(out.transpose(1, 2).reshape(1, t, -1)), keys, values


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, ff = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = nn.Linear(h, ff, bias=False)
        self.up_proj = nn.Linear(h, ff, bias=False)
        self.down_proj = nn.Linear(ff, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg)
        self.mlp = MLP(cfg)

    def forward(self, h, cos, sin, start, mask, keys, values):
        out, keys, values = self.self_attn(self.input_layernorm(h), cos, sin, start, mask, keys, values)
        h = h + out
        return h + self.mlp(self.post_attention_layernorm(h)), keys, values


class Nanbeige(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.model.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.model.norm = RMSNorm(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def state_shapes(self, cache):
        shape = (1, self.cfg["num_key_value_heads"], cache, self.cfg["head_dim"])
        return {f"{kind}_{i}": shape for i in range(len(self.model.layers) * self.cfg["num_loops"])
                for kind in ("k", "v")}

    def run(self, tokens, input_pos, mask, kv_cache, logits):
        d = self.cfg["head_dim"]
        inv_freq = 1 / self.cfg["rope_theta"] ** (torch.arange(0, d, 2).float() / d)
        freq = input_pos.float()[:, None] * inv_freq
        angle = torch.cat((freq, freq), dim=-1)
        cos, sin = angle.cos(), angle.sin()
        zero = torch.zeros_like(input_pos[0])
        start = [zero, zero, input_pos[0], zero]
        h = self.model.embed_tokens(tokens)
        new = {}
        for loop in range(self.cfg["num_loops"]):
            for i, layer in enumerate(self.model.layers):
                slot = loop * len(self.model.layers) + i
                k, v = f"k_{slot}", f"v_{slot}"
                h, new[k], new[v] = layer(h, cos, sin, start, mask, kv_cache[k], kv_cache[v])
            h = self.model.norm(h)
        out = {"kv_cache": new}
        if logits:
            out["logits"] = self.lm_head(h)
        return out


class Signature(nn.Module):
    def __init__(self, model, *, logits):
        super().__init__()
        self.model, self.logits = model, logits

    def forward(self, tokens, input_pos, mask, kv_cache):
        return self.model.run(tokens, input_pos, mask, kv_cache, self.logits)


def load(snapshot):
    snapshot = Path(snapshot)
    cfg = json.loads((snapshot / "config.json").read_text())
    with torch.device("meta"):
        model = Nanbeige(cfg)
    weights = {}
    shapes = model.state_dict()
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():
                if name in weights or name not in shapes:
                    raise ValueError(f"unexpected or duplicate weight {name} in {shard.name}")
                weights[name] = f.get_tensor(name).float()
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval()


def sample_inputs(model, length, cache):
    return dict(tokens=torch.zeros((1, length), dtype=torch.int32), input_pos=torch.arange(length, dtype=torch.int32),
                mask=torch.zeros(1, 1, length, cache),
                kv_cache={k: torch.zeros(s) for k, s in model.state_shapes(cache).items()})

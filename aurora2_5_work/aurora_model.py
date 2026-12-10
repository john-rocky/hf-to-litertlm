"""Aurora2.5 batch-one decoder with fixed-shape external KV caches."""
import json
import math
import sys
from pathlib import Path

import torch
from litert_torch.generative.custom_ops.dynamic_update_slice import dynamic_update_slice
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from olala_work.olala_model import ExpertBank


def parameter(*shape):
    return nn.Parameter(torch.empty(shape))


def rms(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg, index, quantized):
        super().__init__()
        h, self.d = cfg["hidden_size"], cfg["head_dim"]
        self.heads, self.gate_dim = cfg["num_attention_heads"], cfg["gate_dim"]
        self.eps = cfg["rms_norm_eps"]
        experts, ff, shared = cfg["num_experts"], cfg["expert_intermediate_size"], cfg["shared_intermediate_size"]
        self.ln1, self.ln2 = parameter(h), parameter(h)
        self.wq, self.wk, self.wv = parameter(self.heads * self.d, h), parameter(self.d, h), parameter(self.d, h)
        self.wo = parameter(h, self.heads * self.d)
        self.q_norm, self.k_norm = parameter(self.heads, self.d), parameter(1, self.d)
        self.lam = parameter(2)
        self.vl = parameter(2) if index else None
        self.attention_gate = nn.Linear(self.gate_dim, self.heads, bias=False)
        self.router = nn.Linear(h, experts)
        self.register_buffer("router_bias", torch.empty(experts))
        self.w13 = ExpertBank(experts, 2 * ff, h, quantized)
        self.w2 = ExpertBank(experts, h, ff, quantized)
        self.s13, self.s2 = parameter(2 * shared, h), parameter(h, shared)

    def experts(self, x):
        scores = self.router(x)
        ids = (scores + self.router_bias).topk(2, dim=-1).indices
        weights = scores.softmax(-1).gather(-1, ids)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        flat = ids.flatten()
        inputs = x[:, None, :, None].expand(-1, 2, -1, -1).reshape(-1, x.shape[-1], 1)
        gate, up = self.w13(inputs, flat).chunk(2, dim=1)
        values = self.w2(F.silu(gate) * up, flat).reshape(x.shape[0], 2, -1)
        return (values * weights.unsqueeze(-1)).sum(1)

    def forward(self, x, embedding, first_values, cos, sin, start, mask, keys, values):
        x = self.lam[0] * x + self.lam[1] * embedding
        a = rms(x, self.ln1, self.eps)
        q = F.linear(a, self.wq).reshape(-1, self.heads, self.d)
        k = F.linear(a, self.wk).reshape(-1, 1, self.d)
        v = F.linear(a, self.wv)
        if self.vl is None:
            first_values = v
        else:
            v = self.vl[0] * v + self.vl[1] * first_values
        q = rotate(rms(q, self.q_norm, self.eps), cos, sin).transpose(0, 1)
        k = rotate(rms(k, self.k_norm, self.eps), cos, sin).transpose(0, 1)
        keys = dynamic_update_slice(keys, k[None], start)
        values = dynamic_update_slice(values, v[None, None], start)
        # All four query heads read the same KV head.
        scores = q @ keys[0, 0].T / math.sqrt(self.d)
        heads = ((scores + mask[0]).softmax(-1) @ values[0, 0]).transpose(0, 1)
        gate = 2 * self.attention_gate(a[:, :self.gate_dim]).sigmoid()
        x = x + F.linear((heads * gate.unsqueeze(-1)).reshape(x.shape[0], -1), self.wo)
        m = rms(x, self.ln2, self.eps)
        gate, up = F.linear(m, self.s13).chunk(2, dim=-1)
        shared = F.linear(F.silu(gate) * up, self.s2)
        return x + shared + self.experts(m), first_values, keys, values


class Aurora(nn.Module):
    def __init__(self, cfg, quantized):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.final_norm = parameter(cfg["hidden_size"])
        self.blocks = nn.ModuleList(Block(cfg, i, quantized) for i in range(cfg["num_hidden_layers"]))

    def state_shapes(self, cache):
        return {f"{kind}_{i}": (1, 1, cache, self.cfg["head_dim"])
                for i in range(len(self.blocks)) for kind in ("k", "v")}

    def run(self, tokens, input_pos, mask, kv_cache, logits):
        d = self.cfg["head_dim"]
        inv = 1 / self.cfg["rope_base"] ** (torch.arange(0, d, 2).float() / d)
        phase = input_pos.float()[:, None, None] * inv
        cos, sin = phase.cos(), phase.sin()
        zero = torch.zeros_like(input_pos[0])
        start = [zero, zero, input_pos[0], zero]
        embedding = self.tok_emb(tokens)[0]
        x, first_values = embedding, None
        state = {}
        for i, block in enumerate(self.blocks):
            k, v = f"k_{i}", f"v_{i}"
            x, first_values, state[k], state[v] = block(
                x, embedding, first_values, cos, sin, start, mask, kv_cache[k], kv_cache[v])
        out = {"kv_cache": state}
        if logits:
            cap = self.cfg["logit_softcap"]
            y = F.linear(rms(x, self.final_norm, self.cfg["rms_norm_eps"]), self.tok_emb.weight)
            out["logits"] = (cap * (y / cap).tanh())[None]
        return out


def load(snapshot, quantized):
    cfg = json.loads((snapshot / "config.json").read_text())
    with torch.device("meta"):
        model = Aurora(cfg, quantized)
    weights = {}
    rename = {"router_w": "router.weight", "router_b": "router.bias", "ag_w": "attention_gate.weight"}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():
                value = f.get_tensor(name).float()
                if name.endswith((".w13", ".w2")):
                    if quantized:
                        scale = (value.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30)
                        value = (value / scale).round().clamp(-127, 127).to(torch.int8)
                        weights[name + ".scale"] = scale
                    name += ".weight"
                else:
                    base, _, leaf = name.rpartition(".")
                    if leaf in rename:
                        name = f"{base}.{rename[leaf]}"
                if name in weights:
                    raise ValueError(f"duplicate checkpoint tensor {name}")
                weights[name] = value
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)

"""Single-token LiteRT graphs for VieNeu's semantic and acoustic transformers.

The host owns the cache and appends only the K/V rows returned by a call.
Each attention sees the current row at the last column of its finite mask.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Weights(nn.Module):
    def __init__(self, state):
        super().__init__()
        for name, value in state.items():
            self.register_buffer(name.replace(".", "__"), value.float().contiguous())

    def weight(self, key):
        return getattr(self, key.replace(".", "__"))

    def linear(self, x, key):
        return F.linear(x, self.weight(key + ".weight"))


def rms(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def rotate_half(x, cosine, sine):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cosine - b * sine, b * cosine + a * sine), dim=-1)


class CachedDecoder(Weights):
    def __init__(self, cfg, weights, acoustic):
        prefix = "acoustic_decoder." if acoustic else "semantic_backbone."
        super().__init__(
            {
                k[len(prefix) :]: v
                for k, v in weights.items()
                if k.startswith(prefix) and "embed" not in k and "slot_pos" not in k
            }
        )
        self.acoustic = acoustic
        self.width = cfg["hidden_size"]
        self.eps = cfg["rms_norm_eps"]
        if acoustic:
            self.layers = cfg["local_num_hidden_layers"]
            self.heads = self.kv = cfg["local_num_attention_heads"]
            self.dim = self.width // self.heads
        else:
            self.layers = cfg["num_hidden_layers"]
            self.heads = cfg["num_attention_heads"]
            self.kv = cfg["num_key_value_heads"]
            self.dim = cfg["head_dim"]

    def attention(self, q, k, v, cache, mask, i):
        # Treat the query groups as rows of each KV head's matrix. This avoids
        # rank-five expansion of grouped K/V on mobile delegates.
        base = 2 * i * self.kv
        keys = torch.cat((cache[base : base + self.kv], k.reshape(self.kv, 1, self.dim)), dim=1)
        vals = torch.cat((cache[base + self.kv : base + 2 * self.kv], v.reshape(self.kv, 1, self.dim)), dim=1)
        q = q.reshape(self.kv, self.heads // self.kv, self.dim)
        scores = torch.bmm(q * self.dim**-0.5, keys.transpose(1, 2)) + mask
        return torch.bmm(scores.softmax(-1), vals).reshape(1, -1)

    def step(self, x, cache, mask, cosine=None, sine=None):
        rows = []
        for i in range(self.layers):
            p = f"layers.{i}."
            if self.acoustic:
                h = rms(x, self.weight(p + "norm1.weight"), self.eps)
                q, k, v = self.linear(h, p + "attn.qkv").reshape(3, self.heads, self.dim).unbind()
                attn = p + "attn."
                norm2, gate, up, down = "norm2", "ff_gate", "ff_up", "ff_down"
            else:
                h = rms(x, self.weight(p + "input_layernorm.weight"), self.eps)
                attn = p + "self_attn."
                q, k, v = [
                    self.linear(h, attn + key + "_proj").reshape(-1, self.dim) for key in ("q", "k", "v")
                ]
                norm2, gate, up, down = (
                    "post_attention_layernorm",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                )
            q = rms(q, self.weight(attn + "q_norm.weight"), self.eps)
            k = rms(k, self.weight(attn + "k_norm.weight"), self.eps)
            if not self.acoustic:
                q, k = rotate_half(q, cosine, sine), rotate_half(k, cosine, sine)
            rows.extend((k, v))
            h = self.attention(q, k, v, cache, mask, i)
            x = x + self.linear(h, attn + "o_proj")
            h = rms(x, self.weight(p + norm2 + ".weight"), self.eps)
            x = x + self.linear(F.silu(self.linear(h, p + gate)) * self.linear(h, p + up), p + down)
        return rms(x, self.weight("norm.weight"), self.eps), torch.cat(rows)

    def inputs(self, capacity):
        return (
            torch.zeros(1, self.width),
            torch.zeros(2 * self.layers * self.kv, capacity - 1, self.dim),
            torch.zeros(1, 1, capacity),
        )


class Backbone(CachedDecoder):
    def __init__(self, cfg, weights):
        super().__init__(cfg, weights, False)

    def forward(self, row, cache, mask, cosine, sine):
        return self.step(row, cache, mask, cosine, sine)

    def inputs(self, capacity):
        return (*super().inputs(capacity), torch.ones(1, self.dim // 2), torch.zeros(1, self.dim // 2))


class Predictor(CachedDecoder):
    def __init__(self, cfg, weights):
        super().__init__(cfg, weights, True)

    def forward(self, row, cache, mask):
        return self.step(row, cache, mask)

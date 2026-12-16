"""Coatl-1 text decoder (Wall Attention) as a static graph. Checkpoint names match the author's layers.

Wall Attention scores a query i against a key j as sum_c q_ic k_jc exp(L_ic - L_jc), where L is the running sum of
the clamped log forget gates of the key's head. As in the author's cache, a key is stored multiplied by
exp(A - L_j), with A the running sum at the end of the block of 64 positions before its own, and a query is
multiplied by exp(L_i - A) for each block: both factors stay bounded, and their product is the decay. The key cache
holds the stored key and L side by side ([.., 0:D] and [.., D:2D]), so a later step reads the anchors and the last
sum from the cache.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
import torch.nn.functional as F
from tfl_ops import tfl_gather
from litert_torch.generative.custom_ops.dynamic_update_slice import dynamic_update_slice
from safetensors import safe_open
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps))


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg["hidden_size"]
        self.heads, self.kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.d = cfg["head_dim"]
        self.gpu = False
        self.block = cfg["block_size"]
        self.clamp = cfg["log_gate_clamp"]
        self.q_proj = nn.Linear(h, self.heads * self.d, bias=False)
        self.k_proj = nn.Linear(h, self.kv_heads * self.d, bias=False)
        self.v_proj = nn.Linear(h, self.kv_heads * self.d, bias=False)
        self.o_proj = nn.Linear(self.heads * self.d, h, bias=False)
        self.forget_gate_proj = nn.Linear(h, self.kv_heads * self.d, bias=False)
        self.forget_gate_bias = nn.Parameter(torch.empty(self.kv_heads * self.d))
        self.output_gate_proj = nn.Linear(h, self.heads, bias=False)
        self.q_norm = RMSNorm(self.d, cfg["rms_norm_eps"])
        self.k_norm = RMSNorm(self.d, cfg["rms_norm_eps"])

    def forward(self, x, start, mask, keys, values):
        t, hk, d, block = x.shape[1], self.kv_heads, self.d, self.block
        g = self.heads // hk
        cache = keys.shape[2]
        nb = cache // block
        q = self.q_norm(self.q_proj(x).view(1, t, self.heads, d)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(1, t, hk, d)).transpose(1, 2)
        v = self.v_proj(x).view(1, t, hk, d).transpose(1, 2)
        logits = self.forget_gate_proj(x) + self.forget_gate_bias
        exp_gate = torch.exp(F.logsigmoid(logits) / self.clamp)
        log_gates = (exp_gate - 1) * self.clamp if self.gpu else -self.clamp * (1 - exp_gate)
        log_gates = log_gates.view(1, t, hk, d).transpose(1, 2)

        # The running sum continues from the cache row before this step's first position.
        before = torch.clamp(start - 1, min=0).reshape(1)
        if self.gpu:
            last = tfl_gather(keys[..., d:], before, 2)
        else:
            last = torch.index_select(keys[..., d:], 2, before)
        last = last * (start > 0).to(torch.float32)
        sums = last + torch.cumsum(log_gates, dim=2)
        zero = torch.zeros_like(start)
        offsets = [zero, zero, start, zero]
        keys = dynamic_update_slice(keys, torch.cat([k, sums], dim=-1), offsets)
        # Anchor of block b = running sum at the end of block b-1; block 0 has 0.
        positions = start + torch.arange(t, dtype=start.dtype)
        if self.gpu:
            # Use one-dimensional int32 indices on the cache sequence axis.
            tails = tfl_gather(keys[..., d:], torch.arange(block - 1, cache, block, dtype=torch.int32), 2)
            # aten.div(trunc) lowers through float; the cache length and block ids are static.
            block_ids = torch.tensor([i // block for i in range(cache)], dtype=torch.int32)
            blocks = tfl_gather(block_ids, positions.reshape(t), 0)
        else:
            tails = keys[..., d:].reshape(1, hk, nb, block, d)[:, :, :, block - 1, :]
            blocks = torch.div(positions, block, rounding_mode="floor")
        anchors = torch.cat([torch.zeros_like(tails[:, :, :1]), tails[:, :, :nb - 1]], dim=2)
        own = tfl_gather(anchors, blocks, 2) if self.gpu else torch.index_select(anchors, 2, blocks)
        # Within a block the gates are clamped, so the factor is at most exp(block * clamp); the bound only keeps a
        # stale anchor finite.
        stored = k * torch.exp(torch.clamp(own - sums, max=block * self.clamp))
        keys = dynamic_update_slice(keys, torch.cat([stored, sums], dim=-1), offsets)
        values = dynamic_update_slice(values, v, offsets)

        # Query factors per block: <= 1 for the blocks a query can see, clamped for the later (masked) blocks.
        if self.gpu:
            scale = torch.exp(torch.clamp(sums.reshape(hk, 1, t, d) - anchors.reshape(hk, nb, 1, d), max=0))
            # Both operands have matching (time, channel) order. Flatten that pair while
            # broadcasting query groups over blocks, then recover channels for the dot product.
            q = q.reshape(hk, 1, g, t * d) * scale.reshape(hk, nb, 1, t * d)
            q = q.reshape(hk, nb, g * t, d)
        else:
            scale = torch.exp(torch.clamp(sums.unsqueeze(3) - anchors.unsqueeze(2), max=0))  # [1, hk, t, nb, d]
            q = q.reshape(1, hk, g, t, 1, d) * scale.unsqueeze(2)  # [1, hk, g, t, nb, d]
            q = q.permute(0, 1, 4, 2, 3, 5).reshape(hk, nb, g * t, d)
        k_blocks = keys[..., :d].reshape(hk, nb, block, d)
        scores = torch.matmul(q, k_blocks.transpose(-1, -2)) / math.sqrt(d)  # [hk, nb, g*t, block]
        if self.gpu:
            scores = scores.transpose(1, 2).reshape(1, self.heads, t, cache)
        else:
            scores = scores.reshape(hk, nb, g, t, block).permute(0, 2, 3, 1, 4).reshape(1, self.heads, t, cache)
        probs = F.softmax(scores + mask, dim=-1).reshape(1, hk, g * t, cache)
        out = torch.matmul(probs, values).reshape(1, self.heads, t, d).transpose(1, 2)
        out = out * torch.sigmoid(self.output_gate_proj(x)).unsqueeze(-1)
        return self.o_proj(out.reshape(1, t, -1)), keys, values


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
        h, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.input_layernorm = RMSNorm(h, eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(h, eps)
        self.pre_feedforward_layernorm = RMSNorm(h, eps)
        self.mlp = MLP(cfg)
        self.post_feedforward_layernorm = RMSNorm(h, eps)

    def forward(self, h, start, mask, keys, values):
        out, keys, values = self.self_attn(self.input_layernorm(h), start, mask, keys, values)
        h = h + self.post_attention_layernorm(out)
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h))), keys, values


class Coatl(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.model.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.model.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def state_shapes(self, cache):
        if cache % self.cfg["block_size"]:
            raise ValueError(f"cache {cache} is not a multiple of block_size {self.cfg['block_size']}")
        shape = (1, self.cfg["num_key_value_heads"], cache, self.cfg["head_dim"])
        out = {}
        for i in range(len(self.model.layers)):
            out[f"k_{i}"] = shape[:3] + (2 * shape[3],)
            out[f"v_{i}"] = shape
        return out

    def run(self, tokens, input_pos, mask, kv_cache, logits):
        # The runtime writes a step's rows contiguously from its first position; padded rows past the prompt only
        # touch cache rows that a later step overwrites before any query can see them.
        start = input_pos[0]
        h = self.model.embed_tokens(tokens)
        new = {}
        for i, layer in enumerate(self.model.layers):
            k, v = f"k_{i}", f"v_{i}"
            h, new[k], new[v] = layer(h, start, mask, kv_cache[k], kv_cache[v])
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


def load(snapshot, *, defer_matrices=False, gpu=False):
    snapshot = Path(snapshot)
    cfg = json.loads((snapshot / "config.json").read_text())
    with torch.device("meta"):
        model = Coatl(cfg)
    for layer in model.model.layers:
        layer.self_attn.gpu = gpu
    weights = {}
    shapes = model.state_dict()
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():
                if name in weights or name not in shapes:
                    raise ValueError(f"unexpected or duplicate weight {name} in {shard.name}")
                shape = f.get_slice(name).get_shape()
                if defer_matrices and len(shape) == 2:
                    weights[name] = torch.empty(1).expand(shape)
                else:
                    weights[name] = f.get_tensor(name).float()
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval()


def sample_inputs(model, length, cache):
    return dict(tokens=torch.zeros((1, length), dtype=torch.int32), input_pos=torch.arange(length, dtype=torch.int32),
                mask=torch.zeros(1, 1, length, cache),
                kv_cache={k: torch.zeros(s) for k, s in model.state_shapes(cache).items()})

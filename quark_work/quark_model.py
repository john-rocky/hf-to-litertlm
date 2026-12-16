"""Static Quark decoder. State names and the mask follow the LiteRT-LM prefill/decode API."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from tfl_ops import tfl_gather
from litert_torch.generative.custom_ops.dynamic_update_slice import dynamic_update_slice
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


def rotary_table(cfg, local, cache):
    """Compute in float64 as in the source. The exported graph only indexes float32 rows."""
    dim = cfg["head_dim"]
    theta = cfg["rope_theta_local" if local else "rope_theta_global"]
    inv = 1 / theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    amplitude = 1.0
    yarn = cfg.get("rope_parameters")
    if not local and yarn is not None:
        rotations = yarn["original_max_position_embeddings"] * inv / (2 * math.pi)
        gamma = ((rotations - yarn["beta_slow"]) / (yarn["beta_fast"] - yarn["beta_slow"])).clamp(0, 1)
        inv = (1 - gamma) * (inv / yarn["factor"]) + gamma * inv
        amplitude = (1 + 0.1 * math.log(yarn["factor"])) * yarn["mscale"]
    angles = torch.arange(cache)[:, None] * inv
    return torch.cat((angles.cos(), angles.sin()), dim=-1).mul(amplitude).float()


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x):
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)) * self.weight


class ValueResidual(nn.Module):
    def __init__(self, width, heads, anchors):
        super().__init__()
        self.w_z = nn.Parameter(torch.empty(heads + heads * anchors, width))
        self.lam = nn.Parameter(torch.empty(heads, anchors))

    def forward(self, x, v, anchor):
        heads, anchors = self.lam.shape
        z = F.linear(x, self.w_z) * (x.shape[-1] ** -0.5)
        scale = 2 * z[..., :heads].sigmoid().unsqueeze(-1)
        mix = self.lam + z[..., heads:].reshape(1, x.shape[1], heads, anchors).tanh()
        return scale * v + mix @ anchor


def real_token_count(input_pos):
    # The exporter widens torch.sum(int32) to int64. Pairwise adds keep
    # the count in int32 at every stage, including non-power-of-two widths.
    width = input_pos.shape[0]
    expected = input_pos[0] + torch.arange(width, dtype=torch.int32)
    counts = (input_pos == expected).int()
    padded = 1 << (width - 1).bit_length()
    if padded != width:
        counts = F.pad(counts, (0, padded - width))
    while counts.shape[0] > 1:
        left, right = counts.chunk(2)
        counts = left + right
    return counts[0]


def write_cache(cache, values, start):
    # A padded final prefill can straddle the end of the cache. Without
    # scratch space DYNAMIC_UPDATE_SLICE clamps its start and overwrites
    # earlier real tokens. Discard the extra pad rows after the write.
    t = values.shape[2]
    if t == 1:
        return dynamic_update_slice(cache, values, start)
    padded = F.pad(cache, (0, 0, 0, t - 1))
    return dynamic_update_slice(padded, values, start)[:, :, :cache.shape[2], :]


class Attention(nn.Module):
    def __init__(self, cfg, idx, local):
        super().__init__()
        width = cfg["hidden_size"]
        self.heads, self.dim = cfg["num_attention_heads"], cfg["head_dim"]
        anchors = cfg["num_local_key_value_heads"]
        self.kv = anchors if local else cfg["num_key_value_heads"]
        self.q_proj = nn.Linear(width, self.heads * self.dim, bias=False)
        self.kv_proj = nn.Linear(width, 2 * self.kv * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, width, bias=False)
        self.q_norm = RMSNorm(self.dim, cfg["rms_norm_eps"])
        self.k_norm = RMSNorm(self.dim, cfg["rms_norm_eps"])
        self.sink = nn.Parameter(torch.empty(self.heads)) if local else None
        self.mgvr = ValueResidual(width, self.kv, anchors) if idx else None

    def forward(self, x, rope, anchor, mask, start, keys, values):
        t = x.shape[1]
        q = self.q_proj(x).reshape(1, t, self.heads, self.dim).transpose(1, 2)
        k, v = self.kv_proj(x).chunk(2, dim=-1)
        k = k.reshape(1, t, self.kv, self.dim)
        v = v.reshape(1, t, self.kv, self.dim)
        if self.mgvr is None:
            anchor = v
        else:
            v = self.mgvr(x, v, anchor)
        q = rotate(self.q_norm(q), *rope)
        k = rotate(self.k_norm(k.transpose(1, 2)), *rope)
        keys = write_cache(keys, k, start)
        values = write_cache(values, v.transpose(1, 2), start)
        # Adjacent query heads share one KV head on global layers.
        q = q.reshape(1, self.kv, -1, self.dim)
        scores = (q @ keys.transpose(2, 3)) * (self.dim ** -0.5)
        scores = scores.reshape(1, self.heads, t, -1) + mask
        if self.sink is not None:
            # Replicate the single sink column using INT32 indices. An
            # expand here lowers to BROADCAST_TO with an INT64 shape.
            sink = tfl_gather(self.sink.reshape(1, self.heads, 1, 1), torch.zeros(t, dtype=torch.int32), 2)
            probs = torch.cat((sink, scores), dim=-1).softmax(-1)[..., 1:]
        else:
            probs = scores.softmax(-1)
        y = probs.reshape(1, self.kv, q.shape[2], -1) @ values
        y = y.reshape(1, self.heads, t, self.dim).transpose(1, 2).reshape(1, t, -1)
        return self.o_proj(y), anchor, keys, values


class ShortConv(nn.Module):
    def __init__(self, width, kernel):
        super().__init__()
        self.in_proj = nn.Linear(width, 3 * width, bias=False)
        self.conv = nn.Conv1d(width, width, kernel, groups=width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, x, history, tail):
        b, c, u = self.in_proj(x).chunk(3, dim=-1)
        z = torch.cat((history, b * u), dim=1)
        # Four depthwise taps, including cached inputs across signature calls.
        taps = self.conv.weight[:, 0, :].unbind(1)
        y = sum(z[:, i:i + x.shape[1]] * w for i, w in enumerate(taps))
        return self.out_proj(c * y), tfl_gather(z, tail, 1)


class LocalMixer(nn.Module):
    def __init__(self, cfg, idx):
        super().__init__()
        self.swa = Attention(cfg, idx, True)
        self.conv = ShortConv(cfg["hidden_size"], cfg["conv_kernel_size"])
        self.mix = nn.Parameter(torch.empty(cfg["hidden_size"]))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, ff = cfg["hidden_size"], cfg["intermediate_size"]
        self.w_gate_up = nn.Linear(width, 2 * ff, bias=False)
        self.w_down = nn.Linear(ff, width, bias=False)

    def forward(self, x):
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.relu(g).square() * u)


class Layer(nn.Module):
    def __init__(self, cfg, idx):
        super().__init__()
        self.local = cfg["layer_types"][idx] == "hybrid_sliding"
        self.mixer = LocalMixer(cfg, idx) if self.local else Attention(cfg, idx, False)
        self.mlp = MLP(cfg)
        for name in ("norm_mix", "post_mix", "norm_mlp", "post_mlp"):
            setattr(self, name, RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"]))
        self.write = 2 * idx + 2

    def finish(self, x, mixed):
        n = self.write
        x = math.sqrt((n - 1) / n) * x + (1 / math.sqrt(n)) * self.post_mix(mixed)
        h = self.post_mlp(self.mlp(self.norm_mlp(x)))
        return math.sqrt(n / (n + 1)) * x + (1 / math.sqrt(n + 1)) * h


class Quark(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.norm_emb = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.layers = nn.ModuleList(Layer(cfg, i) for i in range(cfg["num_hidden_layers"]))
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def state_shapes(self, cache):
        shapes = {}
        for i, layer in enumerate(self.layers):
            attn = layer.mixer.swa if layer.local else layer.mixer
            for kind in ("k", "v"):
                shapes[f"{kind}_{i}"] = (1, attn.kv, cache, attn.dim)
            if layer.local:
                shapes[f"conv_{i}"] = (1, self.cfg["conv_kernel_size"] - 1, self.cfg["hidden_size"])
        return shapes

    def run(self, tokens, input_pos, mask, kv_cache, logits):
        local = tfl_gather(self.local_rope, input_pos, 0).chunk(2, dim=-1)
        glob = tfl_gather(self.global_rope, input_pos, 0).chunk(2, dim=-1)
        zero = torch.zeros_like(input_pos[0])
        start = [zero, zero, input_pos[0], zero]
        key_pos = torch.arange(mask.shape[-1], dtype=torch.int32)
        old = key_pos <= input_pos[:, None] - self.cfg["sliding_window"]
        sliding = torch.where(old, -1.e30, mask)
        # The runtime pads a short prefill with position zero. Advance the
        # convolution state only through the last real position.
        length = real_token_count(input_pos)
        # LiteRT-LM restarts positions on a new session but reuses the state
        # buffers. Drop the convolution rows of the previous session there.
        fresh = (input_pos[0] == zero).float()
        tail = length + torch.arange(self.cfg["conv_kernel_size"] - 1, dtype=torch.int32)
        x = self.norm_emb(self.embed_tokens(tokens))
        anchor = None
        new = {}
        for i, layer in enumerate(self.layers):
            h = layer.norm_mix(x)
            k, v = f"k_{i}", f"v_{i}"
            mixer = layer.mixer
            attn = mixer.swa if layer.local else mixer
            y, anchor, new[k], new[v] = attn(h, local if layer.local else glob, anchor,
                                              sliding if layer.local else mask, start, kv_cache[k], kv_cache[v])
            if layer.local:
                name = f"conv_{i}"
                rows = kv_cache[name]
                conv, new[name] = mixer.conv(h, rows - rows * fresh, tail)
                y = conv + mixer.mix.sigmoid() * (y - conv)
            x = layer.finish(x, y)
        out = {"kv_cache": new}
        if logits:
            out["logits"] = F.linear(self.norm(x), self.embed_tokens.weight)
        return out


def load(snapshot, cache):
    cfg = json.loads((snapshot / "config.json").read_text())
    with torch.device("meta"):
        model = Quark(cfg)
    tensors = {}
    for path in sorted(snapshot.glob("*.safetensors")):
        for name, tensor in load_file(path).items():
            key = name.removeprefix("model.")
            if not name.startswith("model.") or key in tensors:
                raise ValueError(f"unexpected or duplicate checkpoint tensor {name}")
            tensors[key] = tensor.float()
    model.load_state_dict(tensors, assign=True, strict=True)
    model.register_buffer("local_rope", rotary_table(cfg, True, cache), persistent=False)
    model.register_buffer("global_rope", rotary_table(cfg, False, cache), persistent=False)
    return model.eval().requires_grad_(False)

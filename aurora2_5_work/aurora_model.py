"""Aurora batch-one decoder with fixed-shape external KV caches."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from tfl_ops import tfl_gather, tfl_topk_v2
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from olala_work.olala_model import ExpertBank
from quark_work.quark_model import write_cache


def parameter(*shape):
    return nn.Parameter(torch.empty(shape))


def rms(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg, index, quantized, gpu=False):
        super().__init__()
        h, self.d = cfg["hidden_size"], cfg["head_dim"]
        self.heads, self.gate_dim = cfg["num_attention_heads"], cfg["gate_dim"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.gpu = gpu
        self.top_k = 1 if cfg["model_type"] == "aurora2" else 2
        self.eps = cfg["rms_norm_eps"]
        experts, ff, shared = cfg["num_experts"], cfg["expert_intermediate_size"], cfg["shared_intermediate_size"]
        self.ln1, self.ln2 = parameter(h), parameter(h)
        self.wq = parameter(self.heads * self.d, h)
        self.wk = parameter(self.kv_heads * self.d, h)
        self.wv = parameter(self.kv_heads * self.d, h)
        self.wo = parameter(h, self.heads * self.d)
        self.q_norm, self.k_norm = parameter(self.heads, self.d), parameter(self.kv_heads, self.d)
        self.lam = parameter(2)
        self.vl = parameter(2) if index else None
        self.attention_gate = nn.Linear(self.gate_dim, self.heads, bias=False)
        self.router = nn.Linear(h, experts)
        self.register_buffer("router_bias", torch.empty(experts) if self.top_k == 2 else None)
        self.w13 = ExpertBank(experts, 2 * ff, h, quantized)
        self.w2 = ExpertBank(experts, h, ff, quantized)
        self.s13, self.s2 = parameter(2 * shared, h), parameter(h, shared)

    def experts(self, x):
        scores = self.router(x)
        probs = scores.softmax(-1)
        if self.gpu:
            ranked = probs if self.top_k == 1 else scores + self.router_bias
            weights, ids = tfl_topk_v2(ranked, self.top_k)
            if self.top_k == 2:
                offsets = torch.arange(x.shape[0], dtype=torch.int32) * scores.shape[-1]
                indices = (ids + offsets[:, None]).flatten()
                weights = tfl_gather(probs.flatten(), indices, 0).reshape_as(ids)
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        elif self.top_k == 1:
            weights, ids = probs.max(dim=-1, keepdim=True)
        else:
            ids = (scores + self.router_bias).topk(self.top_k, dim=-1).indices
            weights = probs.gather(-1, ids)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        if hasattr(self, "fused_experts"):
            return self.fused_experts(x, weights, ids)
        flat = ids.flatten()
        if self.gpu:
            repeated = torch.stack((x, x), dim=1) if self.top_k == 2 else x
            inputs = repeated.reshape(-1, x.shape[-1], 1)
        else:
            inputs = x[:, None, :, None].expand(-1, self.top_k, -1, -1).reshape(-1, x.shape[-1], 1)
        gate, up = self.w13(inputs, flat).chunk(2, dim=1)
        values = self.w2(F.silu(gate) * up, flat).reshape(x.shape[0], self.top_k, -1)
        return (values * weights.unsqueeze(-1)).sum(1)

    def forward(self, x, embedding, first_values, cos, sin, start, mask, keys, values):
        x = self.lam[0] * x + self.lam[1] * embedding
        a = rms(x, self.ln1, self.eps)
        q = F.linear(a, self.wq).reshape(-1, self.heads, self.d)
        k = F.linear(a, self.wk).reshape(-1, self.kv_heads, self.d)
        v = F.linear(a, self.wv)
        if self.vl is None:
            first_values = v
        else:
            v = self.vl[0] * v + self.vl[1] * first_values
        q = rotate(rms(q, self.q_norm, self.eps), cos, sin).transpose(0, 1)
        k = rotate(rms(k, self.k_norm, self.eps), cos, sin).transpose(0, 1)
        keys = write_cache(keys, k[None], start)
        values = write_cache(values, v.reshape(-1, self.kv_heads, self.d).transpose(0, 1)[None], start)
        length = x.shape[0]
        q = q.reshape(self.kv_heads, -1, self.d)
        scores = (q @ keys[0].transpose(1, 2)).reshape(self.heads, length, -1) / math.sqrt(self.d)
        probs = (scores + mask[0]).softmax(-1).reshape(self.kv_heads, q.shape[1], -1)
        heads = (probs @ values[0]).reshape(self.heads, length, self.d).transpose(0, 1)
        gate = 2 * self.attention_gate(a[:, :self.gate_dim]).sigmoid()
        x = x + F.linear((heads * gate.unsqueeze(-1)).reshape(x.shape[0], -1), self.wo)
        m = rms(x, self.ln2, self.eps)
        gate, up = F.linear(m, self.s13).chunk(2, dim=-1)
        shared = F.linear(F.silu(gate) * up, self.s2)
        return x + shared + self.experts(m), first_values, keys, values


class Aurora(nn.Module):
    def __init__(self, cfg, quantized, gpu=False):
        super().__init__()
        self.cfg = cfg
        self.gpu = gpu
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.final_norm = parameter(cfg["hidden_size"])
        self.blocks = nn.ModuleList(Block(cfg, i, quantized, gpu) for i in range(cfg["num_hidden_layers"]))

    def state_shapes(self, cache):
        return {f"{kind}_{i}": (1, self.cfg["num_key_value_heads"], cache, self.cfg["head_dim"])
                for i in range(len(self.blocks)) for kind in ("k", "v")}

    def embedding(self, tokens, input_pos, kv_cache, state):
        return self.tok_emb(tokens)[0]

    def run(self, tokens, input_pos, mask, kv_cache, logits):
        d = self.cfg["head_dim"]
        inv = 1 / self.cfg["rope_base"] ** (torch.arange(0, d, 2).float() / d)
        phase = input_pos.float()[:, None, None] * inv
        cos, sin = phase.cos(), phase.sin()
        zero = torch.zeros_like(input_pos[0])
        start = [zero, zero, input_pos[0], zero]
        state = {}
        embedding = self.embedding(tokens, input_pos, kv_cache, state)
        x, first_values = embedding, None
        for i, block in enumerate(self.blocks):
            k, v = f"k_{i}", f"v_{i}"
            x, first_values, state[k], state[v] = block(
                x, embedding, first_values, cos, sin, start, mask, kv_cache[k], kv_cache[v])
        out = {"kv_cache": state}
        if logits:
            cap = self.cfg["logit_softcap"]
            normed = rms(x, self.final_norm, self.cfg["rms_norm_eps"])
            if self.gpu:
                scaled = F.linear(normed, self.scaled_head)
            else:
                scaled = F.linear(normed, self.tok_emb.weight) / cap
            out["logits"] = (cap * scaled.tanh())[None]
        return out


def load(snapshot, quantized, *, gpu=False, half_experts=False):
    cfg = json.loads((snapshot / "config.json").read_text())
    model_class = Aurora
    if cfg["model_type"] == "aurora2":
        from aurora2_work.aurora2_model import Aurora2, littlebit_weights
        model_class = Aurora2
    with torch.device("meta"):
        model = model_class(cfg, quantized, gpu)
    weights = {}
    rename = {"router_w": "router.weight", "router_b": "router.bias", "ag_w": "attention_gate.weight"}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            if cfg["architectures"] == ["Aurora2LittleBitForCausalLM"]:
                tensors = littlebit_weights(f)
            else:
                tensors = ((key, f.get_tensor(key).float()) for key in f.keys())
            for name, value in tensors:
                if cfg["model_type"] == "aurora2":
                    name = name.removeprefix("model.")
                if name.endswith((".w13", ".w2")):
                    if quantized:
                        scale = (value.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30)
                        value = (value / scale).round().clamp(-127, 127).to(torch.int8)
                        weights[name + ".scale"] = scale
                    elif half_experts:
                        value = value.half()
                    name += ".weight"
                else:
                    base, _, leaf = name.rpartition(".")
                    if leaf in rename:
                        name = f"{base}.{rename[leaf]}"
                if name in weights:
                    raise ValueError(f"duplicate checkpoint tensor {name}")
                weights[name] = value
    model.load_state_dict(weights, strict=True, assign=True)
    if gpu:
        # The decoder ties the output projection to the embedding and softcaps
        # its logits. Materialize the scaled FC weight before quantization.
        model.register_buffer("scaled_head", model.tok_emb.weight.detach() / cfg["logit_softcap"])
        if cfg["model_type"] == "aurora2":
            model.prepare_gpu()
    return model.eval().requires_grad_(False)

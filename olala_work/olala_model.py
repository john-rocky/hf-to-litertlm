"""Batch-one Olala inference with fixed-shape recurrent and attention caches."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from tfl_ops import tfl_embedding_lookup, tfl_gather, tfl_topk_v2
from litert_torch.generative.custom_ops.dynamic_update_slice import dynamic_update_slice
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


def linear(in_features, out_features):
    return nn.Linear(in_features, out_features, bias=False)


class ExpertBank(nn.Module):
    def __init__(self, count, outputs, inputs, quantized, gpu=False):
        super().__init__()
        self.gpu, self.outputs = gpu, outputs
        shape = (count * outputs, inputs) if gpu else (count, outputs, inputs)
        self.register_buffer("weight", torch.empty(shape, dtype=torch.int8 if quantized else torch.float32))
        self.register_buffer("scale", torch.empty(count, outputs, 1) if quantized else None)

    def forward(self, x, ids):
        if self.gpu:
            # Expert e occupies rows [e * outputs, (e + 1) * outputs) in the table.
            # EMBEDDING_LOOKUP supports an int8 scale per row and returns float32.
            row = torch.arange(self.outputs, dtype=torch.int32, device=ids.device)
            rows = ids[:, None] * self.outputs + row
            w = tfl_embedding_lookup(rows.flatten(), self.weight)
            return torch.bmm(w.reshape(-1, self.outputs, self.weight.shape[1]), x)
        w = tfl_gather(self.weight, ids.int(), 0)
        y = torch.bmm(w.float(), x)
        if self.scale is not None:
            y = y * self.scale.index_select(0, ids)
        return y


class MoE(nn.Module):
    def __init__(self, c, quantized, gpu):
        super().__init__()
        h, e, d, f = (c[k] for k in ("hidden_size", "moe_num_routed_experts",
                                      "moe_routed_input_dim", "moe_routed_intermediate_size"))
        self.gpu = gpu
        self.top_k, self.multiplier = c["moe_num_active_experts"], c["moe_routed_scaling_factor"]
        self.moe_gate, self.down_proj, self.up_proj = linear(h, e), linear(h, d), linear(d, h)
        self.register_buffer("expert_bias", torch.empty(e))
        self.experts = nn.Module()
        self.experts.experts = ExpertBank(e, f, d, quantized, gpu)
        self.experts.output_experts = ExpertBank(e, d, f, quantized, gpu)
        self.shared_experts = nn.Module()
        self.shared_experts.fc_1 = linear(h, c["moe_shared_intermediate_size"])
        self.shared_experts.fc_2 = linear(c["moe_shared_intermediate_size"], h)

    def forward(self, x):
        scores = self.moe_gate(x).sigmoid()
        routes = scores + self.expert_bias
        if self.gpu:
            _, ids = tfl_topk_v2(routes, self.top_k)
            rows = torch.arange(x.shape[0], device=x.device, dtype=torch.int32)
            offsets = ids + (rows * scores.shape[1])[:, None]
            p = tfl_gather(scores.flatten(), offsets.flatten(), 0).reshape_as(ids)
        else:
            ids = torch.topk(routes, self.top_k, dim=-1).indices
            p = scores.gather(-1, ids)
        p = p / (p.sum(-1, keepdim=True) + 1e-20) * self.multiplier
        z = self.down_proj(x)
        if self.gpu:
            # Repeat each token's input once for each selected expert, in token-major order.
            z = torch.cat([z[:, None, :]] * self.top_k, dim=1).reshape(-1, z.shape[-1], 1)
        else:
            z = z[:, None, :, None].expand(-1, self.top_k, -1, -1).reshape(-1, z.shape[-1], 1)
        flat_ids = ids.flatten()
        z = self.experts.experts(z, flat_ids).relu().square()
        z = self.experts.output_experts(z, flat_ids).reshape(x.shape[0], self.top_k, -1)
        return self.shared_experts.fc_2(self.shared_experts.fc_1(x).relu().square()) + self.up_proj(
            (z * p.unsqueeze(-1)).sum(1))


class Norm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(width))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * (1 + self.norm.weight)


class Geodesic(nn.Module):
    def __init__(self, i, gpu):
        super().__init__()
        self.depth = i + 1
        self.gpu = gpu
        self.scale = nn.Parameter(torch.empty(()))
        self.bias = nn.Parameter(torch.empty(()))
        self.register_buffer("prosres_scalar", torch.empty(()))

    def forward(self, x, g):
        norm_sq = x.square().sum(-1, keepdim=True)
        tangent = g - (x * g).sum(-1, keepdim=True) / norm_sq.clamp_min(1e-12) * x
        length = tangent.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
        radius = norm_sq.sqrt().clamp_min(1e-6)
        theta = (length / radius).clamp_max(math.pi / 4)
        theta = ((theta * self.scale + self.bias) / self.depth).clamp_max(math.pi / 4)
        if self.gpu:
            # Scale before dividing to avoid the converter's L2_NORMALIZATION fusion.
            return x * theta.cos() + ((tangent * radius) / length) * theta.sin()
        return x * theta.cos() + (tangent / length) * radius * theta.sin()


def rotate(x, cos, sin):
    left, right = x.chunk(2, -1)
    n = cos.shape[-1]
    a, b = left[..., :n], right[..., :n]
    return torch.cat((a * cos - b * sin, left[..., n:], a * sin + b * cos, right[..., n:]), -1)


class Mamba(nn.Module):
    def __init__(self, c, gpu):
        super().__init__()
        d = c["hidden_size"]
        self.gpu = gpu
        self.p, self.n, self.r = c["mamba_headdim"], c["mamba_d_state"], c["mamba_mimo_dim"]
        self.h = 2 * d // self.p
        h, p, n, r = self.h, self.p, self.n, self.r
        self.in_proj = linear(d, h * (2 * p + 3))
        self.in_proj_dyn = linear(d, 2 * r * n + n // 4)
        self.B_norm, self.C_norm = Norm(n, c["norm_epsilon"]), Norm(n, c["norm_epsilon"])
        self.B_bias, self.C_bias = (nn.Parameter(torch.empty(h, r, n)) for _ in range(2))
        self.in_proj_mimo_x, self.in_proj_mimo_z, self.out_proj_mimo = (
            nn.Parameter(torch.empty(h, r, p)) for _ in range(3))
        self.dt_bias, self.D = (nn.Parameter(torch.empty(h)) for _ in range(2))

    def shapes(self, cache):
        return dict(angle=(1, self.h, 1, self.n // 4), ssm=(1, self.h, self.p, self.n),
                    prev_k=(1, self.h, self.r, self.n), prev_v=(1, self.h, 1, self.p))

    def forward(self, u, state, valid):
        t, h, p, n, r = u.shape[0], self.h, self.p, self.n, self.r
        z, x, dt, a, trap = self.in_proj(u).reshape(t, h, 2*p + 3).split((p, p, 1, 1, 1), -1)
        dt = F.softplus(dt + self.dt_bias[:, None])
        decay = ((-F.softplus(a)).clamp_max(-1e-4) * dt).exp()
        trap = trap.sigmoid()
        b, c, phase = self.in_proj_dyn(u).split((r*n, r*n, n//4), -1)
        b = self.B_norm(b.reshape(t, 1, r, n)) + self.B_bias
        c = self.C_norm(c.reshape(t, 1, r, n)) + self.C_bias
        inc = phase.tanh()[:, None, :] * dt * math.pi
        angle, ssm, prev_k, prev_v = (state[k][0] for k in ("angle", "ssm", "prev_k", "prev_v"))
        outputs = []
        for j in range(t):
            next_angle = angle + inc[j, :, None, :]
            cos, sin = next_angle.cos(), next_angle.sin()
            k, q = rotate(b[j], cos, sin), rotate(c[j], cos, sin)
            v = x[j, :, None, :]
            xv = v * self.in_proj_mimo_x
            gamma = (trap[j] * dt[j]).unsqueeze(-1)
            complement = trap[j].neg() + 1 if self.gpu else 1 - trap[j]
            beta = (complement * dt[j] * decay[j]).unsqueeze(-1)
            next_ssm = (ssm * decay[j].unsqueeze(-1)
                        + (xv * gamma).transpose(1, 2) @ k
                        + (prev_v * self.in_proj_mimo_x * beta).transpose(1, 2) @ prev_k)
            o = q @ next_ssm.transpose(1, 2) + xv * self.D[:, None, None]
            outputs.append((o * F.silu(z[j, :, None, :] * self.in_proj_mimo_z) * self.out_proj_mimo).sum(1))
            if t == 1:
                angle, ssm, prev_k, prev_v = next_angle, next_ssm, k, v
            else:
                angle, ssm, prev_k, prev_v = (torch.where(valid[j], new, old) for new, old in
                    ((next_angle, angle), (next_ssm, ssm), (k, prev_k), (v, prev_v)))
        return torch.stack(outputs).reshape(t, h*p), dict(angle=angle[None], ssm=ssm[None],
                                                         prev_k=prev_k[None], prev_v=prev_v[None])


def bf16_round(x, gpu):
    # The source explicitly rounds attention Q/K/V and its weighted sum to
    # bfloat16 even in float32 inference. Keep the runtime tensors float32.
    exponent = torch.floor(torch.log2(x.abs().clamp_min(2.0**-100)))
    if gpu:
        # log2(max_float32) can round to 128. All 229 powers are exact in float32.
        # The old inf / inf produces NaN. Keep nonfinite padded activations
        # from supplying an out-of-range index to GATHER.
        powers = torch.tensor([2.0**(e-7) for e in range(-100, 129)] + [math.nan], device=x.device)
        index = (exponent.clamp_max(129).int() + 100).clamp(0, 229)
        unit = tfl_gather(powers, index.flatten(), 0).reshape_as(x)
    else:
        unit = torch.pow(2.0, exponent - 7)
    return torch.round(x / unit) * unit


class Attention(nn.Module):
    def __init__(self, c, gpu):
        super().__init__()
        self.gpu = gpu
        width = c["hidden_size"]
        self.h, self.s, self.d, self.r = (c[k] for k in ("num_attention_heads", "num_signal_heads_diff",
                                                         "head_dim", "tpa_rank"))
        self.kv = self.h - self.s
        self.softcap, self.window = c["softcap_attn"], c["slw_wsize"]
        self.c_q = linear(width, self.h * self.d)
        for name in ("k", "v"):
            setattr(self, "W_A_" + name, linear(width, self.kv * self.r))
            setattr(self, "W_B_" + name, linear(width, self.r * self.d))
            setattr(self, "shift_proj_" + name, linear(width, self.kv))
        self.q_norm, self.k_norm = (Norm(self.d, c["norm_epsilon"]) for _ in range(2))
        self.softmax_scaler = nn.Parameter(torch.empty(self.h))
        self.lambda_proj = linear(width, self.kv)

    def shapes(self, cache):
        kv = (1, self.kv, cache, self.d)
        prev = (1, self.kv, 1, self.d)
        return dict(k=kv, v=kv, raw_k=prev, raw_v=prev)

    def project(self, x, a, b, shift, prev, pos, last):
        t = x.shape[0]
        raw = a(x).reshape(t, self.kv, self.r) @ b(x).reshape(t, self.r, self.d) / self.r
        before = torch.cat((prev[0].transpose(0, 1), raw[:-1]), 0)
        alpha = shift(x).sigmoid().unsqueeze(-1) * (pos != 0)[:, None, None]
        selected = tfl_gather(raw, last, 0) if self.gpu else raw.index_select(0, last)
        complement = alpha.neg() + 1 if self.gpu else 1 - alpha
        return alpha * before + complement * raw, selected.transpose(0, 1)[None]

    def forward(self, x, state, pos, mask, last):
        t, d = x.shape[0], self.d
        k, prev_k = self.project(x, self.W_A_k, self.W_B_k, self.shift_proj_k, state["raw_k"], pos, last)
        v, prev_v = self.project(x, self.W_A_v, self.W_B_v, self.shift_proj_v, state["raw_v"], pos, last)
        q = self.q_norm(self.c_q(x).reshape(t, self.h, d))
        scale = (pos.float() + 1).clamp_max(self.window).log()[:, None] * self.softmax_scaler
        q = bf16_round(q * scale[..., None], self.gpu).transpose(0, 1)
        zero = torch.zeros_like(pos[0])
        start = [zero, zero, pos[0], zero]
        k = dynamic_update_slice(state["k"], bf16_round(self.k_norm(k), self.gpu).transpose(0, 1)[None], start)
        v = dynamic_update_slice(state["v"], bf16_round(v, self.gpu).transpose(0, 1)[None], start)
        q = q.reshape(self.kv, -1, d)
        scores = (q @ k[0].transpose(1, 2)).reshape(self.h, t, -1) / d
        scores = (scores / self.softcap).tanh() * self.softcap
        prob = (scores + mask[0]).softmax(-1).reshape(self.kv, q.shape[1], -1)
        heads = bf16_round(prob @ v[0], self.gpu).reshape(self.h, t, d).transpose(0, 1).reshape(t, self.kv, -1, d)
        diff = heads[:, :, :-1] - self.lambda_proj(x).sigmoid()[:, :, None, None] * heads[:, :, -1:]
        return diff.reshape(t, -1), dict(k=k, v=v, raw_k=prev_k, raw_v=prev_v)


class Block(nn.Module):
    def __init__(self, c, i, kind, quantized, gpu):
        super().__init__()
        d = c["hidden_size"]
        self.attention = kind == "V"
        self.mixer = Attention(c, gpu) if self.attention else Mamba(c, gpu)
        width = c["num_signal_heads_diff"] * c["head_dim"] if self.attention else 2*d
        if self.attention:
            self.gate_proj = linear(d, width)
        self.mixer_proj = linear(width, d)
        self.geodesic_mixer, self.geodesic_mlp = Geodesic(i, gpu), Geodesic(i, gpu)
        self.mlp = MoE(c, quantized, gpu)


def valid_positions(input_pos, gpu):
    offsets = torch.arange(input_pos.shape[0], device=input_pos.device, dtype=input_pos.dtype if gpu else None)
    valid = input_pos == input_pos[0] + offsets
    if gpu:
        # aten.sum promotes integer operands to INT64 during lowering.
        last = valid[:1].int() - 1
        for j in range(1, input_pos.shape[0]):
            last = last + valid[j:j + 1].int()
    else:
        last = valid.int().sum().reshape(1).int() - 1
    return valid, last


class Olala(nn.Module):
    def __init__(self, cfg, quantized, gpu=False):
        super().__init__()
        self.gpu = gpu
        self.model = nn.Module()
        self.model.embedding = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.model.layers = nn.ModuleList(
            Block(cfg, i, k, quantized, gpu) for i, k in enumerate(cfg["layers_config"])
        )
        self.lm_head = linear(cfg["hidden_size"], cfg["vocab_size"])

    def state_shapes(self, cache):
        return {f"{k}_{i}": shape for i, layer in enumerate(self.model.layers)
                for k, shape in layer.mixer.shapes(cache).items()}

    def run(self, tokens, input_pos, mask, kv_cache, logits):
        x = F.normalize(self.model.embedding(tokens)[0], dim=-1)
        valid, last = valid_positions(input_pos, self.gpu)
        # LiteRT-LM restarts positions on a new session but reuses the state
        # buffers. Drop the recurrent state of the previous session there.
        # Attention already ignores its previous raw key and value at position zero.
        fresh = (input_pos[0] == torch.zeros_like(input_pos[0])).float()

        states = {}
        for i, layer in enumerate(self.model.layers):
            state = {k: kv_cache[f"{k}_{i}"] for k in layer.mixer.shapes(mask.shape[-1])}
            if layer.attention:
                y, new = layer.mixer(x, state, input_pos, mask, last)
                y = y * F.silu(layer.gate_proj(x) + 1.15)
            else:
                state = {k: v - v * fresh for k, v in state.items()}
                y, new = layer.mixer(x, state, valid)
            states.update({f"{k}_{i}": v for k, v in new.items()})
            x = layer.geodesic_mixer(x, layer.mixer_proj(y))
            x = layer.geodesic_mlp(x, layer.mlp(x))
        result = {"kv_cache": states}
        if logits:
            result["logits"] = self.lm_head(x)[None]
        return result


def load(snapshot, quantize_experts, gpu=False, layers=None):
    snapshot = Path(snapshot)
    cfg = json.loads((snapshot / "config.json").read_text())
    if layers is not None:
        if not 1 <= layers <= len(cfg["layers_config"]):
            raise ValueError("layers must select a nonempty prefix of layers_config")
        cfg["layers_config"] = cfg["layers_config"][:layers]
    with torch.device("meta"):
        model = Olala(cfg, quantize_experts, gpu)
    weights = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                if layers is not None and k.startswith("model.layers.") and int(k.split(".")[2]) >= layers:
                    continue
                if k in weights:
                    raise ValueError(f"duplicate tensor {k}")
                w = f.get_tensor(k).float()
                is_bank = k.endswith(("mlp.experts.experts.weight", "mlp.experts.output_experts.weight"))
                if gpu and is_bank:
                    # Share one table across signatures. Reshaping a constant in forward
                    # makes the converter materialize a separate table for each signature.
                    w = w.flatten(0, 1)
                elif quantize_experts and is_bank:
                    scale = (w.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30)
                    w = (w / scale).round().clamp(-127, 127).to(torch.int8)
                    weights[k.removesuffix("weight") + "scale"] = scale
                weights[k] = w
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)


class Signature(nn.Module):
    def __init__(self, model, logits):
        super().__init__()
        self.model, self.logits = model, logits

    def forward(self, tokens, input_pos, mask, kv_cache):
        return self.model.run(tokens, input_pos, mask, kv_cache, self.logits)


def inputs(model, length, cache):
    return dict(tokens=torch.zeros((1, length), dtype=torch.int32), input_pos=torch.arange(length, dtype=torch.int32),
                mask=torch.zeros(1, 1, length, cache),
                kv_cache={k: torch.zeros(s) for k, s in model.state_shapes(cache).items()})

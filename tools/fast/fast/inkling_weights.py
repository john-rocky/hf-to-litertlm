"""Names in the author's checkpoint. Only small constants are read ahead."""
import numpy as np

from .condition import Row
from .errors import Refused
from .inkling import KIND, NOTE
from .inkling_experts import banks, take
from .read_hf import NUMBERS, Original, read_tensors, weight_at

CONTROLLERS = {f"{part}_{role}" for part in ("q", "k", "v", "mlp") for role in ("down", "forget", "gain")}


def precision(name):
    """Fixed storage for projections whose small differences can change later visits."""
    if name.endswith(".expert_router"):
        return 32
    if name.rpartition(".")[2] in CONTROLLERS:
        return 8


def layout(c):
    """The small constants and the matrices to round, before any changes of axes."""
    h, d, r, a = c.hidden, c.head_dim, c.relative, c.heads
    q, k, n = d * a, d * c.kv_heads, c.mixture.experts
    pairs = (2 * (c.end - c.first), h)
    small = dict(embed_norm=("embed_norm.weight", (h,)), norm=("norm.weight", (h,)),
                 output_query=("attn_res.output_query", (h,)),
                 messages=("middle_cycle_cross_pass_queries", pairs),
                 kv_messages=("middle_cycle_cross_pass_kv_queries", pairs))
    matrices = dict(embed=("embed.weight", (c.vocab, h)), head=("unembed.weight", (c.vocab, h)))
    for i in range(c.layers):
        local = i in c.window_layers
        p = f"layers.{i}."
        layer = dict(q=("attn.wq_du.weight", (q, h)), k=("attn.wk_dv.weight", (k, h)), v=("attn.wv_dv.weight", (k, h)),
                     o=("attn.wo_ud.weight", (h, q)), rel=("attn.wr_du.weight", (a*r, h)),
                     sink=("attn.attn_sink_proj.weight", (a, h)), gate_attn=("attn.gate_attn.weight", (q, h)),
                     expert_router=("mlp.gate.weight", (n, h)))
        rows = dict(q_scale=("attn.q_l2_clip.scale", (a, d)), rel_scale=("attn.rel_l2_clip.scale", (a, r)),
                    profile=("attn.rel_logits_proj.proj", (r, c.window if local else c.extent)),
                    attn_filter=("attn_sconv.weight", (h, 1, 4)), mlp_filter=("mlp_sconv.weight", (h, 1, 4)),
                    post_norm=("mlp_norm.weight", (h,)), expert_bias=("mlp.gate.bias", (n,)))
        if local:
            rows["in_norm"] = "attn_norm.weight", (h,)
        else:
            for x in "qkv":
                rows[x + "_norm"] = x + "_input_norm.weight", (h,)
        for x in "kv":
            conv = f"attn.{x}_sconv."
            if local:
                rows[x + "_filter"] = conv + "weight", (k, 1, 4)
            else:
                rows[x + "_static"] = conv + "static_w", (4, k)
                layer[x + "_dynamic"] = conv + "weight_proj", (4 * c.kv_heads, h)
        if c.first <= i < c.end:
            for x in ("q", "k", "v", "mlp"):
                gate = "controllers." + ("attn" if x == "q" else x) + "."
                for role in ("down", "forget", "gain"):
                    shape = (c.rank, 2*h) if role == "down" else (h, c.rank)
                    layer[x + "_" + role] = gate + role + "_weight", shape
        matrices.update({f"{i}.{key}": (p + name, size) for key, (name, size) in layer.items()})
        small.update({f"{i}.{key}": (p + name, size) for key, (name, size) in rows.items()})
        if i:
            small[f"{i}.attn_query"] = f"attn_res.attn_queries.{i-1}", (h,) if local else (3, h)
        small[f"{i}.mlp_query"] = f"attn_res.mlp_queries.{i}", (h,)
    return small, matrices


def shapes(c):
    small, matrices = layout(c)
    sizes = {key: shape for key, (_, shape) in (small | matrices).items() if key not in ("messages", "kv_messages")}
    sizes.update(head=(c.output, c.hidden), messages=(4 * (c.end - c.first), c.hidden))
    for i in range(c.layers):
        for part in ("gate", "up", "down"):
            shape = (c.hidden, c.ffn) if part == "down" else (c.ffn, c.hidden)
            sizes[f"{i}.expert_{part}"] = c.mixture.experts, *shape
    return sizes


def read(folder, c, whole, outer):
    raw = read_tensors(folder, keep_rotary=True)
    prefix = "model.llm." if whole else ""
    tensors = {key.removeprefix(prefix): v for key, v in raw.items() if not whole or not key.startswith(whole.others)}
    if whole and any(not name.startswith((prefix, *whole.others)) for name in raw):
        raise Refused(f"Unknown Inkling tensor {next(k for k in raw if not k.startswith((prefix, *whole.others)))}.")
    return prepare(folder, c, tensors, outer.get("quantization_config") is not None)


def prepare(folder, c, tensors, quantized):
    small, matrices = layout(c)
    weights, constants = {}, {}
    for key, (name, shape) in matrices.items():
        wanted = (c.output, c.hidden) if key == "head" else shape
        weights[key] = weight_at(name, take(tensors, name, shape, NUMBERS), 0, shape, wanted, 1.)
    for key, (name, shape) in small.items():
        entry = take(tensors, name, shape, NUMBERS)
        flat = (1, int(np.prod(shape)))
        x = weight_at(name, entry, 0, shape, flat, 1.).rows(0, 1).reshape(shape)
        if key.endswith("_filter"):
            x = x[:, 0, :].T  # static convolution, oldest token first
        constants[key] = x
    # The dynamic filters keep lag zero first. Cross-pass queries are in layer order.
    pair = (c.end - c.first, 2, c.hidden)
    q, kv = (constants[k].reshape(pair) for k in ("messages", "kv_messages"))
    constants["messages"] = np.concatenate((q[:, :1], kv, q[:, 1:]), axis=1)
    del constants["kv_messages"]
    for i in range(c.layers):
        p = f"layers.{i}.mlp.experts."
        for source, roles, width, rows in (("w13", ("gate", "up"), c.hidden, 2*c.ffn), ("w2", ("down",), c.ffn, c.hidden)):
            found = banks(tensors, p + source + "_weight", (c.mixture.experts, rows, width), roles, quantized)
            weights.update({f"{i}.expert_{role}": w for role, w in found.items()})
    if tensors:
        raise Refused(f"Unknown Inkling tensor {min(tensors)}.")
    return Original(KIND, c, weights, {k: Row(x) for k, x in constants.items()}, [NOTE], folder)

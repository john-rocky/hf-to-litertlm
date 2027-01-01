"""Qwen3 Next stores the delta projections in groups of key heads."""
import numpy as np

from . import hf_experts
from .errors import Refused
from .gated_delta import KEY_WIDTH
from .hf_rotation import check_number, rope_settings
from .mixtures import read

KIND = "qwen3_next"
DEFAULTS = dict(
    vocab_size=151936, hidden_size=2048, intermediate_size=5632, num_hidden_layers=48, num_attention_heads=16,
    num_key_value_heads=2, max_position_embeddings=32768, rms_norm_eps=1e-6, head_dim=256,
    linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
    linear_num_key_heads=16, linear_num_value_heads=32, moe_intermediate_size=512,
    shared_expert_intermediate_size=512, num_experts_per_tok=10, num_experts=512, norm_topk_prob=True,
)


def settings(c):
    c = DEFAULTS | c
    for key in DEFAULTS:
        if key not in ("num_experts", "rms_norm_eps", "norm_topk_prob"):
            hf_experts.integer(c, key)
    hf_experts.integer(c, "num_experts", 0)
    hf_experts.boolean(c, "norm_topk_prob")
    if "sliding_attention" in (c.get("layer_types") or ()):
        raise Refused("Use linear_attention or full_attention in layer_types for Qwen3 Next.")
    for group in (c, rope_settings(c)):
        if group.get("partial_rotary_factor") not in (None, .25):
            raise Refused("Use partial_rotary_factor 0.25 for Qwen3 Next.")
        if group.get("rope_theta") is not None:
            check_number("rope_theta", group["rope_theta"])
    return c


def experts(c):
    layers = hf_experts.schedule(c, c["num_hidden_layers"], c["num_experts"])
    if not layers:
        return {}
    return dict(expert_layers=layers, shared_layers=layers, gated_shared=layers,
                shared_width=c["shared_expert_intermediate_size"], mixture=read(c))


def projection(i, role, sizes):
    """The graph reads all queries, then all keys, then all values. The filter already has that order."""
    wide, hidden = sizes[f"{i}.z"]
    keys = (sizes[f"{i}.channels"][0] - wide) // (2 * KEY_WIDTH)
    if role in ("a", "b"):
        heads = sizes[f"{i}.b"][0]
        run = heads // keys
        return f"model.layers.{i}.linear_attn.in_proj_ba.weight", run if role == "a" else 0, (2 * heads, hidden), run
    value = wide // keys
    group = 2 * (KEY_WIDTH + value)
    if role == "channels":
        parts = [(0, KEY_WIDTH), (KEY_WIDTH, KEY_WIDTH), (2 * KEY_WIDTH, value)]
    else:
        parts = [(group - value, value)]
    runs = tuple((k * group + start, length) for start, length in parts for k in range(keys))
    return f"model.layers.{i}.linear_attn.in_proj_qkvz.weight", 0, (keys * group, hidden), runs


def rows(weight, start, count):
    """Read only the intersections of the requested rows with the runs on disk."""
    pieces = []
    for offset, length in weight.run:
        if start < length:
            n = min(count, length - start)
            pieces.append(weight.read(offset + start, n))
            count -= n
            if not count:
                break
        start = max(0, start - length)
    return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

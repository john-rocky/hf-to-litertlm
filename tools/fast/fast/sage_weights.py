"""Names, row ranges and gains in modeling_sage_ncp.py."""
import math

import numpy as np

from .errors import Refused
from .sage import KIND, STAGES


def layout(c):
    """Graph name, checkpoint name, shape, treatment and first row."""
    h, d, a, r = c.hidden, c.head_dim, c.heads, c.turned
    k, v = c.linear_keys * c.key_width, c.linear_heads * c.linear_value
    yield "embed", "model.embed_tokens.weight", (c.vocab, h), "matrix", 0
    yield "head", "lm_head.weight", (c.vocab, h), "matrix", 0
    for part in ("encoder", "repeated"):
        yield part + "_fusion", f"model.fusion_{part}_norm.weight", (h,), "row", 0
    yield "fusion_alpha", "model.fusion_alpha", (), "row", 0
    for j in range(c.books):  # 1729-1744
        yield f"prediction_{j}", f"model.prediction_heads.{j}.weight", (c.entries, h), "matrix", 0
        yield f"bias_{j}", f"model.prediction_heads.{j}.bias", (c.entries,), "row", 0
        yield f"book_{j}", f"model.codebooks.{j}", (c.entries, h // c.books), "keep", 0
    i = 0
    for stage, depth in zip(STAGES, c.depths):
        root = f"model.{stage}."
        yield stage + "_norm", root + "final_norm.weight", (h,), "zero", 0
        for j in range(depth):
            p, layer = f"{i}.", root + f"layers.{j}."
            for name in ("input_norm", "post_norm", "self_attn_output_norm", "mlp_output_norm"):
                yield p + name, layer + name + ".weight", (h,), "zero", 0
            yield p + "fc1", layer + "fc1.weight", (2*c.ffn, h), "matrix", 0
            yield p + "down", layer + "fc2.weight", (h, c.ffn), "matrix", 0
            att = layer + "attention."
            if i in c.conv_layers:  # 787-835
                at = 0
                for role, rows in zip("qkvzba", (k, k, v, v, c.linear_heads, c.linear_heads)):
                    yield p + role, att + "in_proj.weight", (rows, h), "split", at
                    at += rows
                yield p + "filter", att + "conv1d.weight", (c.channels, 1, 4), "filter", 0
                yield p + "a_log", att + "A_log", (c.linear_heads,), "row", 0
                yield p + "a_bias", att + "dt_bias", (c.linear_heads,), "row", 0
                yield p + "out_norm", att + "out_norm.weight", (c.linear_value,), "zero", 0
            else:  # 992-1032
                for key, shape in dict(q_down=(c.q_rank, h), q_up=(a*d, c.q_rank), kv_down=(c.kv_rank+r, h),
                                       kv_up=(a*(2*d-r), c.kv_rank)).items():
                    yield p + key, att + key + ".weight", shape, "matrix", 0
                for key, rank in (("q", c.q_rank), ("kv", c.kv_rank)):
                    yield p + key + "_norm", att + key + "_norm.weight", (rank,), "zero", 0
                for key in "qk":
                    for part, width in (("content", d-r), ("pos", r)):
                        name = f"{key}_{part}_norm"
                        yield p + name, att + name + ".weight", (width,), "row", 0
            yield p + "o", att + "out_proj.weight", (h, v if i in c.conv_layers else a*d), "matrix", 0
            bank_sizes = () if stage == "encoder" else c.banks[:1] if stage == "predictor" else c.banks
            yield from route(p + "self_", f"model.mudd.routes.{stage}.{j}.", h, 2+j//4, 1 if j == depth-1 else 4)
            for b, n in enumerate(bank_sizes):
                yield from route(p + f"cross{b}_", root + f"cross_route_groups.{b}.{j}.", h, n, 4, True)
            if stage == "decoder":
                prefix = root + f"concept_routes.{j}."
                yield p + "concept_norm", prefix + "norm.weight", (h,), "zero", 0
                yield p + "diag", prefix + "final_diag", (h,), "row", 0
            i += 1


def route(p, prefix, h, count, roles, cross=False):
    # 1329-1346, 1383-1392. The small second product can have as few as two columns.
    width = count * roles
    for key in ("router_norm", "source_norm"):
        yield p + key, prefix + key + ("_weight" if cross else ".weight"), (h,), "zero", 0
    yield p + "post", prefix + ("post_norm_weight" if cross else "post_norm"), (roles, h), "zero", 0
    yield p + "static", prefix + ("static_logits" if cross else "static_weight"), (roles, count), "row", 0
    yield p + "first", prefix + "router_w1.weight", (width, h), "keep", 0
    yield p + "second", prefix + "router_w2.weight", (width, width), "keep", 0
    if cross:
        yield p + "gate", prefix + "gate_param", (4,), "row", 0


def shapes(c):
    return {key: shape if how in ("matrix", "split", "keep") else (math.prod(shape),)
            for key, _, shape, how, _ in layout(c)}


def read(folder, c):
    from .condition import Row
    from .inkling_experts import take
    from .quantize import Kept
    from .read_hf import NUMBERS, Original, Vector, Weight, read_tensors, weight_at

    tensors = read_tensors(folder, keep_rotary=True)
    matrices, vectors = {}, {}
    training = "model.concept_vq_pred_norm.weight"  # 1750-1753
    if training in tensors:
        take(tensors, training, (c.hidden,), NUMBERS)
    for key, name, shape, how, at in layout(c):
        if how == "split":
            whole = c.channels + c.linear_heads * (c.linear_value + 2), c.hidden
            if at == 0:
                joined = take(tensors, name, whole, NUMBERS)
            matrices[key] = weight_at(name, joined, at, whole, shape, 1.)
            continue
        entry = take(tensors, name, shape, NUMBERS)
        if how in ("matrix", "keep"):
            weight = weight_at(name, entry, 0, shape, shape, 1.)
            if how == "matrix":
                matrices[key] = weight
            else:
                vectors[key] = Kept(weight)
        else:
            flat = (c.channels, 4) if how == "filter" else (math.prod(shape),)
            weight = Weight(entry[0], name, entry[1], flat, entry[3])
            if key.endswith("_gate"):  # 1465
                vectors[key] = Row(np.tanh(np.frombuffer(Vector(weight).codes(0, 1), "<f4")))
            else:
                vectors[key] = Vector(weight, float(how == "zero"))
    if tensors:
        raise Refused(f"Unknown Sage-NCP tensor {min(tensors)}.")
    return Original(KIND, c, matrices, vectors, [], folder)

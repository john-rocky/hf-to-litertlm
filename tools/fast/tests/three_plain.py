"""Recompute the complete prefix from the library equations and the author's arrays."""
import numpy as np


def softmax(x):
    p = np.exp(x - x.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def norm(x, gain, eps):
    return x * gain / np.sqrt((x*x).mean(-1, keepdims=True) + eps)


def attention(x, c, w, angles):
    heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
    d = angles.shape[-1] * 2

    def projected(name, count):
        prefix = "self_attn." + name
        y = x @ w[prefix + "_proj.weight"].T
        if c.get("attention_bias"):
            y += w[prefix + "_proj.bias"]
        y = y.reshape(len(x), count, d)
        if name != "v":
            if "num_experts" in c:
                y = norm(y, w[prefix + "_norm.weight"], c["rms_norm_eps"])
            adjacent = "moe_k" in c
            a, b = (y[:, :, ::2], y[:, :, 1::2]) if adjacent else np.split(y, 2, -1)
            rotated = (a + 1j*b) * np.exp(1j*angles[:, None, :])
            if adjacent:
                y = np.stack((rotated.real, rotated.imag), -1).reshape(y.shape)
            else:
                y = np.concatenate((rotated.real, rotated.imag), -1)
        return y.repeat(heads // count, 1).swapaxes(0, 1)

    scores = projected("q", heads) @ projected("k", kv).transpose(0, 2, 1) / np.sqrt(d)
    scores[:, ~np.tri(len(x), dtype=bool)] = -np.inf
    result = softmax(scores) @ projected("v", kv)
    return result.swapaxes(0, 1).reshape(len(x), -1) @ w["self_attn.o_proj.weight"].T


def feed(x, w, prefix):
    gate, up = (x @ w[prefix + part + "_proj.weight"].T for part in ("gate", "up"))
    return (gate / (1 + np.exp(-gate)) * up) @ w[prefix + "down_proj.weight"].T


def experts(x, c, w):
    p = softmax(x @ w["mlp.gate.weight"].T)
    rank = p + w.get("mlp.moe_statics.e_score_correction_bias", 0)
    k = c.get("moe_k", c.get("num_experts_per_tok"))
    ids = np.argsort(-rank, kind="stable")[:, :k]
    weights = np.take_along_axis(p, ids, axis=1)
    weights /= np.maximum(weights.sum(-1, keepdims=True), c.get("moe_norm_min", 1e-12))
    result = np.zeros_like(x)
    base = "mlp.experts."
    for i in np.unique(ids):
        rows, slots = np.where(ids == i)
        if base + "down_proj" in w:
            if base + "gate_up_proj" in w:
                gate, up = np.hsplit(x[rows] @ w[base + "gate_up_proj"][i], 2)
            else:
                gate, up = (x[rows] @ w[base + part + "_proj"][i] for part in ("gate", "up"))
            y = (gate / (1 + np.exp(-gate)) * up) @ w[base + "down_proj"][i]
        else:
            y = feed(x[rows], w, base + str(i) + ".")
        result[rows] += y * weights[rows, slots, None]
    if c.get("moe_num_shared_experts"):
        result += feed(x, w, "mlp.shared_experts.")
    return result


def logits(c, weights, tokens, picture=None):
    """A two by two picture at the start occupies four tokens but only two time positions."""
    base = "model.language_model." if "num_experts" in c else "model."
    table = weights[base + "embed_tokens.weight"]
    h = table[tokens].astype("f8")
    d = c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
    positions = np.broadcast_to(np.arange(len(tokens))[:, None], (len(tokens), d//2)).copy()
    if picture is not None:
        vectors, *extras = np.hsplit(picture, 4)
        h[:4] = vectors
        positions[4:] -= 2
        positions[:4] = 0
        for dim, count in enumerate(c["rope_scaling"]["mrope_section"][1:], 1):
            positions[:4, dim:3*count:3] = np.indices((2, 2))[dim-1].reshape(-1, 1)
    angles = positions * c["rope_theta"] ** (-np.arange(0, d, 2) / d)
    eps = c["rms_norm_eps"]
    for i in range(c["num_hidden_layers"]):
        p = base + f"layers.{i}."
        w = {k[len(p):]: v.astype("f8") for k, v in weights.items() if k.startswith(p)}
        h += attention(norm(h, w["input_layernorm.weight"], eps), c, w, angles)
        x = norm(h, w["post_attention_layernorm.weight"], eps)
        if "moe_k" in c:
            end = c.get("moe_layer_end_index", -1)
            routed = c["moe_layer_start_index"] <= i and (end == -1 or i <= end) and (i+1) % c["moe_layer_interval"] == 0
        else:
            routed = c.get("num_experts", 0) and i not in c["mlp_only_layers"] and (i+1) % c["decoder_sparse_step"] == 0
        h += experts(x, c, w) if routed else feed(x, w, "mlp.")
        if picture is not None and i < len(extras):
            h[:4] += extras[i]
    head = table if c.get("tie_word_embeddings") else weights["lm_head.weight"]
    return norm(h, weights[base + "norm.weight"], eps) @ head.T

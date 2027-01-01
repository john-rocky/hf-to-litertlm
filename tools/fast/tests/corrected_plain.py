"""Full causal attention and individual expert calls, directly from checkpoint arrays."""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rotate(x, c):
    width = c.get("rotary_dim") or int(c["head_dim"] * c["partial_rotary_factor"])
    frequencies = c["rope_theta"] ** (-np.arange(0, width, 2) / width)
    gain = 1.
    if rope := c.get("rope_scaling"):
        length = rope["original_max_position_embeddings"]
        factor = rope["factor"]
        # Interpolate between full and stretched periods by pair index.
        def pair(cycles):
            return width / 2 * np.log(length / (2*np.pi*cycles)) / np.log(c["rope_theta"])
        lo, hi = max(0, np.floor(pair(32))), min(width-1, np.ceil(pair(1)))
        ratio = np.clip((np.arange(width // 2) - lo) / (hi - lo), 0, 1)
        frequencies *= 1 - ratio + ratio / factor
        gain = 1 + .1 * np.log(factor)
    phase = np.arange(len(x))[:, None, None] * frequencies
    co, si = gain * np.cos(phase), gain * np.sin(phase)
    a, b = np.split(x[..., :width], 2, axis=-1)
    return np.concatenate((a * co - b * si, b * co + a * si, x[..., width:]), axis=-1)


def logits(c, weights, tokens):
    mini = c["model_type"] == "minimax_m2"
    w = {k: v.astype('f8') for k, v in weights.items()}

    def norm(x, key):
        return x * w[key + ".weight"] / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + c["rms_norm_eps"])

    def feed(x, key):
        if mini:
            gate = x @ w[key + "w1.weight"].T
            up = x @ w[key + "w3.weight"].T
            return (gate * sigmoid(gate) * up) @ w[key + "w2.weight"].T
        gate = x @ w[key + "gate_proj.weight"].T
        up = x @ w[key + "up_proj.weight"].T
        return (gate * sigmoid(gate) * up) @ w[key + "down_proj.weight"].T

    x = w["model.embed_tokens.weight"][tokens]
    positions = np.arange(len(x))
    d = c["head_dim"]
    repeats = c["num_attention_heads"] // c["num_key_value_heads"]
    for i in range(c["num_hidden_layers"]):
        layer = f"model.layers.{i}."
        z = norm(x, layer + "input_layernorm")

        def project(part):
            name = layer + "self_attn." + part
            y = z @ w[name + "_proj.weight"].T
            if c["attention_bias"]:
                y += w[name + "_proj.bias"]
            if mini and part != "v":
                y = norm(y, name + "_norm")
            y = y.reshape(len(x), -1, d)
            if part != "v":
                if not mini and c["use_qk_norm"]:
                    y = norm(y, name + "_norm")
                y = rotate(y, c)
            return y if part == "q" else np.repeat(y, repeats, axis=1)

        q, k, v = map(project, "qkv")
        scores = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(d)
        mask = positions[:, None] < positions
        if c.get("use_sliding_window") and i >= c["max_window_layers"]:
            mask |= positions[:, None] - positions >= c["sliding_window"]
        scores[:, mask] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        a = np.einsum("hij,jhd->ihd", prob, v).reshape(len(x), -1)
        x += a @ w[layer + "self_attn.o_proj.weight"].T
        z = norm(x, layer + "post_attention_layernorm")
        base = layer + ("block_sparse_moe." if mini else "mlp.")
        if i < c.get("first_k_dense_replace", 0):
            x += feed(z, base)
            continue
        if not mini:
            x += feed(z, base + "shared_experts.")
        scores = sigmoid(z @ w[base + "gate.weight"].T)
        ranks = scores + w[base + ("e_score_correction_bias" if mini else "gate.e_score_correction_bias")]
        for t, row in enumerate(z):
            ids = np.argsort(-ranks[t])[:c["num_experts_per_tok"]]
            shares = scores[t, ids]
            shares *= c.get("routed_scaling_factor", 1) / (shares.sum() if c["norm_topk_prob"] else 1)
            for e, share in zip(ids, shares):
                x[t] += share * feed(row, base + f"experts.{e}.")
    return norm(x, "model.norm") @ w["lm_head.weight"].T

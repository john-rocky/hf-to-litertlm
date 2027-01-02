"""Dense causal attention in the original head dimensions. Uses only NumPy."""
import numpy as np


def softmax(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def angles(c, t):
    cfg = c.get("rope_parameters") or c.get("rope_scaling") or {}
    width = c["qk_rope_head_dim"]
    theta = cfg.get("rope_theta", c.get("rope_theta"))
    indices = np.arange(width // 2)
    freq = theta ** (-2 * indices / width)
    scale = 1 / np.sqrt(width + c["qk_nope_head_dim"])
    gain = 1
    if cfg.get("rope_type", cfg.get("type")) == "yarn":
        length = cfg["original_max_position_embeddings"]
        ratio = cfg["factor"]

        def edge(b):
            return width / 2 * np.log(length / (b * 2 * np.pi)) / np.log(theta)

        lo = max(np.floor(edge(cfg.get("beta_fast", 32))), 0)
        hi = min(np.ceil(edge(cfg.get("beta_slow", 1))), width - 1)
        ramp = np.clip((indices - lo) / max(.001, hi - lo), 0, 1)
        freq *= 1 + ramp * (1 / ratio - 1)
        bump = .1 * np.log(ratio)
        all_dim = 1 + bump * cfg.get("mscale_all_dim", 0)
        scale *= all_dim ** 2
        gain = (1 + bump * cfg.get("mscale", 1)) / all_dim
    return (gain * np.exp(1j * np.outer(np.arange(t), freq))).astype("complex64"), np.float32(scale)


def logits(c, w, tokens):
    n, p, r = c["num_attention_heads"], c["qk_nope_head_dim"], c["qk_rope_head_dim"]
    wave, scale = angles(c, len(tokens))

    def rotate(x):
        a, b = (x[..., ::2], x[..., 1::2]) if c.get("rope_interleave", True) else np.split(x, 2, axis=-1)
        z = (a + 1j * b) * wave
        return np.concatenate([z.real, z.imag], axis=-1)

    def norm(x, name, eps=c["rms_norm_eps"]):
        return x * (1 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)) * w[name + ".weight"]

    h = w["model.embed_tokens.weight"][tokens]
    for layer in range(c["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        a = prefix + "self_attn."
        x = norm(h, prefix + "input_layernorm")
        if c.get("q_lora_rank"):
            q = norm(x @ w[a + "q_a_proj.weight"].T, a + "q_a_layernorm", 1e-6) @ w[a + "q_b_proj.weight"].T
        else:
            q = x @ w[a + "q_proj.weight"].T
        q = q.reshape(len(h), n, p + r).transpose(1, 0, 2)
        query = np.concatenate([q[..., :p], rotate(q[..., p:])], axis=-1)
        raw = x @ w[a + "kv_a_proj_with_mqa.weight"].T
        expanded = norm(raw[:, :-r], a + "kv_a_layernorm", 1e-6) @ w[a + "kv_b_proj.weight"].T
        expanded = expanded.reshape(len(h), n, -1).transpose(1, 0, 2)
        key = np.concatenate([expanded[..., :p], np.tile(rotate(raw[:, -r:]), (n, 1, 1))], axis=-1)
        scores = query @ key.swapaxes(1, 2) * scale
        share = softmax(np.where(np.tri(len(h), dtype=bool), scores, -np.inf))
        value = share @ expanded[..., p:]
        h = h + value.transpose(1, 0, 2).reshape(len(h), -1) @ w[a + "o_proj.weight"].T
        x = norm(h, prefix + "post_attention_layernorm")
        m = prefix + "mlp."

        def feed(row, part="", expert=None):
            if expert is not None and m + "experts.gate_up_proj" in w:
                gate, up = np.split(w[m + "experts.gate_up_proj"][expert], 2)
                down = w[m + "experts.down_proj"][expert]
            else:
                gate, up, down = (w[m + part + k + "_proj.weight"] for k in ("gate", "up", "down"))
            z = row @ gate.T
            return (z / (1 + np.exp(-z)) * (row @ up.T)) @ down.T

        if layer < c["first_k_dense_replace"] or layer % c.get("moe_layer_freq", 1):
            h += feed(x)
            continue
        scores = x @ w[m + "gate.weight"].T
        if c["model_type"] in ("mistral4", "deepseek_v2"):
            rank = shares = softmax(scores)
        else:
            shares = 1 / (1 + np.exp(-scores))
            rank = shares + w.get(m + "gate.e_score_correction_bias", 0)
        y = np.zeros_like(x) if c["n_shared_experts"] is None else feed(x, "shared_experts.")
        for t, ids in enumerate(np.argsort(-rank)[:, :c["num_experts_per_tok"]]):
            prob = shares[t, ids]
            normalize = len(ids) > 1 and c.get("norm_topk_prob", True)
            if normalize:
                prob = prob / (prob.sum() + 1e-20)
            if c["model_type"] != "deepseek_v2" or not normalize:
                prob = prob * c["routed_scaling_factor"]
            for i, fraction in zip(ids, prob):
                y[t] += fraction * feed(x[t], f"experts.{i}.", i)
        h += y
    return norm(h, "model.norm") @ w["lm_head.weight"].T

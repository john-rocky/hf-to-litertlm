"""Float64 Qwen3 Next from the checkpoint arrays, one recurrent step per token."""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softmax(x):
    y = np.exp(x - x.max(-1, keepdims=True))
    return y / y.sum(-1, keepdims=True)


def scores(settings, tensors, tokens):
    w = {k: v.astype("f8") for k, v in tensors.items()}
    h = w["model.embed_tokens.weight"][tokens]
    n = len(tokens)
    eps = settings["rms_norm_eps"]

    def norm(x, name):
        return x * (1 + w[name + ".weight"]) / np.sqrt((x * x).mean(-1, keepdims=True) + eps)

    def attention(x, p):
        d = settings["head_dim"]
        groups = settings["num_attention_heads"] // settings["num_key_value_heads"]
        width = d // 4
        angles = np.outer(np.arange(n), settings["rope_theta"] ** (-np.arange(0, width, 2) / width))

        def rotate(y):
            a, b, rest = np.split(y, [width // 2, width], axis=-1)
            c, s = np.cos(angles), np.sin(angles)
            return np.concatenate([a * c - b * s, b * c + a * s, rest], axis=-1)

        q, gate = np.split((x @ w[p + "q_proj.weight"].T).reshape(n, -1, 2 * d), 2, axis=-1)
        k, v = [(x @ w[p + name + "_proj.weight"].T).reshape(n, -1, d).transpose(1, 0, 2) for name in "kv"]
        q = rotate(norm(q.transpose(1, 0, 2), p + "q_norm"))
        k = rotate(norm(k, p + "k_norm"))
        weights = q @ k.repeat(groups, 0).swapaxes(1, 2) / np.sqrt(d)
        weights[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
        y = softmax(weights) @ v.repeat(groups, 0)
        return (y.transpose(1, 0, 2) * sigmoid(gate)).reshape(n, -1) @ w[p + "o_proj.weight"].T

    def delta(x, p):
        keys, heads = settings["linear_num_key_heads"], settings["linear_num_value_heads"]
        width, d = settings["linear_value_head_dim"], 128
        packed = (x @ w[p + "in_proj_qkvz.weight"].T).reshape(n, keys, -1)
        q, k, v, z = np.split(packed, [d, 2 * d, 2 * d + width * heads // keys], axis=2)
        b, a = np.split((x @ w[p + "in_proj_ba.weight"].T).reshape(n, keys, -1), 2, axis=-1)
        channels = np.concatenate([y.reshape(n, -1) for y in (q, k, v)], axis=1)
        padded = np.pad(channels, ((3, 0), (0, 0)))
        filt = w[p + "conv1d.weight"][:, 0]
        mixed = silu(np.stack([(padded[i:i+4] * filt.T).sum(0) for i in range(n)]))
        q, k, v = np.split(mixed, [d * keys, 2 * d * keys], axis=1)
        beta = sigmoid(b.reshape(n, heads))
        g = -np.exp(w[p + "A_log"]) * np.logaddexp(0, a.reshape(n, heads) + w[p + "dt_bias"])

        def unit(y):
            y = y.reshape(n, keys, d).repeat(heads // keys, axis=1)
            return y / np.sqrt((y * y).sum(-1, keepdims=True) + 1e-6)

        q, k, v = unit(q) / np.sqrt(d), unit(k), v.reshape(n, heads, width)
        state = np.zeros((heads, d, width))
        out = []
        for i in range(n):
            state *= np.exp(g[i])[:, None, None]
            prediction = (state * k[i, :, :, None]).sum(axis=1)
            change = (v[i] - prediction) * beta[i, :, None]
            state += k[i, :, :, None] * change[:, None, :]
            out.append((state * q[i, :, :, None]).sum(axis=1))
        y = np.stack(out)
        y = w[p + "norm.weight"] * y / np.sqrt((y * y).mean(-1, keepdims=True) + eps)
        return (y * silu(z.reshape(y.shape))).reshape(n, -1) @ w[p + "out_proj.weight"].T

    def mlp(x, p):
        hidden = silu(x @ w[p + "gate_proj.weight"].T) * (x @ w[p + "up_proj.weight"].T)
        return hidden @ w[p + "down_proj.weight"].T

    for layer in range(settings["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        x = norm(h, p + "input_layernorm")
        h += attention(x, p + "self_attn.") if layer % 4 == 3 else delta(x, p + "linear_attn.")
        x = norm(h, p + "post_attention_layernorm")
        p += "mlp."
        if layer in settings.get("mlp_only_layers", []) or (layer + 1) % settings.get("decoder_sparse_step", 1):
            h += mlp(x, p)
            continue
        shared = sigmoid(x @ w[p + "shared_expert_gate.weight"].T) * mlp(x, p + "shared_expert.")
        probabilities = softmax(x @ w[p + "gate.weight"].T)
        ids = np.argsort(-probabilities)[:, :settings["num_experts_per_tok"]]
        shares = np.take_along_axis(probabilities, ids, axis=1)
        if settings.get("norm_topk_prob", True):
            shares /= shares.sum(-1, keepdims=True)
        for expert in range(settings["num_experts"]):
            rows, rank = np.where(ids == expert)
            shared[rows] += shares[rows, rank, None] * mlp(x[rows], p + f"experts.{expert}.")
        h += shared
    return norm(h, "model.norm") @ w["lm_head.weight"].T

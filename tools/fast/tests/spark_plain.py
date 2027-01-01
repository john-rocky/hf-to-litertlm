"""A forward pass on raw Spark tensors. No graph, packed names or cache."""
import numpy as np


def forward(settings, tensors, taps, anchor, head, *, adjacent=False):
    s = settings
    w = {k.removesuffix(".weight"): v.astype("f8") for k, v in tensors.items()}
    width = s["head_dim"]
    heads, groups = s["num_attention_heads"], s["num_key_value_heads"]
    block, stop = s["dspark_block_size"], len(taps)
    start = max(0, stop - s["dspark_sliding_window"])
    base = s["rope_parameters"]["sliding_attention"]["rope_theta"]
    omega = base ** (-2 * np.arange(width // 2, dtype=float) / width)

    def rotate(x, first):
        # A complex number for each pair. The two forms use the same
        # angular speeds but group different channels into pairs.
        a, b = (x[:, ::2], x[:, 1::2]) if adjacent else np.hsplit(x, 2)
        theta = np.outer(np.arange(first, first + len(x)), omega)
        return (a + 1j * b) * np.exp(1j * theta)

    def rms(x, name):
        return w[name] * x / np.sqrt((x * x).mean(axis=1, keepdims=True) + s["rms_norm_eps"])

    selected = np.hsplit(taps[start:], len(s["target_layer_ids"]))
    features = np.hstack([rms(part, f"fc_norm.{j}") for j, part in enumerate(selected)])
    memory = rms(features @ w["fc"].T, "hidden_norm")
    x = w["embed_tokens"][[anchor] + [s["mask_token_id"]] * (block - 1)]
    for i in range(s["num_draft_layers"]):
        layer = f"layers.{i}."
        attn, mlp = layer + "self_attn.", layer + "mlp."
        inputs = rms(x, layer + "input_layernorm")
        # Only the last block queries are used. Context and noise each
        # project through the same fused weights, with different inputs.
        projection = np.vstack([memory, inputs]) @ w[attn + "q_k_v_proj"].T
        parts = np.hsplit(projection, heads + 2 * groups)
        multipliers = 1 / (1 + np.exp(-(inputs @ w[attn + "g_proj"].T)))
        outputs = []
        for h in range(heads):
            kv = h * groups // heads
            q = rotate(parts[h][-block:], stop)
            k = rotate(parts[heads + kv], start)
            logits = (q @ k.conj().T).real / np.sqrt(width)
            probability = np.exp(logits - logits.max(axis=1, keepdims=True))
            probability /= probability.sum(axis=1, keepdims=True)
            values = parts[heads + groups + kv]
            outputs.append((probability @ values) * multipliers[:, h:h+1])
        x = x + np.hstack(outputs) @ w[attn + "out_proj"].T
        inputs = rms(x, layer + "post_attention_layernorm")
        gate = inputs @ w[mlp + "gate_proj"].T
        gelu = gate * .5 * (1 + np.tanh(np.sqrt(2 / np.pi) * gate * (1 + .044715 * gate**2)))
        x += ((inputs @ w[mlp + "up_proj"].T) * gelu) @ w[mlp + "down_proj"].T
    scores = rms(x, "norm") @ head.T
    shifts = w["markov_head.markov_w1"] @ w["markov_head.markov_w2"].T
    path = [anchor]
    for row in scores:
        path.append(int(np.argmax(row + shifts[path[-1]])))
    return scores, path[1:]

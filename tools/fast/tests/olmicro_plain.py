"""The author's forward pass of Olmicro in NumPy, line by line, and small random checkpoints in its layout."""
import numpy as np

SETTINGS = dict(
    model_type="olmicro", architectures=["OlmicroForCausalLM"], vocab_size=259, hidden_size=64, intermediate_size=96, num_hidden_layers=10,
    num_attention_heads=2, num_key_value_heads=2, head_dim=128, max_position_embeddings=8192, hidden_act="silu", rms_norm_eps=1e-6,
    layer_types=(["linear_attention"] * 4 + ["full_attention"]) * 2, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=128,
    linear_value_head_dim=256, linear_conv_kernel_dim=4, linear_allow_neg_eigval=True, embed_scale=8.0, embedding_norm_eps=1e-6,
    use_attention_gate=True, use_head_qk_norm=True, attention_bias=False, tie_word_embeddings=False, rope_parameters={"rope_theta": None},
    bos_token_id=None, eos_token_id=2, pad_token_id=0,
)


def shapes(c):
    """{name: shape} of every weight of these settings."""
    h, f, d = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    q, kv = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
    lk, heads = c["linear_num_key_heads"] * c["linear_key_head_dim"], c["linear_num_value_heads"]
    lv = heads * c["linear_value_head_dim"]
    found = {"lm_head.weight": (c["vocab_size"], h), "model.embed_norm.weight": (h,), "model.embed_tokens.weight": (c["vocab_size"], h), "model.norm.weight": (h,)}
    for i, kind in enumerate(c["layer_types"]):
        layer = {f"{name}_layernorm.weight": (h,) for name in ("input", "post_attention", "ffn", "post_feedforward")}
        layer |= {"mlp.gate_proj.weight": (f, h), "mlp.up_proj.weight": (f, h), "mlp.down_proj.weight": (h, f)}
        if kind == "linear_attention":
            part = {"A_log": (heads,), "dt_bias": (heads,), "o_norm.weight": (c["linear_value_head_dim"],), "o_proj.weight": (h, lv)}
            part |= {f"{x}_proj.weight": (n, h) for x, n in dict(q=lk, k=lk, v=lv, g=lv, a=heads, b=heads).items()}
            part |= {f"{x}_conv1d.weight": (n, 1, 4) for x, n in dict(q=lk, k=lk, v=lv).items()}
            layer |= {"linear_attn." + name: shape for name, shape in part.items()}
        else:
            part = {"q_proj.weight": (q, h), "k_proj.weight": (kv, h), "v_proj.weight": (kv, h), "o_proj.weight": (h, q), "q_norm.weight": (d,), "k_norm.weight": (d,)}
            if c["use_attention_gate"]:
                part["attn_gate.weight"] = (q, h)
            layer |= {"self_attn." + name: shape for name, shape in part.items()}
        found |= {f"model.layers.{i}.{name}": shape for name, shape in layer.items()}
    return found


def checkpoint(c, seed=42, branches=1.0):
    """Random weights. The decays cover what training starts from: rates up to 16 and steps between 0.001 and 0.1.
    Layer 1 has q and k so small that the epsilon of their norms counts. `branches`: the size of what a layer adds to the hidden state. With small ones, as in a trained model, rounding changes few next tokens."""
    rng, found = np.random.default_rng(seed), {}
    for name, shape in shapes(c).items():
        if name.endswith("A_log"):
            x = np.log(rng.uniform(.5, 16, shape))
        elif name.endswith("dt_bias"):
            dt = np.exp(rng.uniform(np.log(.001), np.log(.1), shape))
            x = dt + np.log(-np.expm1(-dt))
        elif "norm" in name:
            x = rng.normal(1, .1, shape) * (branches if "post_" in name else 1)
        elif "conv1d" in name:
            x = rng.normal(0, .3, shape)
        else:
            x = rng.normal(0, 1, shape) / shape[-1] ** .5
        if name.startswith(("model.layers.1.linear_attn.q_proj", "model.layers.1.linear_attn.k_proj")):
            x *= .01
        found[name] = x.astype("<f4")
    return found


def scores(c, weights, tokens, **other):
    """The scores behind every token. `other` replaces a number that the author's code has: for tests of wrong readings."""
    o = dict(unit_eps=1e-6, read_eps=1e-5, beta=2.0 if c["linear_allow_neg_eigval"] else 1.0) | other
    w = {name: x.astype("f8") for name, x in weights.items()}
    sigmoid, silu = lambda x: 1 / (1 + np.exp(-x)), lambda x: x / (1 + np.exp(-x))

    def rms(x, gain, eps):
        return gain * (x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps))

    def l2norm(x):
        return x / np.sqrt((x * x).sum(-1, keepdims=True) + o["unit_eps"])

    def convolution(x, weight):  # a causal filter of four tokens, the oldest first, and then SiLU
        past = np.concatenate([np.zeros((3, x.shape[1])), x])
        return silu(np.stack([sum(past[t + j] * weight[:, 0, j] for j in range(4)) for t in range(len(x))]))

    def linear_attention(p, x):
        n = len(x)
        keys, values, width, numbers = (c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"])
        q, k, v = (convolution(x @ w[f"{p}{name}_proj.weight"].T, w[f"{p}{name}_conv1d.weight"]) for name in "qkv")
        q, k, v = q.reshape(n, keys, width), k.reshape(n, keys, width), v.reshape(n, values, numbers)
        q, k = np.repeat(q, values // keys, 1), np.repeat(k, values // keys, 1)
        beta = sigmoid(x @ w[p + "b_proj.weight"].T) * o["beta"]
        g = -np.exp(w[p + "A_log"]) * np.log1p(np.exp(x @ w[p + "a_proj.weight"].T + w[p + "dt_bias"]))
        q, k = l2norm(q) / width ** .5, l2norm(k)
        out = np.zeros((n, values, numbers))
        for h in range(values):
            state = np.zeros((width, numbers))
            for t in range(n):
                state = state * np.exp(g[t, h])
                delta = (v[t, h] - k[t, h] @ state) * beta[t, h]
                state = state + np.outer(k[t, h], delta)
                out[t, h] = q[t, h] @ state
        gate = (x @ w[p + "g_proj.weight"].T).reshape(n, values, numbers)
        return (rms(out, w[p + "o_norm.weight"], o["read_eps"]) * silu(gate)).reshape(n, -1) @ w[p + "o_proj.weight"].T

    def attention(p, x):
        n, d, heads, keys = len(x), c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        q, k, v = ((x @ w[f"{p}{name}_proj.weight"].T).reshape(n, count, d) for name, count in (("q", heads), ("k", keys), ("v", keys)))
        q, k = rms(q, w[p + "q_norm.weight"], c["rms_norm_eps"]), rms(k, w[p + "k_norm.weight"], c["rms_norm_eps"])
        k, v = np.repeat(k, heads // keys, 1), np.repeat(v, heads // keys, 1)
        out = np.zeros((n, heads, d))
        for t in range(n):
            for h in range(heads):
                s = k[:t + 1, h] @ q[t, h] * d ** -.5
                s = np.exp(s - s.max())
                out[t, h] = s / s.sum() @ v[:t + 1, h]
        out = out.reshape(n, -1)
        if c["use_attention_gate"]:
            out = out * sigmoid(x @ w[p + "attn_gate.weight"].T)
        return out @ w[p + "o_proj.weight"].T

    x = rms(w["model.embed_tokens.weight"][tokens] * c["embed_scale"], w["model.embed_norm.weight"], c["embedding_norm_eps"])
    for i, kind in enumerate(c["layer_types"]):
        p, eps = f"model.layers.{i}.", c["rms_norm_eps"]
        inner = rms(x, w[p + "input_layernorm.weight"], eps)
        inner = linear_attention(p + "linear_attn.", inner) if kind == "linear_attention" else attention(p + "self_attn.", inner)
        x = x + rms(inner, w[p + "post_attention_layernorm.weight"], eps)
        inner = rms(x, w[p + "ffn_layernorm.weight"], eps)
        inner = (silu(inner @ w[p + "mlp.gate_proj.weight"].T) * (inner @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        x = x + rms(inner, w[p + "post_feedforward_layernorm.weight"], eps)
    return rms(x, w["model.norm.weight"], c["rms_norm_eps"]) @ w["lm_head.weight"].T

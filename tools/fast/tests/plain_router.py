"""Small original models and their equations. This module needs only NumPy."""
import numpy as np

TOKENS = (np.arange(25) * 19 + 7) % 251
CLASSES = {"qwen2_moe": "Qwen2MoeForCausalLM", "olmoe": "OlmoeForCausalLM", "mixtral": "MixtralForCausalLM", "qwen3_moe": "Qwen3MoeForCausalLM"}


def sample(kind, **changes):
    settings = dict(model_type=kind, architectures=[CLASSES[kind]], vocab_size=259, hidden_size=64,
                    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                    hidden_act="silu", rms_norm_eps=1e-6, max_position_embeddings=1024,
                    eos_token_id=2, tie_word_embeddings=False, output_router_logits=True,
                    num_experts=12, num_experts_per_tok=3, intermediate_size=128,
                    moe_intermediate_size=64, decoder_sparse_step=2, mlp_only_layers=[2],
                    use_sliding_window=True, sliding_window=11)
    if kind == "qwen2_moe":
        settings.update(num_experts=60, num_experts_per_tok=4, shared_expert_intermediate_size=96, max_window_layers=3)
    settings.update(changes)
    if kind in ("mixtral", "olmoe"):
        for key in ("moe_intermediate_size", "decoder_sparse_step", "mlp_only_layers", "use_sliding_window"):
            del settings[key]
        settings["intermediate_size"] = 64
        if kind == "mixtral":
            settings.update(num_local_experts=settings.pop("num_experts"), router_jitter_noise=.05)
        else:
            del settings["sliding_window"]
    rng = np.random.default_rng(781)

    def matrix(*shape):
        return rng.normal(1 if len(shape) == 1 else 0, .075, shape).astype("<f4")

    weights = {"model.embed_tokens.weight": matrix(259, 64), "lm_head.weight": matrix(259, 64),
               "model.norm.weight": matrix(64)}
    for layer in range(4):
        p = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[p + norm + ".weight"] = matrix(64)
        for part, rows in zip("qkvo", (64, 32, 32, 64)):
            weights[p + f"self_attn.{part}_proj.weight"] = matrix(rows, 64)
            if kind == "qwen2_moe" and part != "o" and settings.get("qkv_bias", True):
                weights[p + f"self_attn.{part}_proj.bias"] = rng.normal(0, .025, rows).astype("f4")
            if part in "qk" and kind in ("qwen3_moe", "olmoe"):
                weights[p + f"self_attn.{part}_norm.weight"] = matrix(rows if kind == "olmoe" else 16)
        p += "mlp."
        if not routed(settings, layer):
            for part in ("gate", "up", "down"):
                weights[p + part + "_proj.weight"] = matrix(64, 128) if part == "down" else matrix(128, 64)
            continue
        if kind == "qwen2_moe":
            width = settings["shared_expert_intermediate_size"]
            for part in ("gate", "up", "down"):
                weights[p + f"shared_expert.{part}_proj.weight"] = matrix(64, width) if part == "down" else matrix(width, 64)
            weights[p + "shared_expert_gate.weight"] = matrix(1, 64)
        n = settings.get("num_local_experts", settings.get("num_experts"))
        router = matrix(n, 64)
        # Opposite pairs always supply at least k positive scores for this text.
        pairs = (n - 1) // 2
        router[pairs:2*pairs] = -router[:pairs]
        router[-1] = 0
        weights[p + "gate.weight"] = router
        weights[p + "experts.gate_up_proj"] = matrix(n, 128, 64)
        weights[p + "experts.down_proj"] = matrix(n, 64, 64)
    return settings, weights


def routed(c, i):
    if c["model_type"] in ("mixtral", "olmoe"):
        return True
    return c["num_experts"] > 0 and i not in c["mlp_only_layers"] and (i + 1) % c["decoder_sparse_step"] == 0


def individual(weights, layer):
    p = f"model.layers.{layer}.mlp.experts."
    gate, up = np.split(weights.pop(p + "gate_up_proj"), 2, axis=1)
    for e, parts in enumerate(zip(gate, up, weights.pop(p + "down_proj"))):
        for name, w in zip(("gate", "up", "down"), parts):
            weights[f"{p}{e}.{name}_proj.weight"] = w


def historical(weights, layer):
    individual(weights, layer)
    p = f"model.layers.{layer}."
    for name in list(weights):
        if name.startswith(p + "mlp."):
            old = name.replace(".mlp.", ".block_sparse_moe.")
            for role, number in (("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")):
                old = old.replace(role, number)
            weights[old] = weights.pop(name)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def silu(x):
    return x / (1 + np.exp(-x))


def logits(c, weights, tokens=TOKENS):
    """Recompute all positions causally, without a cache or a graph."""
    x = weights["model.embed_tokens.weight"][tokens]
    pos = np.arange(len(tokens))
    age = pos[:, None] - pos[None, :]
    mixtral = c["model_type"] == "mixtral"
    theta = c.get("rope_theta", 1000000. if mixtral else 10000.)
    angles = pos[:, None, None] * theta ** (-np.arange(8) / 8)
    cos, sin = np.cos(angles).astype("f4"), np.sin(angles).astype("f4")

    def rotate(y):
        a, b = np.split(y, 2, axis=-1)
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)

    def norm(x, gain):
        return x * (1 / np.sqrt((x * x).mean(-1, keepdims=True) + c["rms_norm_eps"])) * gain

    for i in range(4):
        p = f"model.layers.{i}."
        y = norm(x, weights[p + "input_layernorm.weight"])
        attn = p + "self_attn."
        heads = []
        for part in "qkv":
            z = y @ weights[attn + part + "_proj.weight"].T
            if c["model_type"] == "qwen2_moe" and c.get("qkv_bias", True):
                z += weights[attn + part + "_proj.bias"]
            if c["model_type"] == "olmoe" and part != "v":
                z = norm(z, weights[attn + part + "_norm.weight"])
            z = z.reshape(len(tokens), -1, 16)
            if part != "v":
                z = rotate(norm(z, weights[attn + part + "_norm.weight"]) if c["model_type"] == "qwen3_moe" else z)
            heads.append(np.repeat(z, 2, axis=1) if part != "q" else z)
        q, k, v = heads
        scores = np.einsum("thd,shd->hts", q, k) / 4
        keep = age >= 0
        sliding = c.get("use_sliding_window", mixtral) and c.get("sliding_window")
        if c["model_type"] == "qwen2_moe":
            sliding = sliding and (c["layer_types"][i] == "sliding_attention" if c.get("layer_types") else
                                   i % 2 == 0 and i < c.get("max_window_layers", 28))
        if sliding:
            keep &= age < c["sliding_window"]
        probs = softmax(np.where(keep, scores, -np.inf))
        context = np.einsum("hts,shd->thd", probs, v).reshape(len(tokens), 64)
        x = x + context @ weights[attn + "o_proj.weight"].T
        y = norm(x, weights[p + "post_attention_layernorm.weight"])
        p += "mlp."
        if not routed(c, i):
            gate, up, down = [weights[p + part + "_proj.weight"] for part in ("gate", "up", "down")]
            x += (silu(y @ gate.T) * (y @ up.T)) @ down.T
            continue
        scores = softmax(y @ weights[p + "gate.weight"].T)
        chosen = np.argsort(-scores, axis=1)[:, :c["num_experts_per_tok"]]
        assert not (chosen == scores.shape[1] - 1).any()
        shares = np.take_along_axis(scores, chosen, 1)
        if mixtral or c.get("norm_topk_prob", False):
            shares /= shares.sum(1, keepdims=True)
        answer = np.zeros_like(y)
        for t, ids in enumerate(chosen):
            for e, share in zip(ids, shares[t]):
                gate, up = np.split(weights[p + "experts.gate_up_proj"][e] @ y[t], 2)
                answer[t] += share * (weights[p + "experts.down_proj"][e] @ (silu(gate) * up))
        if c["model_type"] == "qwen2_moe":
            gate, up, down = [weights[p + f"shared_expert.{part}_proj.weight"] for part in ("gate", "up", "down")]
            shared = (silu(y @ gate.T) * (y @ up.T)) @ down.T
            answer += shared / (1 + np.exp(-(y @ weights[p + "shared_expert_gate.weight"].T)))
        x += answer
    return norm(x, weights["model.norm.weight"]) @ weights["lm_head.weight"].T

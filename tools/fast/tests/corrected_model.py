"""Small two-shard checkpoints with individual expert matrices."""
import numpy as np

CLASSES = {"glm4_moe": "Glm4MoeForCausalLM", "solar_open": "SolarOpenForCausalLM",
           "dots1": "Dots1ForCausalLM", "minimax_m2": "MiniMaxM2ForCausalLM"}


def settings(kind):
    c = dict(model_type=kind, architectures=[CLASSES[kind]], num_hidden_layers=4, hidden_size=64,
             intermediate_size=96, vocab_size=128, num_attention_heads=4, num_key_value_heads=2,
             rms_norm_eps=1e-5, max_position_embeddings=8192, rope_theta=10000., hidden_act="silu",
             head_dim=32, n_routed_experts=12, n_shared_experts=1, num_experts_per_tok=3,
             moe_intermediate_size=64, norm_topk_prob=True, routed_scaling_factor=1.,
             first_k_dense_replace=1, tie_word_embeddings=False, eos_token_id=2,
             attention_bias=True, use_qk_norm=False, partial_rotary_factor=.5)
    if kind == "minimax_m2":
        for key in ("n_routed_experts", "n_shared_experts", "first_k_dense_replace", "moe_intermediate_size",
                    "routed_scaling_factor", "partial_rotary_factor"):
            del c[key]
        c.update(num_local_experts=12, intermediate_size=64, rotary_dim=16, attention_bias=False,
                 use_qk_norm=True, rope_theta=5e6)
    if kind == "dots1":
        c.update(num_key_value_heads=4, n_shared_experts=2, routed_scaling_factor=2.5,
                 attention_bias=False, use_qk_norm=True, partial_rotary_factor=1.,
                 use_sliding_window=True, sliding_window=7, max_window_layers=2)
    if kind == "solar_open":
        c.update(first_k_dense_replace=0, attention_bias=False, partial_rotary_factor=1.,
                 rope_theta=1e6, rope_scaling=dict(type="yarn", factor=2., original_max_position_embeddings=4096))
    return c


def shapes(c):
    yield "model.embed_tokens.weight", (c["vocab_size"], 64)
    yield "lm_head.weight", (c["vocab_size"], 64)
    yield "model.norm.weight", (64,)
    for i in range(4):
        p = f"model.layers.{i}."
        yield p + "input_layernorm.weight", (64,)
        yield p + "post_attention_layernorm.weight", (64,)
        a = p + "self_attn."
        for part in "qkv":
            width = 128 if part == "q" else c["num_key_value_heads"] * 32
            yield a + part + "_proj.weight", (width, 64)
            if c["attention_bias"]:
                yield a + part + "_proj.bias", (width,)
            if c["use_qk_norm"] and part != "v":
                yield a + part + "_norm.weight", (width if c["model_type"] == "minimax_m2" else 32,)
        yield a + "o_proj.weight", (64, 128)
        if c["model_type"] == "minimax_m2":
            base = p + "block_sparse_moe."
            yield base + "gate.weight", (12, 64)
            yield base + "e_score_correction_bias", (12,)
            for e in range(12):
                for part in ("w1", "w2", "w3"):
                    yield base + f"experts.{e}.{part}.weight", (64, 64)
            continue
        base = p + "mlp."
        if i < c["first_k_dense_replace"]:
            branches = [("", 96)]
        else:
            yield base + "gate.weight", (12, 64)
            yield base + "gate.e_score_correction_bias", (12,)
            branches = [("shared_experts.", 64 * c["n_shared_experts"])]
            branches += [(f"experts.{e}.", 64) for e in range(12)]
        for branch, width in branches:
            for role in ("gate", "up", "down"):
                yield base + branch + role + "_proj.weight", (64, width) if role == "down" else (width, 64)


def sample(kind, **changes):
    c = settings(kind) | dict(vocab_size=259) | changes
    rng = np.random.default_rng(2026)
    w = {}
    for key, shape in shapes(c):
        sigma = .24 if key.endswith("correction_bias") else .065
        w[key] = rng.normal(float("norm.weight" in key), sigma, shape).astype("f4")
    return c, w


def checkpoint(folder, kind, **changes):
    from tests.router_files import checkpoint as save
    c, w = sample(kind, **changes)
    save(folder, c, w)
    return c, w

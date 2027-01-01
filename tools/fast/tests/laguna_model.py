"""Small shuffled checkpoint in the original tensor layout."""
import json

import numpy as np


def checkpoint(folder, dtype="F32", chosen=5, window_heads=6, seed=71, alter=None, nine=False):
    rng = np.random.default_rng(seed)
    n, h, j, d, e, f, dense, vocab = 5, 64, 2, 16, 12, 32, 96, 128
    heads = [4, window_heads, window_heads, window_heads, 4]
    kinds = ["full_attention"] + ["sliding_attention"] * 3 + ["full_attention"]

    if nine:
        n, j, f, dense = 2, 4, 64, 64
        heads = [24, 36]
        kinds = ["full_attention", "sliding_attention"]

    full = dict(rope_type="yarn", rope_theta=500000.,
                partial_rotary_factor=.5, factor=32.,
                original_max_position_embeddings=8192,
                beta_fast=64., beta_slow=1.,
                attention_factor=1.3465735902799727)
    near = dict(rope_type="default", rope_theta=10000.,
                partial_rotary_factor=1.)

    settings = dict(
        auto_map=dict(AutoConfig="configuration_laguna.LagunaConfig",
                      AutoModelForCausalLM="modeling_laguna.LagunaForCausalLM"),
        hidden_size=h, intermediate_size=dense, num_hidden_layers=n,
        num_attention_heads=heads[0], num_key_value_heads=j, head_dim=d,
        num_attention_heads_per_layer=heads, layer_types=kinds,
        max_position_embeddings=262144, sliding_window=6,
        rope_theta=None, rope_parameters=dict(
            full_attention=full, sliding_attention=near),
        num_experts=e, num_experts_per_tok=chosen,
        moe_intermediate_size=f, shared_expert_intermediate_size=f,
        gating="per-head", gating_types=["per_head"] * n,
        mlp_layer_types=["dense"] + ["sparse"] * (n - 1),
        decoder_sparse_step=1, mlp_only_layers=[0],
        norm_topk_prob=True, moe_routed_scaling_factor=2.5,
        moe_apply_router_weight_on_input=False,
        moe_router_logit_softcapping=0., router_aux_loss_coef=0.,
        attention_bias=False, attention_dropout=0.,
        tie_word_embeddings=False, use_cache=True, vocab_size=vocab,
    )
    weights = {}

    def add(name, shape, gain=False):
        weights[name] = rng.normal(1. if gain else 0., .08, shape).astype("<f4")

    def ffn(prefix, width):
        for part in ("gate", "up", "down"):
            shape = (h, width) if part == "down" else (width, h)
            add(prefix + part + "_proj.weight", shape)

    add("model.embed_tokens.weight", (vocab, h))
    add("model.norm.weight", (h,), True)
    add("lm_head.weight", (vocab, h))

    for i, count in enumerate(heads):
        p = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            add(p + norm + ".weight", (h,), True)
        a = p + "self_attn."
        for part, rows in (("q", count*d), ("k", j*d), ("v", j*d),
                           ("g", count)):
            add(a + part + "_proj.weight", (rows, h))
        add(a + "o_proj.weight", (h, count*d))
        for part in ("q", "k"):
            add(a + part + "_norm.weight", (d,), True)

        p += "mlp."
        if i == 0:
            ffn(p, dense)
            continue
        add(p + "gate.weight", (e, h))
        bias = rng.permutation(np.linspace(-.20, .20, e))
        weights[p + "experts.e_score_correction_bias"] = bias.astype("<f4")
        ffn(p + "shared_expert.", f)
        for expert in reversed(range(e)):
            ffn(f"{p}experts.{expert}.", f)

    if alter:
        alter(settings, weights)
    if folder is None:
        return settings, weights
    from tests.test_original import write_original
    from tests.test_expert_weights import save, storage
    write_original(folder, "laguna", weights, **settings)
    (folder / "model.safetensors").unlink()
    names = list(weights)
    rng.shuffle(names)
    mapping = {name: f"part-{i % 2}.safetensors" for i, name in enumerate(names)}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    for path in sorted(set(mapping.values())):
        save(folder / path, {k: weights[k] for k in names if mapping[k] == path}, dtype)
    return json.loads((folder / "config.json").read_text()), {k: storage(w, dtype)[1] for k, w in weights.items()}

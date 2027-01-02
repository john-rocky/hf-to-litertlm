"""Small checkpoints using the names and layouts of the public models."""
import json
import struct

import numpy as np

CLASSES = {"glm4_moe_lite": "Glm4MoeLiteForCausalLM", "deepseek_v3": "DeepseekV3ForCausalLM",
           "mistral4": "Mistral4ForCausalLM"}


def settings(kind):
    mistral = kind == "mistral4"
    deep = kind == "deepseek_v3"
    c = dict(model_type=kind, architectures=["DeepseekV2ForCausalLM" if kind == "deepseek_v2" else CLASSES[kind]], num_hidden_layers=4, hidden_size=64,
             intermediate_size=96, vocab_size=128, num_attention_heads=4, num_key_value_heads=4,
             rms_norm_eps=1e-5, max_position_embeddings=8192, rope_theta=10000., hidden_act="silu",
             q_lora_rank=None if deep else 24, kv_lora_rank=16, qk_nope_head_dim=12,
             qk_rope_head_dim=8, v_head_dim=10, n_routed_experts=12, n_shared_experts=2 if deep else 1,
             num_experts_per_tok=3, moe_intermediate_size=32, norm_topk_prob=True, n_group=1, topk_group=1,
             routed_scaling_factor=1. if mistral else 2.446 if deep else 1.8, first_k_dense_replace=int(not mistral),
             tie_word_embeddings=False, eos_token_id=2)
    if kind == "deepseek_v2":
        c.update(q_lora_rank=None, scoring_func="softmax", topk_method="greedy", norm_topk_prob=False,
                 routed_scaling_factor=1.5, n_shared_experts=2, rms_norm_eps=1e-6,
                 rope_scaling=dict(type="yarn", factor=40., original_max_position_embeddings=4096,
                                   mscale=.707, mscale_all_dim=.707, beta_fast=32, beta_slow=1))
    if mistral:
        c["rope_parameters"] = dict(rope_type="yarn", factor=128., original_max_position_embeddings=8192,
                                    mscale=1., mscale_all_dim=1., llama_4_scaling_beta=.1, rope_theta=10000.)
    return c


def shapes(c):
    v = c["vocab_size"]
    yield "model.embed_tokens.weight", (v, 64)
    yield "lm_head.weight", (v, 64)
    yield "model.norm.weight", (64,)
    for i in range(4):
        p = f"model.layers.{i}."
        yield p + "input_layernorm.weight", (64,)
        yield p + "post_attention_layernorm.weight", (64,)
        a = p + "self_attn."
        if c.get("q_lora_rank"):
            yield a + "q_a_proj.weight", (24, 64)
            yield a + "q_a_layernorm.weight", (24,)
            yield a + "q_b_proj.weight", (80, 24)
        else:
            yield a + "q_proj.weight", (80, 64)
        yield a + "kv_a_proj_with_mqa.weight", (24, 64)
        yield a + "kv_a_layernorm.weight", (16,)
        yield a + "kv_b_proj.weight", (88, 16)
        yield a + "o_proj.weight", (64, 40)
        base = p + "mlp."
        if i < c["first_k_dense_replace"] or i % c.get("moe_layer_freq", 1):
            branches = [("", 96)]
        else:
            yield base + "gate.weight", (12, 64)
            if c["model_type"] not in ("deepseek_v2", "mistral4") and c.get("topk_method", "noaux_tc") == "noaux_tc":
                yield base + "gate.e_score_correction_bias", (12,)
            branches = [] if c["n_shared_experts"] is None else [("shared_experts.", 32 * c["n_shared_experts"])]
            if c["model_type"] == "mistral4":
                yield base + "experts.gate_up_proj", (12, 64, 64)
                yield base + "experts.down_proj", (12, 64, 32)
            else:
                branches += [(f"experts.{e}.", 32) for e in range(12)]
        for branch, width in branches:
            for role in ("gate", "up", "down"):
                yield base + branch + role + "_proj.weight", (64, width) if role == "down" else (width, 64)


def checkpoint(folder, kind, **changes):
    from tests.test_expert_checks import byte_tokenizer
    from tests.test_original import TEMPLATE

    c = settings(kind) | dict(vocab_size=259) | changes
    rng = np.random.default_rng(42)
    w = {k: rng.normal(1 if "norm" in k else 0, c.get("initializer_range", .065), s).astype("<f4") for k, s in shapes(c)}
    names = list(w)
    rng.shuffle(names)
    index = {}
    for j in (1, 0):
        name = f"part-{j}.safetensors"
        head, data = {}, bytearray()
        for key in names[j::2]:
            x = w[key]
            index[key] = name
            head[key] = dict(dtype="F32", shape=x.shape, data_offsets=[len(data), len(data) + x.nbytes])
            data.extend(x.tobytes())
        header = json.dumps(head).encode()
        (folder / name).write_bytes(struct.pack("<Q", len(header)) + header + data)
    (folder / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    (folder / "config.json").write_text(json.dumps(c))
    added = [dict(id=i, content=t, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False)
             for i, t in enumerate(("<unk>", "<|start|>", "<|end|>"))]
    (folder / "tokenizer.json").write_text(json.dumps(dict(added_tokens=added)))
    byte_tokenizer(folder / "tokenizer.json")
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    return c, w

"""Small Spark-style target and raw draft tensors in the maker's order."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fast import metadata, pack, quantize, read_hf
from fast.decoder import write_graph
from fast.drafter_weights import Numbers
from fast.graph import frequencies
from fast.look_ahead_weights import Rows
from fast.record import Config
from tests.test_expert_weights import save, storage
from tests.test_original import VOCAB, write_original

# Three sliding layers, then one full layer turning a quarter of its channels.
TARGET = Config(layers=4, hidden=64, heads=4, kv_heads=2, head_dim=32, ffn=96,
                vocab=VOCAB, cache=256, theta=10000., norm_eps=1e-6,
                prefill_input="tokens", activation="gelu", head_gates=True,
                window=17, window_layers=(0, 1, 2), frequency_layers=(3,),
                frequencies=tuple(frequencies(5e6, 32)[:4].tolist() + [0.] * 12))
SETTINGS = dict(
    architectures=["SparkX25DSparkDraftModel"], model_type="sparkx25_dspark",
    num_draft_layers=2, num_hidden_layers=2, num_target_layers=2,
    target_num_hidden_layers=4, target_layer_ids=[0, 2], target_hidden_size=64,
    hidden_size=64, vocab_size=VOCAB, draft_vocab_size=VOCAB, intermediate_size=96,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-5,
    fc_norm=True, headwise_attn_output_gate=True, gate_attn_act_mode="sigmoid", hidden_act="gelu",
    draft_layer_types=["sliding_attention"] * 2, dspark_block_size=7, mask_token_id=2,
    sliding_window=11, dspark_sliding_window=11, markov_head_type="vanilla", markov_rank=32,
    tie_word_embeddings=False, enable_confidence_head=True, confidence_head_with_markov=True,
    attention_bias=False, mlp_bias=False, num_experts=0, num_experts_per_tok=4, n_shared_experts=0,
    kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, mla_use_output_gate=False,
    rope_theta=10000., gqa_rope_theta=10000., rope_interleave=True, gqa_partial_rotary_factor=1.,
    rope_parameters=dict(rope_theta=10000., rope_type="default",
                         sliding_attention=dict(rope_theta=10000, partial_rotary_factor=1.),
                         full_attention=dict(rope_theta=5000000, partial_rotary_factor=.25)),
)


def checkpoint(folder, *, repeat=False):
    rng = np.random.default_rng(550)
    normal = lambda *shape: rng.normal(0, .09, shape).astype("f4")
    weights = {
        "embed_tokens.weight": normal(VOCAB, 64),
        "fc.weight": normal(64, 128),
        "fc_norm.0.weight": .7 + normal(64),
        "fc_norm.1.weight": 1.3 + normal(64),
        "norm.weight": 1 + normal(64),
        "hidden_norm.weight": 1 + normal(64),
        "markov_head.markov_w1.weight": normal(VOCAB, 32),
        "markov_head.markov_w2.weight": normal(VOCAB, 32),
        "confidence_head.proj.weight": normal(1, 96),
        "confidence_head.proj.bias": normal(1),
    }
    for i in range(2):
        layer = {
            "input_layernorm": 1 + normal(64), "post_attention_layernorm": 1 + normal(64),
            "self_attn.q_k_v_proj": normal(128, 64), "self_attn.g_proj": normal(4, 64),
            "self_attn.out_proj": normal(64, 64), "mlp.gate_proj": normal(96, 64),
            "mlp.up_proj": normal(96, 64), "mlp.down_proj": normal(64, 96),
        }
        weights.update({f"layers.{i}.{k}.weight": v for k, v in layer.items()})
    if repeat:
        weights["markov_head.markov_w1.weight"][:, 0] = 4
        weights["markov_head.markov_w2.weight"][16, 0] = 8
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(SETTINGS))
    save(folder / "model.safetensors", weights, "BF16")
    return {name: storage(x, "BF16")[1] for name, x in weights.items()}


def target(folder, repeat=False):
    c = TARGET
    # Borrow just the packaged word tokenizer and template.
    write_original(folder, "llama")
    sections = metadata.describe(folder, c)[0]
    rng = np.random.default_rng(357)
    matrices = {}
    path = folder / "target.litertlm"
    with ThreadPoolExecutor(1) as pool:
        for name, shape in read_hf.shapes(c).items():
            if len(shape) == 1:
                matrices[name] = Numbers(rng.uniform(.8, 1.2, shape))
            elif name != "head":
                x = rng.normal(0, .03, shape).astype("f4")
                if repeat and name == "embed":
                    x[:, 0] = .3
                    x[16, 0] = 2
                matrices[name] = quantize.Rounded(Rows(name, x), 8, pool)
        matrices["head"] = matrices["embed"]
        pack.write_file(path, write_graph(c, "max", (16,)), matrices, sections)
    return path

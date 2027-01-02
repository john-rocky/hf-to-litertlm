"""Small checkpoint settings shared by the reader and graph tests."""
from . import bailing_fixture

LAYERS, HIDDEN, HEADS, KEYS, WIDTH, FFN, VOCAB, EXPERTS = 4, 64, 4, 2, 16, 96, 128, 8
BASE = dict(
    hidden_act="silu", hidden_size=HIDDEN, intermediate_size=FFN, max_position_embeddings=8192, num_attention_heads=HEADS, num_hidden_layers=LAYERS,
    num_key_value_heads=KEYS, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False, vocab_size=VOCAB, eos_token_id=2,
)  # fmt: skip
PICTURES = dict(mrope_section=[2, 3, 3], mrope_interleaved=True)  # what is said about pictures there and says nothing for a text
GRANITE = dict(attention_multiplier=0.25, embedding_multiplier=3.0, residual_multiplier=0.5, logits_scaling=4.0)
YARN = dict(rope_type="yarn", factor=8.0, original_max_position_embeddings=4096, beta_fast=32.0, beta_slow=1.0)
PLAIN_GRANITE = dict(shared_intermediate_size=FFN, num_local_experts=0, position_embedding_type="rope", normalization_function="rmsnorm", layer_types=["attention"] * LAYERS)
from tests.laguna_model import checkpoint as small_checkpoint
SMALL, EXAMPLE = small_checkpoint(None)
OWN = {  # what config.json of a type says besides BASE
    "internlm2": dict(bias=False, rope_scaling=dict(type="dynamic", factor=2.)),
    "internlm3": dict(bias=False, qkv_bias=False, head_dim=WIDTH, rope_scaling=dict(rope_type="dynamic", factor=6.)),
    "dory2": dict(max_position_embeddings=512, hidden_act="relu2", head_dim=WIDTH, linear_conv_kernel_dim=4, linear_num_householder=3, linear_key_head_dim=16,
                  linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=16, n_input_layers=1, n_recurrent_layers=3,
                  n_output_layers=3, n_recurrent_loops=4, loop_input_mixing=True, loop_conditioning_max_loops=4, loop_conditioning_hidden_size=32,
                  loop_adapter_rank=32, num_hidden_layers=7, rms_norm_eps=1e-5, layer_types=["mlp"] + ["linear_attention", "full_attention", "mlp"] * 2),
    "flint": dict(head_dim=WIDTH, num_attention_heads=8, sliding_window=5, num_experts=EXPERTS, num_experts_per_tok=6,
                  moe_intermediate_size=32, shared_expert_intermediate_size=64, mlp_only_layers=[0, 1],
                  no_rope_layer_indices=[0, 1, 3], softmax_type="learnable", router_score_function="sigmoid", norm_topk_prob=True),
    "bailing_hybrid": bailing_fixture.SETTINGS,
    "olmicro": dict(head_dim=WIDTH, layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128,
                    linear_value_head_dim=32, linear_conv_kernel_dim=4, linear_allow_neg_eigval=True, embed_scale=8.0, embedding_norm_eps=1e-6,
                    use_attention_gate=True, use_head_qk_norm=True, attention_bias=False, rope_theta=None, rope_parameters=dict(rope_theta=None)),
    "minicpm5_moe": dict(head_dim=WIDTH, num_attention_heads=2 * HEADS, rope_theta=5_000_000., n_routed_experts=EXPERTS, n_shared_experts=1,
                         num_experts_per_tok=2, moe_intermediate_size=32, first_k_dense_replace=1,
                         routed_scaling_factor=3.66, use_gated_attention=True),
    "qwen3": dict(head_dim=WIDTH),
    "seed_oss": dict(head_dim=WIDTH),
    "ernie4_5_moe": dict(moe_num_experts=EXPERTS, moe_k=2, moe_num_shared_experts=1, moe_intermediate_size=32),
    "qwen3_vl_moe_text": dict(num_experts=EXPERTS, num_experts_per_tok=2, moe_intermediate_size=32),
    "aion_instruct": dict(head_dim=WIDTH, sliding_window=9, layer_types=["sliding_attention", "full_attention"] * 2),
    "laguna": SMALL,
    "muse_glimmer_text": dict(
        hidden_activation="silu", attention_bias=False, head_dim=WIDTH, rms_norm_eps=1e-5, post_norm_eps=1e-8,
        qk_scale_factor=3.87, output_multiplier=0.19611613513818404, final_logit_softcapping=20.,
        layer_types=["sliding_attention"] * 3 + ["full_attention"], sliding_window=6, rope_theta=None,
        layer_rope_theta=[500000.] * 3 + [0], rope_parameters=dict(rope_type="default", rope_theta=500000.),
    ),
    "qwen2_moe": dict(num_experts=EXPERTS, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=FFN, decoder_sparse_step=2),
    "olmoe": dict(num_experts=EXPERTS, num_experts_per_tok=2, intermediate_size=32),
    "mixtral": dict(num_local_experts=EXPERTS, num_experts_per_tok=2, intermediate_size=32),
    "qwen3_moe": dict(num_experts=EXPERTS, num_experts_per_tok=2, moe_intermediate_size=32, decoder_sparse_step=2),
    "granite": GRANITE,
    "granite_docling_text": GRANITE,
    "paddleocr_vl_text": dict(head_dim=WIDTH, use_bias=False, rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3])),
    "granitemoehybrid": GRANITE | PLAIN_GRANITE,
    "ministral": dict(layer_types=["full_attention", "sliding_attention"] * 2, sliding_window=4096),
    "ministral3": dict(rope_theta=None, rope_parameters=YARN | dict(rope_theta=10000.0, llama_4_scaling_beta=0.1)),
    "mistral": dict(sliding_window=None),
    "olmo3": dict(rope_theta=500000.0, layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=4096, rope_scaling=YARN | dict(attention_factor=1.2)),
    "spark2_5": dict(
        head_dim=32, headwise_attn_output_gate=True, gate_attn_act_mode="sigmoid", hidden_act="gelu",
        layer_types=["sliding_attention"] * 3 + ["full_attention"], sliding_window=9, rope_theta=None,
        rope_parameters=dict(full_attention=dict(rope_theta=5000000, partial_rotary_factor=.25),
                             sliding_attention=dict(rope_theta=10000, partial_rotary_factor=1.)),
    ),
    "phi3": dict(partial_rotary_factor=0.5, original_max_position_embeddings=4096, rope_scaling=dict(type="longrope", short_factor=[1, 1.1, 1.2, 1.3], long_factor=[1, 2, 3, 4])),
    "relic": dict(  # config.json calls it qwen3
        model_type="qwen3", rope_theta=1e6, rope_local_base_freq=10000.0, use_sliding_window=True, sliding_window=10, max_window_layers=LAYERS, layer_types=["sliding_attention", "full_attention"] * 2,
    ),
    "smollm3": dict(no_rope_layers=[1, 1, 1, 0]),
    "hunyuan_v1_dense": dict(use_qk_norm=True, use_rotary_pos_emb=True, norm_type="rms", rope_scaling=dict(type="dynamic", alpha=1000.0, factor=1.0)),
    "k2_horizon": dict(layernorm_num_groups=4, num_experts=0, mova_num_experts=0, query_key_norm=False, attention_gate_func=None),
    "nanbeige": dict(num_loops=2, loop_loss_weights=[], skip_loop_final_norm=False, kv_channels=WIDTH),
    "qwen3_vl_text": dict(rope_theta=None, rope_parameters=PICTURES | dict(rope_type="default", rope_theta=5000.0)),
    "qwen3_5_text": dict(
        rope_theta=None, rope_parameters=PICTURES | dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5), head_dim=WIDTH, attn_output_gate=True, linear_conv_kernel_dim=4,
        linear_key_head_dim=128, linear_num_key_heads=1, linear_num_value_heads=2, linear_value_head_dim=32, layer_types=["linear_attention"] * 3 + ["full_attention"],
    ),
    "qwen3_next": dict(head_dim=64, num_attention_heads=2, num_key_value_heads=1, linear_num_key_heads=2,
                       linear_num_value_heads=4, linear_value_head_dim=32, num_experts=EXPERTS, num_experts_per_tok=2,
                       moe_intermediate_size=32, shared_expert_intermediate_size=64),
    "qwen3_5_moe_text": dict(
        rope_theta=None, rope_parameters=PICTURES | dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5), head_dim=WIDTH, attn_output_gate=True, linear_conv_kernel_dim=4,
        linear_key_head_dim=128, linear_num_key_heads=1, linear_num_value_heads=2, linear_value_head_dim=32, layer_types=["linear_attention"] * 3 + ["full_attention"],
        intermediate_size=None, num_experts=EXPERTS, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=FFN,
    ),
    "lfm2_moe": dict(conv_L_cache=3, norm_eps=1e-5, rms_norm_eps=None, layer_types=["conv", "conv", "full_attention", "conv"],
                     num_dense_layers=2, num_experts=EXPERTS, num_experts_per_tok=4, moe_intermediate_size=32,
                     use_expert_bias=True, norm_topk_prob=True, routed_scaling_factor=1.25),
    "lfm2": dict(conv_L_cache=3, norm_eps=1e-5, rms_norm_eps=None, block_auto_adjust_ff_dim=False, layer_types=["conv", "full_attention", "conv", "conv"]),
    "lfm3": dict(
        rope_theta=None, rope_parameters={"full_attention": dict(rope_type="proportional", rope_theta=1e6, partial_rotary_factor=0.5), "sliding_attention": dict(rope_type="default", rope_theta=10000.0)},
        conv_L_cache=7, norm_eps=1e-5, rms_norm_eps=None, use_sandwich_norm=True, sliding_window=10, layer_types=["conv", "full_attention", "sliding_attention", "conv"],
    ),
}  # fmt: skip
from tests import corrected_model, latent_model
OWN.update({k: corrected_model.settings(k) for k in corrected_model.CLASSES})
OWN.update({k: latent_model.settings(k) for k in latent_model.CLASSES})

OWN["deepseek_v2"] = latent_model.settings("deepseek_v2")

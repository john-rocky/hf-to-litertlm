"""Small independent checkpoint in the layout of BailingHybridForCausalLM."""
SETTINGS = dict(num_key_value_heads=4, head_dim=32, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16,
                q_lora_rank=32, kv_lora_rank=32, layer_group_size=4, short_conv_kernel_size=4, kda_safe_gate=True,
                kda_lower_bound=-5., num_experts=8, num_shared_experts=1, num_experts_per_tok=2, n_group=4,
                topk_group=2, first_k_dense_replace=1, moe_intermediate_size=32, routed_scaling_factor=2.5,
                num_nextn_predict_layers=0, norm_topk_prob=True)
KIMI = {
    "q_proj.weight": (128, 64), "k_proj.weight": (128, 64), "v_proj.weight": (128, 64),
    "g_proj.weight": (128, 64), "b_proj.weight": (4, 64), "o_proj.weight": (64, 128),
    "conv1d.weight": (384, 1, 4), "o_norm.weight": (32,), "forget_gate.f_proj.weight": (128, 64),
    "forget_gate.A_log": (4,), "forget_gate.dt_bias": (128,),
}
LATENT = {
    "q_a_proj.weight": (32, 64), "q_a_layernorm.weight": (32,), "q_b_proj.weight": (128, 32),
    "kv_a_proj_with_mqa.weight": (48, 64), "kv_a_layernorm.weight": (32,), "kv_b_proj.weight": (128, 32),
    "g_proj.weight": (4, 64), "o_proj.weight": (64, 64),
}
SPARSE = {
    "mlp.gate.weight": (8, 64), "mlp.gate.e_score_correction_bias": (8,),
    "mlp.experts.gate_up_proj": (8, 64, 64), "mlp.experts.down_proj": (8, 64, 32),
    "mlp.shared_experts.gate_proj.weight": (32, 64), "mlp.shared_experts.up_proj.weight": (32, 64),
    "mlp.shared_experts.down_proj.weight": (64, 32),
}


def layers(norms, dense):
    return [norms | (SPARSE if i else dense) | {"self_attn." + n: s for n, s in (KIMI if i < 3 else LATENT).items()} for i in range(4)]

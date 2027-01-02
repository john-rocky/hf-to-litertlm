"""Decoder settings and checkpoint names for the original model reader."""
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from . import classic, granite, inkling, sage, ocr, bailing, hf_corrected, hf_experts, hf_latent, laguna, passes as looped, nanbeige, nemotron, olmicro, small_hybrids

LINEAR = "linear_attention"                   # and one that keeps a matrix for each head in place of the text
SHORT = "conv"                                # or the last few tokens, for a convolution
PICTURES = "mrope_interleaved", "mrope_section"  # how three positions share a head where a picture is read; in a text the three are the same number

# Where Llama keeps its weights. The other types name only what differs.
ENDS = {"embed": "model.embed_tokens.weight", "norm": "model.norm.weight", "head": "lm_head.weight"}
LAYER = {
    "in_norm": "input_layernorm.weight",
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "post_norm": "post_attention_layernorm.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
    "q_bias": "self_attn.q_proj.bias",
    "k_bias": "self_attn.k_proj.bias",
    "v_bias": "self_attn.v_proj.bias",
    "o_bias": "self_attn.o_proj.bias",
    "gate_bias": "mlp.gate_proj.bias",
    "up_bias": "mlp.up_proj.bias",
    "down_bias": "mlp.down_proj.bias",
    "qn": "self_attn.q_norm.weight",
    "kn": "self_attn.k_norm.weight",
}
BEHIND = {"attn_post_norm": "post_attention_layernorm.weight", "ffn_post_norm": "post_feedforward_layernorm.weight"}
LFM = {
    "norm": "model.embedding_norm.weight", "in_norm": "operator_norm.weight", "post_norm": "ffn_norm.weight",
    "gate": "feed_forward.w1.weight", "up": "feed_forward.w3.weight", "down": "feed_forward.w2.weight",
}  # fmt: skip
CONVOLUTION = {"abc": "conv.in_proj.weight", "filter": "conv.conv.weight", "o": "conv.out_proj.weight"}


@dataclass(frozen=True)
class Type:
    """How a type of model differs from Llama."""

    name: str                                     # its class in the transformers library
    keys: str = ""                                # further keys of config.json that change nothing, or that this module reads
    must: dict = field(default_factory=dict)      # keys that have to be there with this value, because the graph knows no other
    config: dict = field(default_factory=dict)    # fields of record.Config that the type decides
    tensors: dict = field(default_factory=dict)   # weights that have another name than in Llama
    joined: dict = field(default_factory=dict)    # matrices that are one in the checkpoint, by the names of pack.JOINED
    mixed: str = ""                               # what layer_types calls its layers without such an attention
    other: dict = field(default_factory=dict)     # and the names of the weights in these layers
    by_head: tuple = ()                           # two matrices whose rows take turns in one of the checkpoint, head by head; it has the name of the first
    less_one: tuple = ()                          # gains that are stored as what they are more than 1
    rope: tuple = ()                              # further rotary settings that this module knows
    begin: dict = field(default_factory=dict)     # {another beginning of the names of weights: how they begin with the other authors}
    others: tuple = ()                            # what the names of weights begin with that no answer needs
    sizes: dict = field(default_factory=dict)     # sizes that have another name than in Llama
    output_bits: int = 4                          # of the output matrix in a file with --bits 4, where the user says nothing
    only: dict = field(default_factory=dict)      # values that it takes in place of those in ONLY
    ways: tuple = ("default", "llama3", "yarn")   # the ways of scaling the rotary positions that the type can have
    # What the transformers library takes where config.json is silent:
    head_dim: int | None = None                   # else the hidden size by the number of heads
    window: int | None = None                     # how far a layer looks back
    near: bool = False                            # the layers with a window get it in the graph; else no file has room for more tokens than the window
    tied: bool = False                            # the last matrix is the token table
    same: dict = field(default_factory=dict)      # {size: the size that it is equal to}
    base: float | None = None                     # rope_theta
    loader: Callable | None = None                # config reader for a different layer layout


GRANITE = "attention_multiplier embedding_multiplier residual_multiplier logits_scaling"
TYPES = {
    "seed_oss": Type("SeedOssForCausalLM", "residual_dropout", only={"attention_bias": (True, False), "attention_out_bias": (False,)},
                     same={"num_key_value_heads": "num_attention_heads"}, base=10000.),
    "ernie4_5_moe": Type(
        "Ernie4_5_MoeForCausalLM",
        "_attn_implementation moe_layer_start_index moe_layer_end_index moe_layer_interval moe_k moe_num_experts "
        "moe_num_shared_experts moe_intermediate_size moe_norm_min num_mtp_layers num_nextn_predict_layers "
        "multi_token_pred_lambda output_router_logits router_aux_loss_coef",
        only={"use_bias": (False,), "moe_gate": ("top2_fused",), "moe_capacity": ([64, 64, 64],), "moe_use_aux_free": (True,)},
        tensors=hf_experts.ROUTER | {"expert_bias": "mlp.moe_statics.e_score_correction_bias"},
        others=("mtp_", "mtp."), tied=True, base=500000.,
    ),
    "internlm2": Type("InternLM2ForCausalLM", "bias cross_attention_hidden_size", base=10000., ways=("default",),
                      same={"num_key_value_heads": "num_attention_heads"},
                      tensors=dict(embed="model.tok_embeddings.weight", head="output.weight",
                                   in_norm="attention_norm.weight", post_norm="ffn_norm.weight",
                                   gate="feed_forward.w1.weight", down="feed_forward.w2.weight", up="feed_forward.w3.weight",
                                   **classic.pairs(o="attention.wo")),
                      joined=classic.pairs(qkv="attention.wqkv")),
    "internlm3": Type("InternLM3ForCausalLM", "bias qkv_bias", base=10000., ways=("default",),
                      same={"num_key_value_heads": "num_attention_heads"}),
    "llama": Type("LlamaForCausalLM", ways=("default", "llama3", "yarn", "longrope"),
                  only=dict.fromkeys(("attention_bias", "mlp_bias"), (False, None, True)), same={"num_key_value_heads": "num_attention_heads"}, base=10000.0),
    "mistral": Type("MistralForCausalLM", window=4096),
    "ministral": Type("MinistralForCausalLM", window=4096),
    "ministral3": Type("Ministral3ForCausalLM"),
    "qwen2": Type("Qwen2ForCausalLM", config={"qkv_bias": True}, only={"attention_bias": (True, False, None)}),  # it has them, and never reads the key
    "qwen3": Type("Qwen3ForCausalLM", config={"qk_norm": "before"}, keys="use_qk_norm", head_dim=128, window=4096),
    "relic": Type(  # Qwen 3, but the layers with a window turn by a base of their own. config.json calls it qwen3, see `settled`
        "Y2kSwaForCausalLM",
        "rope_local_base_freq",
        must={"use_sliding_window": True, "attention_bias": (False, None)},
        config={"qk_norm": "before"},
        ways=("default",),
        near=True,
    ),
    "qwen3_vl_text": Type("Qwen3VLTextModel", config={"qk_norm": "before"}, rope=PICTURES, ways=("default",)),
    "muse_glimmer_text": Type(
        "MuseGlimmerTextModel",
        "layer_rope_theta post_norm_eps qk_scale_factor output_multiplier final_logit_softcapping",
        must={"hidden_activation": "silu", "attention_bias": False, "tie_word_embeddings": False},
        config={"qk_norm": "before"},
        tensors={**BEHIND, "post_norm": "pre_feedforward_layernorm.weight", "channel_gate": "self_attn.gate_proj.weight"},
        less_one=("in_norm", "post_norm", "attn_post_norm", "ffn_post_norm"),
        ways=("default",), near=True,
    ),
    "granite": Type("GraniteForCausalLM", GRANITE),
    "granite_docling_text": Type(
        "GraniteDoclingTextModel", GRANITE + " num_mtp_layers", tied=True, ways=("default",),
        config={"activation_note": "fp32"},  # the numbers of the 2B model do not fit 16 bits on a GPU
        only={"sliding_window": (None,), "use_sliding_window": (False, None)},
    ),
    "paddleocr_vl_text": Type(
        "PaddleOCRTextModel", "ignored_index weight_share_add_bias use_flash_attention",
        only={"use_bias": (False,), "compression_ratio": (1.0,), "rope_is_neox_style": (True,), "use_3d_rope": (True,),
              "sliding_window": (None,), "use_sliding_window": (False, None), "max_sequence_length": (None,)},
        rope=("mrope_section",), ways=("default",), head_dim=128, tied=True,
    ),
    "granitemoehybrid": Type(  # The rotary model uses these checks. Granite H has its own schedule.
        "GraniteMoeHybridForCausalLM",
        GRANITE + " init_method intermediate_size mamba_chunk_size mamba_conv_bias mamba_d_conv mamba_d_head mamba_d_state mamba_expand mamba_n_groups "
        "mamba_n_heads mamba_proj_bias num_experts_per_tok output_router_logits router_aux_loss_coef time_step_limit time_step_max time_step_min",
        must={"num_local_experts": 0, "position_embedding_type": "rope", "normalization_function": "rmsnorm"},
        tensors={"down": "shared_mlp.output_linear.weight", "expert_router": granite.ROUTER},
        joined={"gu": "shared_mlp.input_linear.weight"},
        other={role: "mamba." + name for role, name in granite.MAMBA.items()},
        sizes={"ffn": "shared_intermediate_size"},
    ),
    "olmo2": Type("Olmo2ForCausalLM", config={"qk_norm": "whole", "norms_behind": True}, tensors=BEHIND),
    "olmo3": Type("Olmo3ForCausalLM", config={"qk_norm": "whole", "norms_behind": True}, tensors=BEHIND, window=4096, near=True),
    "smollm3": Type("SmolLM3ForCausalLM", "no_rope_layers no_rope_layer_interval", tied=True),
    "phi3": Type(
        "Phi3ForCausalLM",
        "embd_pdrop full_attn_mod interpolate_factor original_max_position_embeddings partial_rotary_factor resid_pdrop",
        joined={"qkv": "self_attn.qkv_proj.weight", "gu": "mlp.gate_up_proj.weight"},
        ways=("default", "longrope"),
    ),
    "hunyuan_v1_dense": Type(
        "HunYuanDenseV1ForCausalLM",
        "add_classification_head attention_head_dim cla_share_factor class_num dense_list eod_token_id im_end_id im_newline_id im_start_id mask_init_id org_vocab_size "
        "pad_id pool_type sep_token_id text_end_id text_start_id use_cla",
        must={"use_qk_norm": True, "use_rotary_pos_emb": True, "norm_type": "rms"},
        config={"qk_norm": "after"},
        tensors={"qn": "self_attn.query_layernorm.weight", "kn": "self_attn.key_layernorm.weight"},
        ways=("default", "dynamic"),
    ),
    "k2_horizon": Type(  # only its plain models, without experts and gates
        "K2HorizonForCausalLM",
        "decoder_sparse_step original_max_position_embeddings mlp_only_layers moe_gate_bias moe_intermediate_size mova_num_experts_per_tok norm_topk_prob num_experts_per_tok num_shared_experts "
        "output_router_logits rope_head_dim router_aux_loss_coef router_scaling_factor router_score_func",
        must={"num_experts": 0, "mova_num_experts": (0, None), "query_key_norm": False, "attention_gate_func": None},  # not given = 0 in the code
        sizes={"norm_groups": "layernorm_num_groups"},
    ),
    "nanbeige": Type(  # runs its layers num_loops times, with the last norm behind every pass; only its plain models
        "NanbeigeForCausalLM",
        "depth_attention_recent_window depth_attention_static_anchor_once kv_channels mhc_init_gating_factor mhc_sinkhorn_iterations ngram_fused_mode num_loops num_residual_streams "
        + nanbeige.KEYS,
        must=dict.fromkeys(("insert_ngram_layer_idx", "loop_loss_weights"), ([], None))  # a list of loss weights sets the number of passes too
        | dict.fromkeys(
            "enable_depth_attention enable_double_loop_split enable_h_res_identity enable_hyper_connection enable_mhc loop_share_kv mhc_diff_for_loop mhc_identity_nohresparam "
            "ngram_compressed_tokenizer ngram_insert_all_layers ngram_mod_force_prime qk_layernorm skip_loop_final_norm skip_ngram_for_input".split(),
            (False, None),
        ),
        ways=("default",),
    ),
    "qwen3_5_text": Type(  # three layers of four have linear attention
        "Qwen3_5ForCausalLM",
        "router_aux_loss_coef full_attention_interval linear_num_key_heads linear_num_value_heads linear_value_head_dim mamba_ssm_dtype mtp_num_hidden_layers mtp_use_dedicated_embeddings partial_rotary_factor",
        must={"attn_output_gate": (True, None), "rms_norm_eps": 1e-6, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "output_gate_type": (None, "silu", "swish"), "mlp_only_layers": ([], None)},
        config={"qk_norm": "before", "channel_gates": True, "gate_groups": ("z", "ba"), "log_rate": True},
        mixed=LINEAR,
        other={
            "channels": "linear_attn.in_proj_qkv.weight", "filter": "linear_attn.conv1d.weight", "z": "linear_attn.in_proj_z.weight",
            "b": "linear_attn.in_proj_b.weight", "a": "linear_attn.in_proj_a.weight", "a_bias": "linear_attn.dt_bias", "a_log": "linear_attn.A_log",
            "out_norm": "linear_attn.norm.weight", "o": "linear_attn.out_proj.weight",
        },
        by_head=("q", "channel_gate"),
        less_one=("in_norm", "post_norm", "qn", "kn", "norm"),
        rope=(*PICTURES, "partial_rotary_factor"),
        begin={"model.language_model.": "model."},
        others=("mtp.", "model.visual."),
        ways=("default",),
        head_dim=256,
        output_bits=8,  # as in the files that are published for this family
    ),
    "lfm2": Type(  # LFM 2 and 2.5: a short convolution in place of the attention in two layers of three; what only its training used is read by nobody
        "Lfm2ForCausalLM",
        "block__name_mlp block_auto_adjust_ff_dim block_ffn_dim_multiplier block_ffn_te_autocast block_ffn_use_quantized_params block_mlp_init_scale block_multiple_of "
        "block_out_init_scale block_sequence_parallel_norm_across_tp block_use_xavier_init conv_use_xavier_init ffn_te_autocast ffn_use_quantized_params full_attn_idxs "
        "lfm2_attention_backend lfm2_flash_varlen_blhd_fastpath lfm2_frozen_input_grad_only_linear mm_config_image_embedder sequence_parallel_norm_across_tp",
        must={"conv_L_cache": 3, "conv_bias": (False, None), "block_use_swiglu": (True, None), "use_pos_enc": (True, None), "output_softcap": (0.0, None)},
        config={"qk_norm": "before"},
        tensors={**LFM, "qn": "self_attn.q_layernorm.weight", "kn": "self_attn.k_layernorm.weight", "o": "self_attn.out_proj.weight"},
        mixed=SHORT,
        other=CONVOLUTION,
        sizes={"norm_eps": "norm_eps"},
        ways=("default",),
        tied=True,
        base=1000000.0,
    ),
    "lfm3": Type(  # half of its layers have the convolution, over seven tokens; a norm before and behind each part, and a gate for each head
        "Lfm3ForCausalLM",
        must={"conv_L_cache": 7, "conv_bias": (False, None), "use_sandwich_norm": (True, None), "use_attention_gate": (True, None)},
        config={"qk_norm": "before", "head_gates": True, "extra_norms": True},
        tensors={**LFM, "attn_post_norm": "post_operator_norm.weight", "ffn_post_norm": "post_ffn_norm.weight", "head_gate": "self_attn.gate_proj.weight"},
        mixed=SHORT,
        other=CONVOLUTION,
        sizes={"norm_eps": "norm_eps"},
        ways=("default",),
        window=256,
        near=True,
        tied=True,
    ),
}
TYPES["qwen3_5_moe_text"] = replace(  # the same layers; behind each stand routed experts and, beside them, a dense part with a gate
    TYPES["qwen3_5_text"],
    name="Qwen3_5MoeForCausalLM", sizes={"ffn": "shared_expert_intermediate_size"},
    keys=TYPES["qwen3_5_text"].keys + " moe_intermediate_size num_experts num_experts_per_tok output_router_logits",
    tensors={
        "gate": "mlp.shared_expert.gate_proj.weight", "up": "mlp.shared_expert.up_proj.weight", "down": "mlp.shared_expert.down_proj.weight",
        "shared_gate": "mlp.shared_expert_gate.weight", "expert_router": "mlp.gate.weight",
    },
)
delta_moe = TYPES["qwen3_5_moe_text"]
TYPES["qwen3_next"] = replace(
    delta_moe, name="Qwen3NextForCausalLM", sizes={}, begin={}, others=("mtp.",),
    keys=delta_moe.keys + " shared_expert_intermediate_size decoder_sparse_step mlp_only_layers norm_topk_prob",
    must={k: v for k, v in delta_moe.must.items() if k != "mlp_only_layers"},
    only={"use_sliding_window": (False, None), "sliding_window": (None,)},
    tensors={k: delta_moe.tensors[k] for k in ("shared_gate", "expert_router")},
    other={k: v for k, v in delta_moe.other.items() if k not in ("channels", "z", "a", "b")},
    rope=("partial_rotary_factor",),
)
TYPES["lfm2_moe"] = replace(
    TYPES["lfm2"], name="Lfm2MoeForCausalLM",
    keys="num_dense_layers num_experts num_experts_per_tok moe_intermediate_size routed_scaling_factor output_router_logits",
    must={"conv_L_cache": 3, "conv_bias": False, "use_expert_bias": True, "norm_topk_prob": True},
    only={"sliding_window": (None,), "use_sliding_window": (False, None), "mlp_hidden_act": ("silu",)},
    tensors=TYPES["lfm2"].tensors | {"expert_router": "feed_forward.gate.weight", "expert_bias": "feed_forward.expert_bias"},
)
TYPES["minicpm5_moe"] = Type(
    "MiniCPM5MoeForCausalLM",
    "n_routed_experts n_shared_experts num_experts_per_tok moe_intermediate_size first_k_dense_replace mlp_layer_types "
    "n_group topk_group norm_topk_prob routed_scaling_factor use_gated_attention",
    tensors={"expert_router": "mlp.gate.weight", "expert_bias": "mlp.gate.e_score_correction_bias"},
    config={"channel_gates": True}, by_head=("q", "channel_gate"), ways=("default",), head_dim=128, base=5_000_000.,
    only={"sliding_window": (None,), "use_sliding_window": (False, None), "max_window_layers": (None,),
          "output_router_logits": (False,), "mlp_hidden_act": ("silu",), "scoring_func": ("sigmoid",)},
)

TYPES["dory2"] = Type("Dory2ForCausalLM", looped.KEYS)
TYPES |= {kind: Type(**entry) for kind, entry in (hf_experts.TYPES | laguna.TYPES | hf_latent.TYPES | hf_corrected.TYPES).items()}
TYPES["flint"] = Type(
    "FlintForCausalLM",
    "decoder_sparse_step mlp_only_layers moe_intermediate_size no_rope_layer_indices num_experts num_experts_per_tok "
    "output_router_logits router_aux_loss_coef shared_expert_intermediate_size",
    only={"use_sliding_window": (True,), "max_window_layers": (None,), "norm_topk_prob": (True,),
          "router_score_function": ("sigmoid",), "softmax_type": ("learnable",)},
    config={"qk_norm": "before", "sinks": True, "activation_note": "fp32"},
    tensors={"sinks": "self_attn.sinks", "expert_router": "mlp.gate.weight"},
    ways=("default",), near=True, base=10000.,
)

TYPES[bailing.KIND] = bailing.description(Type)
TYPES[olmicro.KIND] = olmicro.description(Type)
TYPES["spark2_5"] = Type(
    "Spark2_5ForCausalLM",
    must={"headwise_attn_output_gate": True},
    only={"hidden_act": ("gelu",), "gate_attn_act_mode": ("sigmoid",), "use_cache": (True,),
          "rope_scaling": (None,), "rope_theta": (None,), "use_sliding_window": (None,), "max_window_layers": (None,)},
    config={"head_gates": True, "activation": "gelu"},
    tensors={"embed": "model.embedding.weight", "head_gate": "self_attn.g_proj.weight", "o": "self_attn.out_proj.weight"},
    joined={"qkv": "self_attn.q_k_v_proj.weight"},
    same={"num_key_value_heads": "num_attention_heads"}, near=True, ways=("default",),
)

TYPES["aion_instruct"] = Type(
    "AionInstructForCausalLM", config={"qk_norm": "before"}, ways=("default", "yarn"), near=True, tied=True,
    only={"use_sliding_window": (None,), "max_window_layers": (None,)},
)

# Paired decoders and models with a schedule of single blocks.
HYBRIDS = small_hybrids.types(Type)
DECODERS = TYPES | HYBRIDS | classic.types(Type)
DECODERS[granite.PLAIN] = Type("GraniteMoeForCausalLM", GRANITE, tensors={"expert_router": granite.ROUTER}, loader=granite.config)
DECODERS[ocr.TEXT] = Type("DeepseekV2ForCausalLM", tensors=hf_experts.ROUTER | ocr.ROUTER, loader=ocr.configuration)
DECODERS[inkling.KIND] = Type("Inkling2LoopForCausalLM", loader=inkling.settings)
DECODERS[sage.KIND] = Type("SageNCPForCausalLM", loader=sage.config, output_bits=8)
DECODERS["nemotron_h"] = Type(
    "NemotronHForCausalLM", loader=nemotron.config,
    begin={"model.": "backbone."}, tensors={"embed": "backbone.embeddings.weight"}, others=("mtp.",),
)

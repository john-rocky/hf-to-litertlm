"""The dense Spark-X2.5/2.6 DSpark checkpoint, before the common DSpark checks."""
from .draft_parent import DIGESTS
from .draft_settings import check, positive_float
from .given import opened

ARCH = "SparkX25DSparkDraftModel"
MODEL = "sparkx25_dspark"
MAX_PROPOSALS = 7

# Keep only settings understood by the flat DSpark reader. In particular these
# dense checkpoints serialize unused router and latent-attention dimensions.
COMMON = set("""
architectures model_type hidden_size vocab_size num_hidden_layers num_attention_heads num_key_value_heads
head_dim intermediate_size rms_norm_eps hidden_act attention_bias mlp_bias tie_word_embeddings
mask_token_id target_layer_ids target_hidden_size target_vocab_size markov_rank markov_head_type draft_vocab_size
target_model base_model_name_or_path target_revision speculators_config prediction_tokens verified_anchor_tokens
sample_from_anchor is_causal use_sliding_window attention_mode use_cache
""".split()) | DIGESTS
SPECIFIC = set("""
dspark_block_size dspark_sliding_window sliding_window draft_layer_types num_draft_layers num_target_layers
target_num_hidden_layers fc_norm headwise_attn_output_gate gate_attn_act_mode rope_interleave
rope_theta rope_parameters gqa_rope_theta gqa_partial_rotary_factor max_position_embeddings
num_experts n_shared_experts mla_use_output_gate q_lora_rank moe_intermediate_size shared_expert_intermediate_size
is_encoder_decoder
""".split())
UNUSED = set("""
_name_or_path _torchspec_version dtype torch_dtype transformers_version attention_dropout initializer_range
bos_token_id eos_token_id pad_token_id chunk_size_feed_forward id2label label2id output_attentions output_hidden_states
problem_type return_dict enable_confidence_head confidence_head_with_markov
kv_lora_rank qk_nope_head_dim qk_rope_head_dim v_head_dim moe_hidden_act num_experts_per_tok
router_aux_loss_alpha router_aux_loss_exact_chunk router_aux_loss_layer_reduction router_aux_loss_type
router_balanced_group_topk router_enable_expert_bias router_input_jitter_eps router_num_groups
router_score_function router_topk_scaling_factor
""".split())


def recognized(s):
    return s.get("model_type") == MODEL or s.get("architectures") == [ARCH]


def fields(values, allowed, prefix=""):
    if extra := sorted(values.keys() - allowed):
        check(False, prefix + extra[0], "is unsupported for Spark DSpark")


def rotation(s):
    rope = s.get("rope_parameters")
    check(isinstance(rope, dict), "rope_parameters", "must be an object")
    fields(rope, {"rope_type", "rope_theta", "full_attention", "sliding_attention"}, "rope_parameters.")
    check(rope.get("rope_type", "default") == "default", "rope_parameters.rope_type", "must be default")
    for kind in ("sliding_attention", "full_attention"):
        if kind == "full_attention" and kind not in rope:
            continue
        name = "rope_parameters." + kind
        part = rope.get(kind)
        check(isinstance(part, dict), name, "must be an object")
        fields(part, {"partial_rotary_factor", "rope_theta"}, name + ".")
        check(positive_float(part.get("rope_theta")), name + ".rope_theta", "must be positive and finite in 32 bits")
        share = part.get("partial_rotary_factor")
        check(positive_float(share) and share <= 1, name + ".partial_rotary_factor", "must be in (0, 1]")
    sliding = rope["sliding_attention"]
    theta = sliding["rope_theta"]
    for prefix, section, key in (("", s, "gqa_rope_theta"), ("", s, "rope_theta"), ("rope_parameters.", rope, "rope_theta")):
        value = section.get(key, theta)
        check(positive_float(value) and value == theta, prefix + key, "disagrees with rope_parameters.sliding_attention.rope_theta")
    share = s.get("gqa_partial_rotary_factor", 1)
    check(positive_float(share) and share == 1, "gqa_partial_rotary_factor", "must be one")
    check(sliding["partial_rotary_factor"] == 1, "rope_parameters.sliding_attention.partial_rotary_factor", "must be one")
    # The name misleads: the makers' own runtime turns channels i and i + D / 2 together, as in the target model.
    check(s.get("rope_interleave") is True, "rope_interleave", "must be true")
    return dict(rope_parameters=sliding.copy(), rope_theta=theta, rope_is_neox_style=True)


def settings(s, language):
    fields(s, COMMON | SPECIFIC | UNUSED)
    check(s.get("architectures") == [ARCH], "architectures", f"must name {ARCH}")
    check(s.get("model_type") == MODEL, "model_type", f"must be {MODEL}")
    for key, wanted in (("gate_attn_act_mode", "sigmoid"), ("hidden_act", "gelu"), ("markov_head_type", "vanilla")):
        check(s.get(key) == wanted, key, f"must be {wanted}")
    for key in ("fc_norm", "headwise_attn_output_gate"):
        check(s.get(key) is True, key, "must be true")
    for key in ("attention_bias", "mlp_bias", "mla_use_output_gate", "is_encoder_decoder", "tie_word_embeddings"):
        check(s.get(key, False) is False, key, "must be false")
    for key in ("num_experts", "n_shared_experts"):
        value = s.get(key, 0)
        check(type(value) is int and value == 0, key, "must be zero for a dense draft")
    for key in ("q_lora_rank", "moe_intermediate_size", "shared_expert_intermediate_size"):
        check(s.get(key) is None, key, "must be null")
    for key in ("num_hidden_layers", "num_draft_layers", "num_target_layers", "target_num_hidden_layers",
                "dspark_block_size", "markov_rank", "sliding_window", "dspark_sliding_window"):
        check(type(s.get(key)) is int and 0 < s[key] < 2**31, key, "needs a positive 32-bit integer")
    for key in ("hidden_size", "markov_rank"):
        check(type(s.get(key)) is int and s[key] > 0 and not s[key] % 2, key, "needs an even width for four-bit rows")
    ffn = s.get("intermediate_size")
    check(type(ffn) is int and ffn > 0 and not ffn % 4, "intermediate_size", "must be a multiple of four for the GPU GELU gate")
    width = s.get("head_dim")
    check(type(width) is int and width >= 8 and not width % 8, "head_dim", "must be a multiple of eight for GPU rotation")
    check(s["num_draft_layers"] == s["num_hidden_layers"], "num_draft_layers", "disagrees with num_hidden_layers")
    kinds = s.get("draft_layer_types")
    check(isinstance(kinds, list) and len(kinds) == s["num_hidden_layers"] and all(k == "sliding_attention" for k in kinds),
          "draft_layer_types", "needs one sliding_attention per draft layer")
    check(s["sliding_window"] == s["dspark_sliding_window"], "dspark_sliding_window", "disagrees with sliding_window")
    taps, depth = s.get("target_layer_ids"), s["target_num_hidden_layers"]
    check(isinstance(taps, list) and all(type(i) is int and 0 <= i < depth for i in taps),
          "target_layer_ids", "must index outputs below target_num_hidden_layers")
    check(len(taps) == s["num_target_layers"], "num_target_layers", "must count the entries in target_layer_ids")
    if language:
        check(depth == language.layers, "target_num_hidden_layers", f"must match OLD ({language.layers})")
    check(s.get("draft_vocab_size", s.get("vocab_size")) == s.get("vocab_size"), "draft_vocab_size", "must equal vocab_size")
    if "max_position_embeddings" in s:
        n = s["max_position_embeddings"]
        check(type(n) is int and n > 0 and (not language or n >= opened(language.cache)), "max_position_embeddings", "must cover the target context")
    normalized = {k: v for k, v in s.items() if k in COMMON}
    return normalized | rotation(s) | dict(num_target_layers=depth, layer_types=kinds, sliding_window=s["dspark_sliding_window"],
                                          block_size=s["dspark_block_size"])

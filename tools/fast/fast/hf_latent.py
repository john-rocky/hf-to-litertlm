"""Read the dimensions and routing rules of attention with a compressed cache."""
import math

from . import fp8
from .errors import Refused
from .hf_rotation import check_number, decoder_rope
from .record import ExpertConfig, Latent, Mixture

CLASSES = {"deepseek_v2": "DeepseekV2ForCausalLM", "glm4_moe_lite": "Glm4MoeLiteForCausalLM", "deepseek_v3": "DeepseekV3ForCausalLM",
           "mistral4": "Mistral4ForCausalLM"}
KEYS = """q_lora_rank kv_lora_rank qk_nope_head_dim qk_rope_head_dim v_head_dim rope_interleave
    n_routed_experts n_shared_experts num_experts_per_tok moe_intermediate_size n_group topk_group
    first_k_dense_replace mlp_layer_types routed_scaling_factor norm_topk_prob num_nextn_predict_layers
    aux_loss_alpha seq_aux ep_size moe_layer_freq scoring_func topk_method partial_rotary_factor qk_head_dim original_max_position_embeddings output_router_logits"""
TENSORS = dict(qa="self_attn.q_a_proj.weight", qb="self_attn.q_b_proj.weight",
               kv="self_attn.kv_a_proj_with_mqa.weight", kb="self_attn.kv_b_proj.weight",
               qn="self_attn.q_a_layernorm.weight", kn="self_attn.kv_a_layernorm.weight",
               expert_router="mlp.gate.weight", expert_bias="mlp.gate.e_score_correction_bias")
TYPES = {kind: dict(name=name, keys=KEYS, tensors=TENSORS, ways=("default", "yarn"), base=10000.)
         for kind, name in CLASSES.items()}
CODE = {"deepseek_v2": {"AutoConfig": "configuration_deepseek.DeepseekV2Config",
                        "AutoModel": "modeling_deepseek.DeepseekV2Model",
                        "AutoModelForCausalLM": "modeling_deepseek.DeepseekV2ForCausalLM"},
        "deepseek_v3": {"AutoConfig": "configuration_deepseek.DeepseekV3Config",
                        "AutoModel": "modeling_deepseek.DeepseekV3Model",
                        "AutoModelForCausalLM": "modeling_deepseek.DeepseekV3ForCausalLM"}}


def supported(outer):
    c = outer.get("text_config") or outer
    if c.get("model_type") not in TYPES:
        return
    reasons = []
    defaults = (8, 4) if c["model_type"] == "deepseek_v3" else (1, 1)
    groups = c.get("n_group", defaults[0]), c.get("topk_group", defaults[1])
    if any(type(x) is not int or x != 1 for x in groups):
        reasons.append("expert groups (n_group and topk_group must equal one)")
    if (outer.get("quantization_config") or c.get("quantization_config")) and not fp8.supported(outer):
        reasons.append("FP8 or other rounded weights (check quantization_config, fmt, activation_scheme and weight_block_size)")
    if reasons:
        raise Refused("This tool cannot convert " + " and ".join(reasons) + ".")


def defaults(c):
    kind = c.get("model_type")
    if kind not in TYPES:
        return c
    fields = ("num_hidden_layers hidden_size intermediate_size vocab_size num_attention_heads max_position_embeddings "
              "kv_lora_rank qk_nope_head_dim v_head_dim n_routed_experts num_experts_per_tok moe_intermediate_size rms_norm_eps")
    sizes = {
        "deepseek_v2": (30, 4096, 11008, 102400, 32, 2048, 512, 128, 128, None, None, 1407, 1e-6),
        "deepseek_v3": (61, 7168, 18432, 129280, 128, 4096, 512, 128, 128, 256, 8, 2048, 1e-6),
        "glm4_moe_lite": (47, 2048, 10240, 154880, 20, 202752, 512, 192, 256, 64, 4, 1536, 1e-5),
        "mistral4": (36, 4096, 12288, 131072, 32, 1048576, 256, 64, 128, 128, 4, 2048, 1e-6),
    }
    values = dict(zip(fields.split(), sizes[kind], strict=True))
    values["num_key_value_heads"] = values["num_attention_heads"]
    c = dict(c)
    aliases = {"num_local_experts": "n_routed_experts"}
    if kind == "deepseek_v2":
        values.update(n_shared_experts=None, first_k_dense_replace=0, routed_scaling_factor=1., norm_topk_prob=False)
    if kind == "deepseek_v3":
        aliases["num_mtp_layers"] = "num_nextn_predict_layers"
        values["num_nextn_predict_layers"] = 1
    if kind == "glm4_moe_lite":
        aliases["head_dim"] = "qk_rope_head_dim"
    for key, target in aliases.items():
        if key in c and c.setdefault(target, c[key]) != c.pop(key):
            raise Refused(f"Check {key} against {target}.")
    c = values | {"qk_rope_head_dim": 64} | c
    if kind != "glm4_moe_lite":
        if c["num_key_value_heads"] is None:
            c["num_key_value_heads"] = c["num_attention_heads"]
        if c.get("rope_interleave", True) is None:
            c["rope_interleave"] = False
    return c


def configuration(c, context, *, kimi=False):
    from .hf_config import check, choose_context, final_context, limits, one_rotation
    from .hf_decoder import expert_counts

    supported(c)
    c = defaults(unwrapped(c))
    check(c)
    kind = c["model_type"]
    mistral, v2 = kind == "mistral4", kind == "deepseek_v2"
    sizes = "num_hidden_layers hidden_size intermediate_size vocab_size num_attention_heads max_position_embeddings"
    for key in (sizes + " kv_lora_rank qk_nope_head_dim qk_rope_head_dim v_head_dim num_key_value_heads n_routed_experts num_experts_per_tok moe_intermediate_size").split():
        if type(c.get(key)) is not int or c[key] < 1:
            raise Refused(f"Give a positive integer for {key}.")
    expert_counts(c)
    n, h, f, vocab, heads, _ = (c[key] for key in sizes.split())
    rank = 1024 if mistral else 1536 if v2 or kind == "deepseek_v3" else 768
    a = Latent(c.get("q_lora_rank", rank), c["kv_lora_rank"], c["qk_nope_head_dim"], c["v_head_dim"],
               c.get("rope_interleave", True))
    r, shared = c["qk_rope_head_dim"], c.get("n_shared_experts", 1)
    if c["num_key_value_heads"] != heads:
        raise Refused("Use num_key_value_heads equal to num_attention_heads for expanded keys.")
    head = r + a.plain if mistral else r
    for key, width in (("head_dim", head), ("qk_head_dim", r + a.plain)):
        if type(c.get(key, width)) is not int or c.get(key, width) != width or r % 2:
            raise Refused(f"Check {key} against qk_rope_head_dim and qk_nope_head_dim.")
    layers = c.get("layer_types")
    if layers is not None and (not isinstance(layers, list) or len(layers) != n or any(t not in ("full_attention", "attention") for t in layers)):
        raise Refused("Use only full attention in layer_types.")
    eps = c.get("rms_norm_eps")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise Refused("Give a positive finite rms_norm_eps.")
    ahead = c.get("num_nextn_predict_layers", 0)
    if ahead is not None and (type(ahead) is not int or ahead < 0):
        raise Refused("Give a nonnegative num_nextn_predict_layers.")
    if a.query is not None and (type(a.query) is not int or a.query <= 0):
        raise Refused("Give a positive q_lora_rank or null.")
    if shared is None and (v2 or kimi):
        shared = 0
    elif type(shared) is not int or shared <= 0:
        raise Refused("Give a positive integer for n_shared_experts.")
    if type(a.interleave) is not bool:
        raise Refused("Give true or false for rope_interleave.")
    fixed = dict(scoring_func="softmax" if mistral or v2 else "sigmoid")
    every = c.get("moe_layer_freq", 1)
    method = c.get("topk_method", "greedy" if v2 else "noaux_tc")
    normalize = c.get("norm_topk_prob", True)
    if v2 or kimi:
        if type(every) is not int or every < 1:
            raise Refused("Give a positive integer for moe_layer_freq.")
        if method not in ("greedy", "group_limited_greedy" if v2 else "noaux_tc"):
            raise Refused("Check topk_method for this decoder.")
        if type(normalize) is not bool:
            raise Refused("Give true or false for norm_topk_prob.")
        normalize = normalize and c["num_experts_per_tok"] > 1
        if v2:
            fixed.update(rope_interleave=True, num_nextn_predict_layers=0, ep_size=1)
    else:
        fixed.update(moe_layer_freq=1, topk_method="noaux_tc", norm_topk_prob=True)
    for key, wanted in fixed.items():
        value = c.get(key, wanted)
        if type(value) is not type(wanted) or value != wanted:
            raise Refused(f"Use {key} equal to {str(wanted).lower()}.")
    if c.get("sliding_window") or c.get("use_sliding_window"):
        raise Refused("Use full attention without sliding_window or use_sliding_window.")
    first = c.get("first_k_dense_replace", 0 if mistral else 3 if kind == "deepseek_v3" else 1)
    if type(first) is not int or not 0 <= first <= n:
        raise Refused("Check first_k_dense_replace against the layer count.")
    schedule = ["sparse" if i >= first and i % every == 0 else "dense" for i in range(n)]
    given = c.get("mlp_layer_types")
    if given is not None and (kind != "glm4_moe_lite" or "first_k_dense_replace" in c) and given != schedule:
        raise Refused("first_k_dense_replace and mlp_layer_types disagree.")
    if kind == "glm4_moe_lite":
        schedule = given if given is not None else ["dense"] + ["sparse"] * (n - 1)
    if not isinstance(schedule, list) or len(schedule) != n or any(x not in ("dense", "sparse") for x in schedule):
        raise Refused("List dense or sparse for every layer in mlp_layer_types.")
    routed = tuple(i for i, t in enumerate(schedule) if t == "sparse")
    total = c.get("routed_scaling_factor", 1 if mistral else 1.8 if kind == "glm4_moe_lite" else 2.5)
    if not routed:
        raise Refused("Use at least one sparse layer in mlp_layer_types and first_k_dense_replace.")
    if not (v2 and normalize) and (type(total) not in (int, float) or not 0 < total <= 3.4028234663852886e38):
        raise Refused("Give a positive finite routed_scaling_factor.")
    if mistral and total != 1:
        raise Refused("Use a routed_scaling_factor of one with softmax routing.")
    rule = {} if mistral or v2 else dict(shares="sigmoid", bias=True, direct=True, total=total)
    if kimi:
        rule = dict(shares="sigmoid", bias=method == "noaux_tc")
        rule["total" if normalize else "share_scale"] = total
    if v2 and not normalize:
        rule = dict(shares="all", share_scale=total)
    if v2:
        # Only the nested length reaches the YaRN constructor.
        c.pop("original_max_position_embeddings", None)
    rope = decoder_rope(c)
    if mistral and c.get("rope_parameters") is None and not c.get("rope_scaling"):
        rope.update(rope_type="yarn", factor=128., original_max_position_embeddings=8192,
                    mscale=1., mscale_all_dim=1., llama_4_scaling_beta=.1, rope_theta=10000.)
    elif rope.get("mscale_all_dim") and rope.get("rope_type") == "yarn":
        raw = c.get("rope_scaling") or c.get("rope_parameters")
        if raw.get("factor") is None:
            raise Refused("Give a YaRN factor for mscale_all_dim.")
    if mistral and (rope.get("rope_type") != "yarn" or "llama_4_scaling_beta" not in rope):
        raise Refused("Mistral needs YaRN rope_type and llama_4_scaling_beta.")
    fraction = rope.pop("partial_rotary_factor", c.get("partial_rotary_factor", r / head))
    if type(fraction) not in (int, float) or not 0 < fraction <= 1 or int(head * fraction) != r:
        raise Refused("Check partial_rotary_factor against qk_rope_head_dim.")
    if v2 and rope.get("rope_type") == "yarn":
        if extra := rope.keys() & {"attention_factor", "llama_4_scaling_beta", "truncate"}:
            raise Refused(f"Omit {min(extra)} for DeepSeek-V2 YaRN.")
        for key in ("beta_fast", "beta_slow"):
            check_number(key, rope.get(key, 1))
        # The reference divides the two gains even if one of the multipliers is zero.
        for key in ("mscale", "mscale_all_dim"):
            check_number(key, rope.get(key, 0), zero=True)
        bump = .1 * math.log(max(1., rope["factor"]))
        rope["attention_factor"] = (1 + bump * rope.get("mscale", 1)) / (1 + bump * rope.get("mscale_all_dim", 0))
    turns = one_rotation(c, rope, r)
    before = rope.get("original_max_position_embeddings", 8192)
    if mistral and isinstance(context, int) and context > before:
        raise Refused(f"Use at most {before:,} positions for this original_max_position_embeddings.")
    bounds = limits(c, before if mistral else turns.longest)
    cache = choose_context(context, bounds)
    scale = (a.plain + r) ** -.5
    factor = rope.get("factor", 1)
    if factor > 1:
        scale *= (1 + .1 * rope.get("mscale_all_dim", 0) * math.log(factor)) ** 2
    check_number("mscale_all_dim and factor", scale)
    try:
        m = Mixture(c["n_routed_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"], **rule)
        result = ExpertConfig(n, h, heads, 1, a.rank + r, f, vocab, cache, turns.base, c["rms_norm_eps"],
                              turned=r, latent=a, q_scale=scale, frequencies=turns.frequencies, rope_gain=turns.gain,
                              mixture=m, expert_layers=routed, shared_layers=routed if shared else (),
                              shared_width=m.width * shared,
                              activation_note="fp32")  # in 16 bits a GPU lost words after prompts of 600 tokens
    except (KeyError, ValueError, TypeError) as why:
        raise Refused(f"Check the latent decoder settings ({why}).") from None
    return final_context(result, context, min(bounds)[0])


def unwrapped(outer):
    """FP8 scales are handled with the matrices, outside the decoder settings."""
    if not fp8.supported(outer):
        return outer
    c = dict(outer)
    c.pop("quantization_config", None)
    if c.get("text_config"):
        c["text_config"] = dict(c["text_config"])
        c["text_config"].pop("quantization_config", None)
    return c

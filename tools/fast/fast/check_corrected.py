"""Read the four corrected routers and their attention settings from the checkpoint."""
from . import check_fp8, check_rotation
from .errors import Refused
from .given import largest_room
from .record import ExpertConfig, Mixture


# Class, depth, residual width, query and KV heads, vocabulary, positions, epsilon.
KINDS = {
    "glm4_moe": ("Glm4MoeForCausalLM", 46, 4096, 96, 8, 151552, 131072, 1e-5),
    "solar_open": ("SolarOpenForCausalLM", 48, 4096, 64, 8, 196608, 131072, 1e-5),
    "dots1": ("Dots1ForCausalLM", 62, 4608, 32, 32, 152064, 2048, 1e-6),
    "minimax_m2": ("MiniMaxM2ForCausalLM", 62, 3072, 48, 8, 200064, 196608, 1e-6),
}
AHEAD = ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_hidden_layers", "mtp_transformer_layers")


def positive(key, value):
    if type(value) is not int or value < 1:
        raise Refused(f"Give the original a positive integer for {key}.")
    return value


def prediction_layers(c):
    kind = c["model_type"]
    n = positive("num_hidden_layers", c.get("num_hidden_layers", KINDS[kind][1]))
    counts = {key: c[key] for key in AHEAD if c.get(key) is not None}
    for key, value in counts.items():
        if type(value) is not int or value < 0:
            raise Refused(f"Check {key} in the original.")
    if kind == "glm4_moe" and {"num_mtp_layers", "num_nextn_predict_layers"} <= c.keys() and c["num_mtp_layers"] != c["num_nextn_predict_layers"]:
        raise Refused("The original num_nextn_predict_layers and num_mtp_layers disagree.")
    return range(n, n + max(counts.values(), default=int(kind == "glm4_moe")))


def validate(c):
    from .check_checkpoint import ALIASES, METADATA, OFF, OPTIONS

    kind = c["model_type"]
    if c.get("architectures") != [KINDS[kind][0]]:
        raise Refused(f"Check architectures in the original {kind}.")
    if check_fp8.layout(c) is False:
        raise Refused("Check quantization_config for FP8 weight_block_size, fmt and activation_scheme.")
    known = (METADATA | OPTIONS | OFF) - {"num_experts", "mlp_layer_types", "router_aux_loss_coef", "moe_intermediate_size"}
    known.update(("architectures", "n_group", "topk_group", "use_qk_norm", "use_mtp", "quantization_config", "num_mtp_modules", *AHEAD))
    mapping = {}
    if kind == "minimax_m2":
        known.update("qk_norm_type rotary_dim scoring_func shared_intermediate_size use_routing_bias attn_type_list "
                     "router_aux_loss_coef router_jitter_noise num_experts".split())
        mapping = dict(AutoConfig="configuration_minimax_m2.MiniMaxM2Config",
                       AutoModelForCausalLM="modeling_minimax_m2.MiniMaxM2ForCausalLM")
    else:
        known.update("first_k_dense_replace moe_intermediate_size n_shared_experts n_routed_experts routed_scaling_factor".split())
        if kind == "dots1":
            known.update(("scoring_func", "topk_method", "moe_layer_freq"))
    for key in c.keys() - known:
        value = c[key]
        if key in ALIASES and value == c.get(ALIASES[key]):
            continue
        if key == "auto_map" and isinstance(value, dict):
            code = {k: v for k, v in value.items() if k != "AutoTokenizer"}
            if not code or code == mapping:
                continue
        if value is not None:
            raise Refused(f"Check the unsupported setting {key} in the original.")
    prediction_layers(c)
    for key in OFF - {"attention_bias"}:
        if c.get(key) not in (None, False):
            raise Refused(f"Check {key} in the original.")
    for key in ("n_group", "topk_group"):
        if positive(key, c.get(key, 1)) != 1:
            raise Refused(f"The original uses grouped routing with {key}.")
    fixed = dict(hidden_act="silu")
    if kind == "dots1":
        fixed.update(attention_bias=False, use_qk_norm=True, scoring_func="sigmoid", topk_method="noaux_tc", moe_layer_freq=1)
    if kind == "solar_open":
        fixed.update(use_qk_norm=False)
    if kind == "minimax_m2":
        fixed.update(qk_norm_type="per_layer", scoring_func="sigmoid", shared_intermediate_size=0,
                     use_qk_norm=True, use_routing_bias=True, attention_bias=False, norm_topk_prob=True)
    for key, value in fixed.items():
        if c.get(key, value) != value:
            raise Refused(f"Check {key} for the original {kind}.")
    for key in ("attention_bias", "tie_word_embeddings", "use_qk_norm", "norm_topk_prob"):
        if kind == "dots1" and key == "norm_topk_prob" and c.get(key) is None:
            continue
        if type(c.get(key, False)) is not bool:
            raise Refused(f"Check {key} in the original.")


def windows(c, layers, context):
    dots = c["model_type"] == "dots1"
    window = c.get("sliding_window", 4096 if dots else None)
    if not dots and (window or c.get("use_sliding_window") or c.get("max_window_layers")):
        raise Refused("Check sliding_window for full attention.")
    if window is not None:
        positive("sliding_window", window)
    types = c.get("layer_types")
    if types is None:
        first = c.get("max_window_layers", 62)
        if window and (type(first) is not int or first < 0):
            raise Refused("Check max_window_layers in the original.")
        active = tuple(range(first, layers)) if window else ()
    else:
        if not isinstance(types, list) or len(types) != layers or any(t not in ("sliding_attention", "full_attention") for t in types):
            raise Refused("Check layer_types in the original.")
        active = tuple(i for i, name in enumerate(types) if name == "sliding_attention")
        if active and not window:
            raise Refused("Give sliding_window for the original layer_types.")
    return (window, active) if active and window < largest_room(context) else (0, ())


def routing(c, layers):
    kind = c["model_type"]
    dots, mini = kind == "dots1", kind == "minimax_m2"
    name, alias = ("num_local_experts", "num_experts") if mini else ("n_routed_experts", "num_local_experts")
    count = c.get(name, c.get(alias, 256 if mini else None if dots else 128))
    if c.get(alias, count) != count:
        raise Refused(f"Check {alias} against {name}.")
    chosen = positive("num_experts_per_tok", c.get("num_experts_per_tok", None if dots else 8))
    positive(name, count)
    if count % 4 or chosen > count:
        raise Refused(f"Check {name} and num_experts_per_tok for the original experts.")
    prefix = 0 if mini or kind == "solar_open" else c.get("first_k_dense_replace", int(not dots))
    if type(prefix) is not int or prefix not in range(layers):
        raise Refused("Check first_k_dense_replace against num_hidden_layers.")
    if mini:
        width = positive("intermediate_size", c.get("intermediate_size", 1536))
        shared, factor = 0, 1.
    else:
        width = positive("moe_intermediate_size", c.get("moe_intermediate_size", 1280 if kind == "solar_open" else 1408))
        shared = width * positive("n_shared_experts", c.get("n_shared_experts", None if dots else 1))
        factor = check_rotation.number("routed_scaling_factor", c.get("routed_scaling_factor", 1.))
    if factor > 3.4028234663852886e38:
        raise Refused("Check routed_scaling_factor in the original.")
    dense = width if mini or kind == "solar_open" else positive("intermediate_size", c.get("intermediate_size", 10944))
    normalize = bool(c.get("norm_topk_prob", not dots))
    mix = Mixture(count, chosen, width, "sigmoid", bias=True, direct=normalize,
                  total=factor if normalize else 0., share_scale=1. if normalize else factor)
    return mix, tuple(range(prefix, layers)), dense, shared


def dimensions(c, context):
    validate(c)
    kind = c["model_type"]
    _, n, hidden, heads, kv, vocab, limit, eps = KINDS[kind]
    layers = positive("num_hidden_layers", c.get("num_hidden_layers", n))
    if "attn_type_list" in c and c["attn_type_list"] != [1] * layers:
        raise Refused("Check attn_type_list in the original.")
    hidden = positive("hidden_size", c.get("hidden_size", hidden))
    heads = positive("num_attention_heads", c.get("num_attention_heads", heads))
    kv = c.get("num_key_value_heads", kv)
    if kind == "dots1" and kv is None:
        kv = heads
    if heads % positive("num_key_value_heads", kv):
        raise Refused("Check num_key_value_heads against num_attention_heads.")
    width = c.get("head_dim", 128 if kind in ("solar_open", "minimax_m2") else None)
    width = positive("head_dim", hidden // heads if width is None else width)
    if context != 1 and context in (width, kv):
        raise Refused(f"{context} is also a size of this model, so try --context {context + 4}.")
    vocab = positive("vocab_size", c.get("vocab_size", vocab))
    eps = check_rotation.number("rms_norm_eps", c.get("rms_norm_eps", eps))
    c = dict(c, max_position_embeddings=positive("max_position_embeddings", c.get("max_position_embeddings", limit)))
    rope = check_rotation.parameters(c)
    fraction = rope.get("partial_rotary_factor", c.get("partial_rotary_factor", .5 if kind == "glm4_moe" else 1.))
    if c.get("rotary_dim") is not None:
        r = positive("rotary_dim", c["rotary_dim"])
        if r > width or r % 2 or rope.get("partial_rotary_factor", r / width) != r / width:
            raise Refused("Check rotary_dim against head_dim and partial_rotary_factor.")
        fraction = r / width
    if "partial_rotary_factor" in c and c["partial_rotary_factor"] is None:
        raise Refused("Check partial_rotary_factor in the original.")
    check_rotation.number("partial_rotary_factor", fraction)
    if fraction > 1 or kind in ("solar_open", "dots1") and fraction != 1:
        raise Refused("Check partial_rotary_factor in the original.")
    turned = int(width * fraction)
    if not turned or turned % 2:
        raise Refused("Check head_dim and partial_rotary_factor in the original.")
    rotation = check_rotation.rotation(c, rope, turned, context)
    window, local = windows(c, layers, context)
    mix, sparse, dense, shared = routing(c, layers)
    norm = "whole" if kind == "minimax_m2" else "before" if c.get("use_qk_norm", kind == "dots1") else "none"
    return ExpertConfig(layers, hidden, heads, kv, width, dense, vocab, context, rotation.base, eps,
                        qkv_bias=c.get("attention_bias", False), qk_norm=norm, window=window, window_layers=local,
                        expert_layers=sparse, mixture=mix, shared_layers=sparse if shared else (), shared_width=shared,
                        turned=turned % width, frequencies=rotation.frequencies, rope_gain=rotation.gain)

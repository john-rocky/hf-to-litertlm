"""The schedules, gates and rotations of the published Laguna decoders."""
from . import check_rotation
from .errors import Refused
from .given import largest_room
from .record import ExpertConfig, Mixture

# The class puts the correction under the gate. The published header uses
# mlp.experts.e_score_correction_bias and mlp.shared_expert.* for the shared branch.
CORRECTION = "mlp.experts.e_score_correction_bias"


def require(key, condition):
    if not condition:
        raise Refused(f"Check {key} in the original Laguna settings.")


def rotations(c, width, context):
    require("rope_theta", c.get("rope_theta") is None)
    require("original_max_position_embeddings", "original_max_position_embeddings" not in c)
    require("swa_rope_parameters", c.get("swa_rope_parameters") is None)
    require("partial_rotary_factor", c.get("partial_rotary_factor", .5) == .5)
    require("rope_parameters", isinstance(c.get("rope_parameters"), dict))
    params = check_rotation.declarations(c)
    require("rope_parameters", isinstance(params, dict) and set(params) == {"sliding_attention", "full_attention"})
    short, long = params["sliding_attention"], params["full_attention"]
    fields = {"rope_type", "rope_theta", "partial_rotary_factor"}
    yarn = {"factor", "attention_factor", "beta_fast", "beta_slow", "original_max_position_embeddings"}
    require("rope_parameters", isinstance(short, dict) and isinstance(long, dict))
    wrong = (short.keys() ^ fields) | ((long.keys() - {"truncate"}) ^ (fields | yarn))
    if wrong:
        raise Refused(f"Check {', '.join(sorted(wrong))} in the original Laguna rotation.")
    for group, way, fraction in ((short, "default", 1.), (long, "yarn", .5)):
        require("rope_type", group["rope_type"] == way)
        require("partial_rotary_factor", check_rotation.number("partial_rotary_factor", group["partial_rotary_factor"]) == fraction)
        require("rope_theta", check_rotation.rotary_number("rope_theta", group["rope_theta"]) > 1)
    for key in yarn:
        if key != "factor" or long[key] is not None:
            check_rotation.rotary_number(key, long[key])
    before = long["original_max_position_embeddings"]
    require("original_max_position_embeddings", before == int(before))
    long = dict(long, original_max_position_embeddings=int(before))
    require("beta_fast and beta_slow", long["beta_slow"] < long["beta_fast"])
    return short["rope_theta"], check_rotation.rotation(c, long, width // 2, context)


def dimensions(c, context):
    from .check_checkpoint import ALIASES, METADATA, OFF, OPTIONS

    def whole(value):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    c = dict(c)
    c["decoder_sparse_step"] = whole(c.get("decoder_sparse_step"))
    for key in ("num_attention_heads_per_layer", "mlp_only_layers"):
        if isinstance(c.get(key), list):
            c[key] = list(map(whole, c[key]))

    require("architectures", c.get("architectures") == ["LagunaForCausalLM"])
    if c.get("auto_map") is not None and c["auto_map"] != {}:
        mapping = c["auto_map"]
        expected = dict(AutoConfig="configuration_laguna.LagunaConfig", AutoModelForCausalLM="modeling_laguna.LagunaForCausalLM")
        require("auto_map", isinstance(mapping, dict) and {k: v for k, v in mapping.items() if k != "AutoTokenizer"} == expected)
    fixed = dict(gating="per-head", norm_topk_prob=True, moe_routed_scaling_factor=2.5,
                 moe_apply_router_weight_on_input=False, attention_bias=False, tie_word_embeddings=False,
                 mlp_only_layers=[0], decoder_sparse_step=1)
    for key, value in fixed.items():
        require(key, c.get(key) == value and (key == "moe_routed_scaling_factor" or type(c[key]) is type(value)))
    require("mlp_only_layers", type(c["mlp_only_layers"][0]) is int)
    require("is_causal", c.get("is_causal", True) is True)
    require("use_sliding_window", c.get("use_sliding_window") is not False)
    require("hidden_act", c.get("hidden_act", "silu") == "silu")
    cap = c.get("moe_router_logit_softcapping", 0)
    require("moe_router_logit_softcapping", type(cap) in (float, int) and cap == 0)
    for key in OFF | {"swa_attention_sink_enabled"}:
        require(key, not c.get(key))
    known = METADATA | OFF | (OPTIONS - {"num_local_experts"}) | fixed.keys() | {
        "architectures", "auto_map", "is_causal", "num_attention_heads_per_layer", "gating_types",
        "shared_expert_intermediate_size", "moe_router_logit_softcapping",
    }
    for key in c.keys() - known:
        if key in ALIASES and c[key] == c.get(ALIASES[key]):
            continue
        require(key, c[key] is None or c[key] is False or isinstance(c[key], str))
    for key in ("initializer_range", "attention_dropout", "router_aux_loss_coef", "pad_token_id", "bos_token_id", "eos_token_id"):
        require(key, not isinstance(c.get(key), (bool, str)))
    for key in ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                "intermediate_size", "vocab_size", "sliding_window", "max_position_embeddings", "num_experts",
                "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"):
        c[key] = whole(c.get(key))
        require(key, type(c[key]) is int and c[key] > 0)
    eps = check_rotation.number("rms_norm_eps", c.get("rms_norm_eps"))
    n, d, kv = c["num_hidden_layers"], c["head_dim"], c["num_key_value_heads"]
    require("head_dim", d % 16 == 0)
    require("mlp_layer_types", n > 1 and c.get("mlp_layer_types") == ["dense"] + ["sparse"] * (n - 1))
    require("gating_types", c.get("gating_types") == ["per_head"] * n)
    heads, layers = c.get("num_attention_heads_per_layer"), c.get("layer_types")
    require("num_attention_heads_per_layer", isinstance(heads, list) and len(heads) == n
            and heads[0] == c["num_attention_heads"] and all(type(x) is int and x > 0 and not x % kv for x in heads))
    require("layer_types", isinstance(layers, list) and len(layers) == n and all(isinstance(t, str) for t in layers)
            and set(layers) == {"full_attention", "sliding_attention"})
    full = tuple(i for i in range(n) if layers[i] == "full_attention")
    window = c["sliding_window"]
    local = tuple(i for i in range(n) if i not in full and largest_room(context) > window)
    theta, far = rotations(c, d, context)
    sparse = tuple(range(1, n))
    require("num_experts and num_experts_per_tok", c["num_experts"] % 4 == 0 and c["num_experts_per_tok"] <= c["num_experts"])
    mix = Mixture(c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"],
                  "sigmoid", bias=True, direct=True, total=2.5)
    return ExpertConfig(n, c["hidden_size"], heads[0], kv, d, c["intermediate_size"], c["vocab_size"],
                        context, theta, eps, heads_per_layer=tuple(heads), window=window if local else 0,
                        window_layers=local, frequency_layers=full, frequencies=far.frequencies, rope_gain=far.gain,
                        head_gates=True, head_activation="softplus", qk_norm="before", mixture=mix,
                        expert_layers=sparse, shared_layers=sparse, shared_width=c["shared_expert_intermediate_size"])

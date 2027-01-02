"""Standard attention and sigmoid routing with a separate ranking correction."""
import math

from .errors import Refused
from .given import largest_room
from .hf_rotation import decoder_rope
from .record import ExpertConfig, Mixture

GLM = dict(hidden_size=4096, num_hidden_layers=46, num_attention_heads=96, num_key_value_heads=8,
           vocab_size=151552, intermediate_size=10944, moe_intermediate_size=1408,
           n_routed_experts=128, n_shared_experts=1, num_experts_per_tok=8, first_k_dense_replace=1,
           routed_scaling_factor=1., max_position_embeddings=131072, rms_norm_eps=1e-5,
           attention_bias=False, use_qk_norm=False)
SOLAR = GLM | dict(num_hidden_layers=48, num_attention_heads=64, vocab_size=196608, head_dim=128,
                   first_k_dense_replace=0, moe_intermediate_size=1280)
DOTS = GLM | dict(hidden_size=4608, num_hidden_layers=62, num_attention_heads=32, num_key_value_heads=32,
                  vocab_size=152064, first_k_dense_replace=0, max_position_embeddings=2048, rms_norm_eps=1e-6,
                  n_shared_experts=None, n_routed_experts=None, num_experts_per_tok=None, use_qk_norm=True,
                  norm_topk_prob=False, sliding_window=4096, max_window_layers=62)
MINI = dict(hidden_size=3072, num_hidden_layers=62, num_attention_heads=48, num_key_value_heads=8,
            vocab_size=200064, intermediate_size=1536, num_local_experts=256, head_dim=128,
            num_experts_per_tok=8, max_position_embeddings=196608, rms_norm_eps=1e-6)
DEFAULTS = {"glm4_moe": GLM, "solar_open": SOLAR, "dots1": DOTS, "minimax_m2": MINI}
MINI_KEYS = (" qk_norm_type rotary_dim scoring_func shared_intermediate_size use_routing_bias use_qk_norm"
             " attn_type_list router_aux_loss_coef router_jitter_noise num_experts")
BASE = {"solar_open": 1e6, "minimax_m2": 5e6}
CLASSES = {"glm4_moe": "Glm4MoeForCausalLM", "solar_open": "SolarOpenForCausalLM",
           "dots1": "Dots1ForCausalLM", "minimax_m2": "MiniMaxM2ForCausalLM"}
CORRECTION = "mlp.gate.e_score_correction_bias"
TYPES = {kind: dict(name=name, tensors=dict(expert_router="mlp.gate.weight", expert_bias="mlp.e_score_correction_bias" if kind == "minimax_m2" else CORRECTION),
                    near=kind == "dots1", only=dict(attention_bias=(True, False)), base=BASE.get(kind, 10000.), ways=("default", "yarn"),
                    keys=" ".join(DEFAULTS[kind]) + " norm_topk_prob n_group topk_group partial_rotary_factor"
                         " output_router_logits original_max_position_embeddings"
                         + (" scoring_func topk_method moe_layer_freq" if kind == "dots1" else MINI_KEYS if kind == "minimax_m2" else ""))
         for kind, name in CLASSES.items()}


AHEAD = ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_hidden_layers", "mtp_transformer_layers")


def prediction_count(c):
    for key in AHEAD:
        if c.get(key) is not None and (type(c[key]) is not int or c[key] < 0):
            raise Refused(f"Give a nonnegative integer for {key}.")
    glm = c["model_type"] == "glm4_moe"
    if glm and "num_mtp_layers" in c and c.get("num_nextn_predict_layers", c["num_mtp_layers"]) != c["num_mtp_layers"]:
        raise Refused("Check num_nextn_predict_layers against num_mtp_layers.")
    return max((c[k] for k in AHEAD if c.get(k) is not None), default=int(glm))


def check_queries(config, tensors):
    """The settings decide the head width before any weights are read."""
    heads, width = config.heads, config.head_dim
    for i in range(config.layers):
        name = f"model.layers.{i}.self_attn.q_proj.weight"
        if name not in tensors:
            continue
        shape = tensors[name][2]
        if len(shape) != 2:
            raise Refused(f"Give a matrix for {name} with {heads * width} rows for head_dim {width}.")
        if shape[0] != heads * width:
            actual = shape[0] // heads if shape[0] % heads == 0 else f"{shape[0]}/{heads}"
            raise Refused(f"config.json gives head_dim {width} ({heads * width} rows) but {name} gives {actual} ({shape[0]} rows).")


def dots(s):
    if s["num_key_value_heads"] is None:
        s["num_key_value_heads"] = s["num_attention_heads"]
    if s["attention_bias"]:
        raise Refused("With attention_bias dots1 also needs an output bias, which this tool cannot write.")
    for key, value in dict(use_qk_norm=True, scoring_func="sigmoid", topk_method="noaux_tc", moe_layer_freq=1).items():
        if s.get(key, value) != value:
            raise Refused(f"Check {key} for dots1.")
    s.pop("use_sliding_window", None)
    for group in (s, s.get("rope_parameters") or {}, s.get("rope_scaling") or {}):
        fraction = group.get("partial_rotary_factor", 1)
        if type(fraction) not in (int, float) or fraction != 1:
            raise Refused("Use partial_rotary_factor 1 for dots1.")
    if s["norm_topk_prob"] is None:
        s["norm_topk_prob"] = False


def windows(s):
    n = s["num_hidden_layers"]
    width = s.get("sliding_window")
    if s["model_type"] != "dots1":
        if width or s.get("use_sliding_window") or s.get("max_window_layers"):
            raise Refused("Use full attention without sliding_window.")
    if width is not None and (type(width) is not int or width < 1):
        raise Refused("Give a positive sliding_window or null.")
    schedule = s.get("layer_types")
    if schedule is None:
        first = s.get("max_window_layers", n)
        if width and (type(first) is not int or first < 0):
            raise Refused("Give a nonnegative max_window_layers.")
        schedule = ["sliding_attention" if width and i >= first else "full_attention" for i in range(n)]
    if not isinstance(schedule, list) or len(schedule) != n or set(schedule) - {"full_attention", "sliding_attention"}:
        raise Refused("Give one attention type per layer in layer_types.")
    if not width and "sliding_attention" in schedule:
        raise Refused("Give sliding_window for the sliding layers in layer_types.")
    s["layer_types"] = schedule


def minimax(s):
    fixed = dict(qk_norm_type="per_layer", scoring_func="sigmoid", shared_intermediate_size=0,
                 use_qk_norm=True, use_routing_bias=True, attention_bias=False, norm_topk_prob=True)
    for key, value in fixed.items():
        if s.setdefault(key, value) != value:
            raise Refused(f"Check {key} for MiniMax.")
    if type(s["num_hidden_layers"]) is not int or s["num_hidden_layers"] < 1:
        raise Refused("Give a positive integer for num_hidden_layers.")
    if "attn_type_list" in s and s["attn_type_list"] != [1] * s["num_hidden_layers"]:
        raise Refused("Use full attention throughout attn_type_list.")
    s.update(n_routed_experts=s["num_local_experts"], n_shared_experts=0, first_k_dense_replace=0,
             moe_intermediate_size=s["intermediate_size"], routed_scaling_factor=1.)


def settings(c):
    from .hf_config import check, known_keys, unknown
    from .hf_decoder import expert_counts
    from .hf_latent import unwrapped

    kind = c["model_type"]
    prediction_count(c)
    cleaned = {k: v for k, v in unwrapped(c).items() if k not in AHEAD and k not in ("use_mtp", "num_mtp_modules")}
    if kind != "minimax_m2" and "num_local_experts" in cleaned:
        count = cleaned.pop("num_local_experts")
        if cleaned.setdefault("n_routed_experts", count) != count:
            raise Refused("Check num_local_experts against n_routed_experts.")
    if kind == "minimax_m2":
        if cleaned.get("auto_map") == {"AutoConfig": "configuration_minimax_m2.MiniMaxM2Config",
                                       "AutoModelForCausalLM": "modeling_minimax_m2.MiniMaxM2ForCausalLM"}:
            del cleaned["auto_map"]
        if "num_experts" in cleaned:
            if cleaned.setdefault("num_local_experts", cleaned["num_experts"]) != cleaned["num_experts"]:
                raise Refused("Check num_experts against num_local_experts.")
    for key in ("rope_scaling", "rope_parameters"):
        if cleaned.get(key) is not None and not isinstance(cleaned[key], dict):
            raise Refused(f"Give an object or null for {key}.")
    check(cleaned)
    for k in unknown(cleaned, known_keys(cleaned)):
        raise Refused(f"Check the unsupported setting {k}.")
    s = DEFAULTS[kind] | cleaned
    if kind == "minimax_m2":
        minimax(s)
    if kind == "dots1":
        dots(s)
    if kind == "solar_open":
        # The class always constructs an MoE and gives its MLP an explicit width.
        s["intermediate_size"] = s["moe_intermediate_size"]
        s["first_k_dense_replace"] = 0
        if s["use_qk_norm"]:
            raise Refused("Solar does not use use_qk_norm.")
    for key in ("n_group", "topk_group"):
        if type(s.get(key, 1)) is not int or s.get(key, 1) != 1:
            raise Refused(f"Use {key} equal to 1 because grouped routing is unsupported.")
    if type(s.setdefault("norm_topk_prob", True)) is not bool:
        raise Refused("Give true or false for norm_topk_prob.")
    for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers",
                "max_position_embeddings", "vocab_size", "intermediate_size", "moe_intermediate_size",
                "num_experts_per_tok", "n_routed_experts", "n_shared_experts"):
        if kind == "minimax_m2" and key == "n_shared_experts":
            continue
        if type(s[key]) is not int or s[key] <= 0:
            raise Refused(f"Give a positive integer for {key}.")
    expert_counts(s)
    for key in ("rms_norm_eps", "routed_scaling_factor"):
        if type(s[key]) not in (int, float) or not math.isfinite(s[key]) or s[key] <= 0:
            raise Refused(f"Give a positive finite {key}.")
    if s["routed_scaling_factor"] > 3.4028234663852886e38:
        raise Refused("Give a routed_scaling_factor that fits in float32.")
    first = s["first_k_dense_replace"]
    if type(first) is not int or not 0 <= first < s["num_hidden_layers"]:
        raise Refused("Check first_k_dense_replace against num_hidden_layers.")
    windows(s)
    for key in ("attention_bias", "use_qk_norm", "tie_word_embeddings"):
        if type(s.get(key, False)) is not bool:
            raise Refused(f"Use true or false for {key}.")
    if s.get("head_dim") is None:
        s["head_dim"] = s["hidden_size"] // s["num_attention_heads"]
    d = s["head_dim"]
    if type(d) is not int or d < 1:
        raise Refused("Give a positive head_dim.")
    if s["num_attention_heads"] % s["num_key_value_heads"]:
        raise Refused("Give num_key_value_heads that divides num_attention_heads.")
    rope = decoder_rope(s)
    if s.get("rotary_dim") is not None:
        r = s["rotary_dim"]
        if type(r) is not int or r <= 0 or r > d or r % 2 or s.setdefault("partial_rotary_factor", r / d) != r / d:
            raise Refused("Check rotary_dim against head_dim and partial_rotary_factor.")
    fraction = s.setdefault("partial_rotary_factor", rope.get("partial_rotary_factor", .5 if kind == "glm4_moe" else 1.))
    if kind == "solar_open" and fraction != 1:
        raise Refused("Use partial_rotary_factor 1 for Solar.")
    if (type(fraction) not in (float, int) or not 0 < fraction <= 1
            or rope.get("partial_rotary_factor", fraction) != fraction or not int(d * fraction) or int(d * fraction) % 2):
        raise Refused("Give head_dim and partial_rotary_factor that turn an even number of channels.")
    s["rope_parameters"] = rope
    return s


def configuration(c, context):
    from .hf_config import choose_context, final_context, limits, one_rotation

    s = settings(c)
    n, d = s["num_hidden_layers"], s["head_dim"]
    r = int(d * s["partial_rotary_factor"])
    turns = one_rotation(s, s["rope_parameters"], r)
    bounds = limits(s, turns.longest)
    cache = choose_context(context, bounds)
    local = tuple(i for i, t in enumerate(s["layer_types"]) if t == "sliding_attention" and s["sliding_window"] < largest_room(cache))
    normalize = s["norm_topk_prob"]
    sparse = tuple(range(s["first_k_dense_replace"], n))
    try:
        m = Mixture(s["n_routed_experts"], s["num_experts_per_tok"], s["moe_intermediate_size"],
                    "sigmoid", bias=True, direct=normalize, total=s["routed_scaling_factor"] if normalize else 0.,
                    share_scale=1. if normalize else s["routed_scaling_factor"])
        result = ExpertConfig(n, s["hidden_size"], s["num_attention_heads"], s["num_key_value_heads"],
                              d, s["intermediate_size"], s["vocab_size"], cache, turns.base, s["rms_norm_eps"],
                              turned=r if r < d else 0, qkv_bias=s["attention_bias"],
                              qk_norm="whole" if s["model_type"] == "minimax_m2" else "before" if s["use_qk_norm"] else "none",
                              frequencies=turns.frequencies, rope_gain=turns.gain, mixture=m,
                              window_layers=local, window=s["sliding_window"] if local else 0,
                              expert_layers=sparse, shared_layers=sparse if s["n_shared_experts"] else (), shared_width=m.width * s["n_shared_experts"])
    except ValueError as why:
        raise Refused(f"Check the decoder settings ({why}).") from None
    return final_context(result, context, min(bounds)[0])

"""Expert settings for decoders with ordinary attention."""
import json
import math

from .errors import Refused
from .record import Config, ExpertConfig, Mixture

COMMON = ("num_experts num_local_experts num_experts_per_tok moe_intermediate_size norm_topk_prob "
          "mlp_layer_types partial_rotary_factor output_router_logits router_aux_loss_coef original_max_position_embeddings")
STRIDED = COMMON + " decoder_sparse_step mlp_only_layers"
ROUTER = {"expert_router": "mlp.gate.weight"}
EVERY = {"mixtral", "olmoe"}
VL = "qwen3_vl_moe_text"
KINDS = {VL, "qwen3_moe", "qwen2_moe"} | EVERY
TYPES = {  # the fields of hf_config.Type
    VL: dict(name="Qwen3VLMoeTextModel", keys=STRIDED, config={"qk_norm": "before"}, tensors=ROUTER,
             rope=("mrope_interleaved", "mrope_section"), ways=("default",), base=500000., tied=True),
    "qwen3_moe": dict(name="Qwen3MoeForCausalLM", keys=STRIDED, config={"qk_norm": "before"}, tensors=ROUTER, near=True, base=10000.),
    "mixtral": dict(name="MixtralForCausalLM", keys=COMMON + " router_jitter_noise", tensors=ROUTER, near=True, base=1000000.),
    "olmoe": dict(name="OlmoeForCausalLM", keys=COMMON, config={"qk_norm": "whole"},
                  must={"clip_qkv": None, "sliding_window": None, "max_window_layers": None, "use_sliding_window": (False, None)}, tensors=ROUTER, base=10000.),
    "qwen2_moe": dict(name="Qwen2MoeForCausalLM", keys=STRIDED + " shared_expert_intermediate_size qkv_bias",
                      tensors=ROUTER | {"shared_gate": "mlp.shared_expert_gate.weight"}, near=True, base=10000.),
}


# Defaults of the configuration classes, before any graph restrictions.
DEFAULTS = {
    "lfm2_moe": dict(vocab_size=65536, hidden_size=2048, num_hidden_layers=32, num_attention_heads=32,
                     num_key_value_heads=8, max_position_embeddings=128000, norm_eps=1e-5,
                     intermediate_size=7168, moe_intermediate_size=1792, num_experts=32, num_experts_per_tok=4,
                     num_dense_layers=2, conv_L_cache=3, conv_bias=False, use_expert_bias=True, norm_topk_prob=True),
    VL: dict(vocab_size=151936, hidden_size=2048, num_hidden_layers=24, num_attention_heads=16,
             num_key_value_heads=16, max_position_embeddings=128000, rms_norm_eps=1e-6,
             intermediate_size=5632, moe_intermediate_size=1408, num_experts=60, num_experts_per_tok=4),
    "qwen3_moe": dict(vocab_size=151936, hidden_size=2048, num_hidden_layers=24, num_attention_heads=32,
                      num_key_value_heads=4, max_position_embeddings=32768, rms_norm_eps=1e-6,
                      intermediate_size=6144, moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8),
    "mixtral": dict(vocab_size=32000, hidden_size=4096, num_hidden_layers=32, num_attention_heads=32,
                    num_key_value_heads=8, max_position_embeddings=131072, rms_norm_eps=1e-5,
                    intermediate_size=14336, num_local_experts=8, num_experts_per_tok=2),
    "olmoe": dict(vocab_size=50304, hidden_size=2048, num_hidden_layers=16, num_attention_heads=16,
                  num_key_value_heads=None, max_position_embeddings=4096, rms_norm_eps=1e-5,
                  intermediate_size=2048, num_experts=64, num_experts_per_tok=8),
    "qwen2_moe": dict(vocab_size=151936, hidden_size=2048, num_hidden_layers=24, num_attention_heads=16,
                      num_key_value_heads=16, max_position_embeddings=32768, rms_norm_eps=1e-6,
                      intermediate_size=5632, moe_intermediate_size=1408, shared_expert_intermediate_size=5632,
                      num_experts=60, num_experts_per_tok=4),
}


def with_defaults(settings):
    kind = settings["model_type"]
    c = dict(settings)
    for key, value in DEFAULTS[kind].items():
        if key in ("num_local_experts", "num_experts") and ("num_experts" in c or "num_local_experts" in c):
            continue
        if key == "intermediate_size" and kind in EVERY and "moe_intermediate_size" in c:
            value = c["moe_intermediate_size"]
        c.setdefault(key, value)
    if (kind in EVERY or kind == VL) and c["num_key_value_heads"] is None:
        c["num_key_value_heads"] = c["num_attention_heads"]
    return c


def refuse(key, value, why):
    raise Refused(f"config.json sets {key} to {json.dumps(value)}, but {why}.")


def integer(c, key, minimum=1):
    value = c.get(key)
    if type(value) is not int or value < minimum:
        refuse(key, value, f"it must be an integer of at least {minimum}")
    return value


def boolean(c, key, default=False):
    value = c.get(key, default)
    if type(value) is not bool:
        refuse(key, value, "it must be true or false")
    return value


def schedule(c, layers, count):
    step = integer(c, "decoder_sparse_step") if "decoder_sparse_step" in c else 1
    excluded = c.get("mlp_only_layers")
    if excluded is None:
        excluded = []
    if not isinstance(excluded, list) or any(type(i) is not int or not 0 <= i < layers for i in excluded):
        refuse("mlp_only_layers", excluded, f"layer numbers must run from 0 to {layers - 1}")
    sparse = tuple(i for i in range(layers) if count and (i + 1) % step == 0 and i not in excluded)
    kinds = c.get("mlp_layer_types")
    if kinds is None:
        return sparse
    if not isinstance(kinds, list) or len(kinds) != layers or any(k not in ("dense", "sparse") for k in kinds):
        refuse("mlp_layer_types", kinds, "each layer needs one dense or sparse entry")
    stated = tuple(i for i, kind in enumerate(kinds) if kind == "sparse")
    if stated != sparse:
        refuse("mlp_layer_types", kinds, "it disagrees with the expert count, stride or exclusions")
    return sparse


def windows(c, layers):
    if c["model_type"] == "olmoe":
        size = c.get("sliding_window")
    elif c["model_type"] == "mixtral":
        size = c.get("sliding_window")
        if "use_sliding_window" in c and boolean(c, "use_sliding_window") != (size is not None):
            refuse("use_sliding_window", c["use_sliding_window"], "Mixtral uses sliding_window whenever it is set")
    else:
        size = c.get("sliding_window", 4096) if boolean(c, "use_sliding_window") else None
        if c["model_type"] == "qwen2_moe" and c.get("use_sliding_window") and size is None:
            refuse("sliding_window", size, "an enabled window needs a positive length")
    if size is not None and (type(size) is not int or size < 1):
        refuse("sliding_window", size, "the window needs one positive length")
    wanted = ["sliding_attention" if size else "full_attention"] * layers
    kinds = c.get("layer_types")
    if c["model_type"] == "qwen2_moe":
        limit = integer(c, "max_window_layers", 0) if "max_window_layers" in c else 28
        if kinds is None:
            kinds = ["sliding_attention" if size and i < limit and i % 2 == 0 else "full_attention" for i in range(layers)]
        if not isinstance(kinds, list) or len(kinds) != layers or any(k not in ("sliding_attention", "full_attention") for k in kinds):
            refuse("layer_types", kinds, "each layer needs one full_attention or sliding_attention entry")
        if not size and "sliding_attention" in kinds:
            refuse("layer_types", kinds, "sliding attention needs an enabled window")
        return dict(sliding_window=size, layer_types=kinds)
    if kinds is not None and (not isinstance(kinds, list) or ["full_attention" if k == "attention" else k for k in kinds] != wanted):
        refuse("layer_types", kinds, "the attention schedule disagrees with the model's window")
    return dict(sliding_window=size, layer_types=wanted)


def check_rotation(c):
    old, new = c.get("rope_scaling") or {}, c.get("rope_parameters") or {}
    for key, group in (("rope_scaling", old), ("rope_parameters", new)):
        if not isinstance(group, dict):
            refuse(key, group, "the rotation needs named settings")
    for group in (c, old, new):
        theta = group.get("rope_theta")
        if theta is not None and (type(theta) not in (int, float) or not 0 < theta <= 3.4028234663852886e38):
            refuse("rope_theta", theta, "the rotation needs a positive finite base")
        if group.get("partial_rotary_factor") not in (None, 1):
            refuse("partial_rotary_factor", group["partial_rotary_factor"], "the rotation uses the whole head")


def ordinary(settings):
    """Return the settings used for attention and dense widths, the record class and its expert fields."""
    c = with_defaults(settings)
    check_rotation(c)
    layers = integer(c, "num_hidden_layers")
    for key in ("hidden_size", "num_attention_heads", "vocab_size", "max_position_embeddings"):
        integer(c, key)
    epsilon = c.get("rms_norm_eps")
    if type(epsilon) not in (int, float) or epsilon <= 0 or not math.isfinite(epsilon):
        refuse("rms_norm_eps", epsilon, "the norm needs a positive finite number")
    heads = c["num_attention_heads"]
    if c.get("head_dim") is not None:
        integer(c, "head_dim")
    elif c["hidden_size"] % heads:
        refuse("hidden_size", c["hidden_size"], f"it must be divisible by num_attention_heads ({heads}) without a head_dim")
    d = c.get("head_dim") or c["hidden_size"] // heads
    if d % 2:
        refuse("head_dim", d, "the rotation needs pairs of channels")
    if c["model_type"] == "olmoe" and c.get("head_dim") is not None and c["head_dim"] * c["num_attention_heads"] != c["hidden_size"]:
        refuse("head_dim", c["head_dim"], "the query norm must cover hidden_size channels")
    every = c["model_type"] in EVERY
    if heads % integer(c, "num_key_value_heads"):
        refuse("num_key_value_heads", c["num_key_value_heads"], f"it must divide num_attention_heads ({heads})")
    if c["model_type"] == VL:
        if c.get("norm_topk_prob", True) is not True:
            raise Refused("Use norm_topk_prob set to true for the vision decoder.")
        c["norm_topk_prob"] = True
        if c.get("sliding_window") is not None or c.get("use_sliding_window"):
            raise Refused("Use full attention for the vision decoder.")
    c.update(windows(c, layers))
    key = "num_local_experts" if c.get("num_experts") is None and "num_local_experts" in c else "num_experts"
    n = integer(c, key, 1 if every else 0)
    if c.get("num_local_experts") is not None and integer(c, "num_local_experts", 0) != n:
        refuse("num_local_experts", c["num_local_experts"], f"num_experts is {n}")
    sparse = schedule(c, layers, n)
    mixtral = c["model_type"] == "mixtral"
    normalized = boolean(c, "norm_topk_prob", mixtral)
    if mixtral and not normalized:
        refuse("norm_topk_prob", normalized, "Mixtral always normalizes the chosen shares")
    shared = c["model_type"] == "qwen2_moe"
    fields = dict(qkv_bias=boolean(c, "qkv_bias", True)) if shared else {}
    if not sparse:
        integer(c, "intermediate_size")
        return c, Config, fields
    k = integer(c, "num_experts_per_tok")
    if k > n:
        refuse("num_experts_per_tok", k, f"there are only {n} experts")
    if every:
        width = integer(c, "intermediate_size")
        if c.get("moe_intermediate_size") is not None and integer(c, "moe_intermediate_size") != width:
            refuse("moe_intermediate_size", c["moe_intermediate_size"], f"intermediate_size is {width}")
    else:
        width = integer(c, "moe_intermediate_size")
    integer(c, "intermediate_size")
    mixture = Mixture(n, k, width, "chosen" if normalized else "all")
    if shared:
        fields.update(shared_layers=sparse, gated_shared=sparse, shared_width=integer(c, "shared_expert_intermediate_size"))
    return c, ExpertConfig, dict(expert_layers=sparse, mixture=mixture, **fields)

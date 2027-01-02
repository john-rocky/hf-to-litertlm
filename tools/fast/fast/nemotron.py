"""Nemotron-H settings. Each entry describes one residual addition."""
import math
from ctypes import c_float

from .errors import Refused
from . import mixtures
from .record import NemotronConfig

# These repositories declare expert blocks. Reject --spread before fetching their metadata.
EXPERT_MODELS = {
    "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "third-intelligence/edama-petit-0.1-31b-a3b",
}
TABLES = {f"{prefix}.{name}.weight" for prefix in ("backbone", "model") for name in ("embeddings", "embedding")}
NAMES = {"mamba": "M", "linear_attention": "M", "attention": "*", "full_attention": "*", "mlp": "-", "moe": "E"}
CODE = {"AutoConfig": "configuration_nemotron_h.NemotronHConfig", "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM"}
FIXED = dict(attention_bias=False, mlp_bias=False, use_bias=False, mamba_proj_bias=False, use_conv_bias=True,
             conv_kernel=4, mamba_hidden_act="silu", mlp_hidden_act="relu2", sliding_window=None, rope_scaling=None,
             lm_head_bias=False, is_encoder_decoder=False, num_nextn_predict_layers=0, mamba_ssm_cache_dtype="float32")
ALIASES = {
    "n_groups": ("mamba_n_groups",),
    "conv_kernel": ("mamba_d_conv",), "use_conv_bias": ("mamba_conv_bias",), "time_step_limit": ("mamba_dt_limit",),
    "head_dim": ("attention_head_dim",), "num_key_value_heads": ("num_query_groups",),
}
# The class ignores these names. They can only repeat the value the class will use.
REPEATED = {
    "n_groups": (8, ("mamba_num_groups",)), "ssm_state_size": (128, ("mamba_state_dim",)),
    "layer_norm_epsilon": (1e-5, ("rms_norm_eps", "norm_eps")),
}
# Initializers, execution choices, unused rotary parameters and settings for expert and prediction blocks.
OTHER = set("""
    chunk_size mamba_chunk_size expand mamba_expand time_step_floor time_step_max time_step_min time_step_rank
    mamba_dt_min mamba_dt_max mamba_dt_init_floor hidden_dropout rescale_prenorm_residual residual_in_fp32
    use_mamba_kernels num_logits_to_keep rope_theta partial_rotary_factor mtp_layers_block_type output_router_logits
    moe_intermediate_size moe_latent_size moe_shared_expert_intermediate_size moe_shared_expert_overlap n_group
    num_experts n_routed_experts num_local_experts n_shared_experts norm_topk_prob num_experts_per_tok routed_scaling_factor topk_group
    hybrid_override_pattern layers_block_type layer_types num_hidden_layers hidden_size intermediate_size max_position_embeddings
    num_attention_heads mamba_head_dim mamba_num_heads vocab_size tie_word_embeddings auto_map
""".split())


def schedule(c):
    choices = []
    if (pattern := c.get("hybrid_override_pattern")) is not None:
        if not isinstance(pattern, str) or set(pattern) - set("M*-E"):
            raise Refused("Use only M, *, - and E in hybrid_override_pattern.")
        choices.append(tuple(pattern))
    for key in ("layers_block_type", "layer_types"):
        if (names := c.get(key)) is not None:
            if not isinstance(names, list) or not all(isinstance(n, str) and n in NAMES for n in names):
                raise Refused(f"Use a list of {', '.join(NAMES)} in {key}.")
            choices.append(tuple(NAMES[n] for n in names))
    if not choices or not choices[0] or len(set(choices)) != 1:
        raise Refused("Give one consistent, nonempty Nemotron-H block schedule in config.json.")
    blocks = choices[0]
    if c.get("num_hidden_layers") is not None and (type(c["num_hidden_layers"]) is not int or c["num_hidden_layers"] != len(blocks)):
        raise Refused("Make num_hidden_layers match the length of the Nemotron-H schedule.")
    return blocks


def look_ahead(settings, name=None):
    """Whether config.json declares look-ahead layers and, with a name, whether that weight belongs to them. No reply needs these weights."""
    count = settings.get("num_nextn_predict_layers")
    declared = count if count is not None else settings.get("mtp_layers_block_type") or settings.get("mtp_hybrid_override_pattern")
    return bool(declared) and (name is None or name.removeprefix("model.").startswith("mtp."))


def config(c, context):
    from .hf_config import SILENT, check_class, choose_context
    from .lengths import without_doubles

    check_class(c, "NemotronHForCausalLM")
    if c.get("auto_map") not in (None, CODE, CODE | {"AutoModel": CODE["AutoModelForCausalLM"]}):
        raise Refused("Use the original Nemotron-H auto_map in config.json.")
    c = dict(c)
    if c.get("attention_head_dim", 128) is None:
        c["head_dim"] = None
    for name, others in ALIASES.items():
        for key in others:
            if (value := c.pop(key, None)) is not None:
                if c.get(name) is not None and c[name] != value:
                    raise Refused(f"Make {name} and {key} agree in config.json.")
                c[name] = value
    for name, (default, others) in REPEATED.items():
        for key in others:
            if (value := c.pop(key, None)) is not None and value != c.get(name, default):
                raise Refused(f"Remove {key} or make it agree with {name} (default {default}).")
    pattern = c.pop("mtp_hybrid_override_pattern", None)
    if pattern not in (None, "*E"):
        raise Refused("Use a checkpoint with mtp_hybrid_override_pattern set to *E.")
    count = c.get("num_nextn_predict_layers")
    if type(count) is int and count == 1:
        names = c.get("mtp_layers_block_type")
        if names not in (["attention", "moe"], ["full_attention", "moe"]) and not (names is None and pattern == "*E"):
            raise Refused("Use mtp_layers_block_type with full_attention followed by moe.")
        del c["num_nextn_predict_layers"]
    if extra := c.keys() - SILENT - OTHER - FIXED.keys() - ALIASES.keys() - REPEATED.keys():
        raise Refused(f"Check the unknown Nemotron-H setting {min(extra)} in config.json.")
    blocks = schedule(c)
    for key, value in FIXED.items():
        if key == "num_nextn_predict_layers" and "E" in blocks and c.get("mtp_layers_block_type") == ["attention", "moe"]:
            # Some decoder configs also describe a prediction head. Extra weights are refused.
            if type(c.get(key)) is int and c[key] == 1:
                continue
        if key in c and (type(c[key]) is not type(value) or c[key] != value):
            raise Refused(f"Use a Nemotron-H checkpoint with {key} set to {value}.")
    if c.get("time_step_limit") not in (None, [0, math.inf], [0, {"__float__": "Infinity"}]):
        raise Refused("Use a Nemotron-H checkpoint with time_step_limit from zero to infinity.")
    if type(c.get("tie_word_embeddings", False)) is not bool:
        raise Refused("Set tie_word_embeddings to true or false in config.json.")

    def size(name, default=None):
        value = c.get(name, default)
        if type(value) is not int or value < 1:
            raise Refused(f"Give a positive integer for {name} in config.json.")
        return value

    eps = c.get("layer_norm_epsilon", 1e-5)
    eps = c_float(eps).value if type(eps) in (float, int) and 0 < eps < 2**128 else 0
    if not 0 < eps < math.inf:
        raise Refused("Give a positive finite 32-bit number for layer_norm_epsilon.")
    heads = size("num_attention_heads", 32)
    if c.get("head_dim", 128) is None:
        c["head_dim"] = size("hidden_size") // heads
    keys = heads if c.get("num_key_value_heads", 8) is None else size("num_key_value_heads", 8)
    cache = choose_context(context, [(size("max_position_embeddings", 4096), "The model was made for {} positions")])
    try:
        result = NemotronConfig(
            layers=len(blocks), blocks=blocks, hidden=size("hidden_size"), vocab=size("vocab_size"), ffn=size("intermediate_size", 21504),
            heads=heads, kv_heads=keys,
            head_dim=size("head_dim", 128), theta=10000., cache=cache, norm_eps=eps,
            mamba_heads=size("mamba_num_heads", 128) if "M" in blocks else 0, mamba_width=size("mamba_head_dim", 64),
            groups=size("n_groups", 8), state_size=size("ssm_state_size", 128),
            **(with_experts(blocks, c) if "E" in blocks else {}),
        )
    except ValueError as e:
        raise Refused(f"Check the Nemotron-H sizes in config.json ({e}).") from None
    return result if context else without_doubles(result)


def with_experts(blocks, settings):
    if settings.get("norm_topk_prob") is False:
        raise Refused("norm_topk_prob is false in config.json. Nemotron-H needs normalized scores for the chosen experts.")
    mixture = mixtures.read({"mlp_hidden_act": "relu2"} | settings)
    if type(settings.get("n_shared_experts", 1)) is not int or settings.get("n_shared_experts", 1) != 1:
        raise Refused("Use one shared expert in each Nemotron-H expert block.")
    return dict(activation="relu2", mixture=mixture, expert_layers=tuple(i for i, b in enumerate(blocks) if b == "E"),
                shared_width=settings.get("moe_shared_expert_intermediate_size"))


def shapes(c):
    """Weights by block. The input projection is read as three adjacent runs of rows."""
    n, h, width = c.hidden, c.mamba_heads, c.mamba_heads * c.mamba_width
    q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
    parts = {
        "M": dict(z=(width, n), channels=(c.channels, n), dt=(h, n), filter=(c.channels, 4), conv_bias=(c.channels,),
                  dt_bias=(h,), rate=(h,), skip=(h,), out_norm=(width,), o=(n, width)),
        "*": dict(q=(q, n), k=(k, n), v=(k, n), o=(n, q)),
        "-": dict(up=(c.ffn, n), down=(n, c.ffn)),
    }
    if m := c.mixture:
        parts["E"] = dict(up=(c.shared_width, n), down=(n, c.shared_width), expert_router=(m.experts, n),
                          expert_bias=(m.experts,), expert_up=(m.experts, m.width, n), expert_down=(m.experts, n, m.width))
    return {f"{i}.{key}": shape for i, block in enumerate(c.blocks) for key, shape in dict(in_norm=(n,), **parts[block]).items()}


def place(name, sizes, expert=0):
    """Checkpoint tensor, first row, whole shape and interleaving."""
    layer, _, role = name.rpartition(".")
    shape = sizes[name]
    if not layer:
        ends = dict(embed="backbone.embeddings.weight", norm="backbone.norm_f.weight", head="lm_head.weight")
        return ends[name], 0, shape, 0
    prefix = f"backbone.layers.{layer}."
    if role == "in_norm":
        return prefix + "norm.weight", 0, shape, 0
    mixer = prefix + "mixer."
    if f"{layer}.expert_router" in sizes:
        if role == "expert_router":
            return mixer + "gate.weight", 0, shape, 0
        if role == "expert_bias":
            return mixer + "gate.e_score_correction_bias", 0, shape, 0
        if role.startswith("expert_"):
            mixer += f"experts.{expert}."
            role, shape = role.removeprefix("expert_"), shape[1:]
        else:
            mixer += "shared_experts."
    parts = "z", "channels", "dt"
    if role in parts:
        rows = [sizes[f"{layer}.{part}"][0] for part in parts]
        return mixer + "in_proj.weight", sum(rows[:parts.index(role)]), (sum(rows), shape[1]), 0
    names = dict(filter="conv1d.weight", conv_bias="conv1d.bias", dt_bias="dt_bias", rate="A_log", skip="D", out_norm="norm.weight")
    if role == "filter":
        shape = shape[0], 1, shape[1]
    if role == "o" and f"{layer}.z" in sizes:
        role = "out"
    return mixer + names.get(role, role + "_proj.weight"), 0, shape, 0

"""Granite's paired Mamba and attention layers and packed SwiGLU experts."""
from .errors import Refused
from .hf_experts import boolean, integer
from .lengths import final_context
from .record import ExpertConfig, ExpertMambaConfig, MambaConfig, Mixture

HYBRID = "granitemoehybrid"
PLAIN = "granitemoe"
ROUTER = "block_sparse_moe.router.layer.weight"
EXPERT_NAMES = {"router.weight": "router.layer.weight", "experts.gate_up_proj": "input_linear.weight",
                "experts.down_proj": "output_linear.weight"}
MAMBA = dict(mamba="in_proj.weight", filter="conv1d.weight", conv_bias="conv1d.bias", dt_bias="dt_bias",
             rate="A_log", skip="D", out_norm="norm.weight", o="out_proj.weight")

# Defaults shared by GraniteMoeConfig and GraniteMoeHybridConfig.
COMMON = dict(vocab_size=32000, hidden_size=4096, intermediate_size=11008, num_hidden_layers=32, num_attention_heads=32,
              num_key_value_heads=None, max_position_embeddings=2048, rms_norm_eps=1e-6, tie_word_embeddings=False,
              embedding_multiplier=1., logits_scaling=1., residual_multiplier=1., attention_multiplier=1.,
              num_local_experts=8, num_experts_per_tok=2, rope_theta=10000.)
STATE = dict(shared_intermediate_size=1024, position_embedding_type=None, layer_types=None, mamba_n_heads=128,
             mamba_n_groups=1, mamba_d_state=256, mamba_d_head="auto", mamba_expand=2, mamba_chunk_size=256)
FIXED = dict(hidden_act="silu", attention_bias=False, mlp_bias=False, lm_head_bias=False, is_encoder_decoder=False,
             rope_scaling=None, normalization_function="rmsnorm", logits_to_keep=1)
TRAINING = {"init_method", "output_router_logits", "router_aux_loss_coef", "gradient_checkpointing"}
MEDIA = {"vision_config", "audio_config", "video_config"}


def canonical(name):
    """Use the published names so that a second copy from Transformers is caught as a duplicate."""
    layer, branch, part = name.partition(".block_sparse_moe.")
    return layer + branch + EXPERT_NAMES.get(part, part)


def applies(c):
    return c.get("model_type") == PLAIN or c.get("model_type") == HYBRID and c.get("position_embedding_type") != "rope"


def defaults(c):
    result = COMMON | (STATE if c["model_type"] == HYBRID else {}) | c
    rope = result.pop("rope_parameters", None)
    if rope is not None:
        if not isinstance(rope, dict) or rope.keys() - {"rope_type", "rope_theta"} or rope.get("rope_type", "default") != "default":
            raise Refused("Use default Granite rope_parameters with only rope_type and rope_theta.")
        if "rope_theta" in rope:
            if "rope_theta" in c and c["rope_theta"] != rope["rope_theta"]:
                raise Refused("Match both values of rope_theta for Granite.")
            result["rope_theta"] = rope["rope_theta"]
    if result["num_key_value_heads"] is None:
        result["num_key_value_heads"] = result["num_attention_heads"]
    return result


def validate(c, hybrid):
    from .hf_config import DECODERS, GENERATION, SILENT, check_class

    check_class(c, DECODERS[c["model_type"]].name)
    fixed = FIXED.copy()
    if hybrid:
        fixed.update(mamba_conv_bias=True, mamba_proj_bias=False, mamba_d_conv=4)
        # A finite limit would clip the learned step on each token.
        limit = c.get("time_step_limit")
        if limit is not None and (limit not in ([0., float("inf")], [0., {"__float__": "Infinity"}]) or type(limit[0]) not in (int, float)):
            raise Refused("Use time_step_limit from zero to infinity for Granite Mamba.")
    else:
        fixed.update(activation_function="silu", router_jitter_noise=0.)
    for key, value in fixed.items():
        given = c.get(key, value)
        if given != value or type(given) is not type(value) and not (type(value) is float and type(given) is int):
            raise Refused(f"Use a Granite checkpoint with {key} set to {value}.")
    allowed = SILENT | GENERATION | TRAINING | MEDIA | COMMON.keys() | fixed.keys()
    if hybrid:
        allowed |= STATE.keys() | {"time_step_limit", "time_step_min", "time_step_max"}
    if extra := c.keys() - allowed:
        raise Refused(f"Check the unknown Granite setting {min(extra)} in config.json.")
    boolean(c, "tie_word_embeddings")
    for key in ("attention_multiplier", "embedding_multiplier", "residual_multiplier", "logits_scaling", "rms_norm_eps", "rope_theta"):
        if type(c[key]) not in (float, int) or not 2**-126 <= c[key] <= 3.4028234663852886e38:
            raise Refused(f"Give a positive finite 32-bit number for {key}.")
    if not 2**-126 <= 1 / (c["embedding_multiplier"] * c["logits_scaling"]) <= 3.4028234663852886e38:
        raise Refused("Choose embedding_multiplier and logits_scaling that give a finite normal 32-bit final gain.")


def recurrent(c, layers):
    names = c["layer_types"]
    if names is None:
        names = ["linear_attention"] * layers
    if not isinstance(names, list) or len(names) != layers or any(n not in ("attention", "full_attention", "mamba", "linear_attention") for n in names):
        raise Refused("List one attention or mamba entry per layer in layer_types.")
    conv = tuple(i for i, name in enumerate(names) if name in ("mamba", "linear_attention"))
    if not conv or len(conv) == layers:
        raise Refused("Use position_embedding_type nope with both mamba and attention layers.")
    if c["position_embedding_type"] not in (None, "nope"):
        raise Refused("Use position_embedding_type nope with Mamba layers.")
    integer(c, "mamba_chunk_size")
    heads = integer(c, "mamba_n_heads")
    width = integer(c, "mamba_expand") * c["hidden_size"]
    size = width // heads if c["mamba_d_head"] == "auto" else integer(c, "mamba_d_head")
    if heads * size != width:
        raise Refused("Match mamba_n_heads times mamba_d_head to mamba_expand times hidden_size.")
    if integer(c, "mamba_n_groups") != 1:
        raise Refused("Use mamba_n_groups of 1 for the single gated RMS norm.")
    return dict(conv_layers=conv, unrotated=tuple(i for i in range(layers) if i not in conv), activation_note="fp32",
                mamba_heads=heads, mamba_width=size, state_size=integer(c, "mamba_d_state"))


def config(settings, context):
    from .hf_config import choose_context

    c = defaults(settings)
    hybrid = c["model_type"] == HYBRID
    validate(c, hybrid)
    layers, hidden, heads = (integer(c, key) for key in ("num_hidden_layers", "hidden_size", "num_attention_heads"))
    if hidden % heads:
        raise Refused("Use a hidden_size divisible by num_attention_heads.")
    maximum = integer(c, "max_position_embeddings")
    cache = choose_context(context, [(maximum, "The model was made for {} positions")])
    n = integer(c, "num_local_experts", 0 if hybrid else 1)
    k = integer(c, "num_experts_per_tok", int(bool(n)))
    width = integer(c, "intermediate_size")
    shared = integer(c, "shared_intermediate_size") if hybrid else 0
    fields = recurrent(c, layers) if hybrid else {}
    kind = MambaConfig if hybrid else ExpertConfig
    if n:
        if k > n:
            raise Refused("Give num_experts_per_tok no greater than num_local_experts.")
        every = tuple(range(layers))
        fields.update(mixture=Mixture(n, k, width), expert_layers=every, shared_layers=every if shared else (), shared_width=shared)
        if hybrid:
            kind = ExpertMambaConfig
    try:
        result = kind(layers, hidden, heads, integer(c, "num_key_value_heads"), hidden // heads, shared or width,
                      integer(c, "vocab_size"), cache, c["rope_theta"], c["rms_norm_eps"], q_scale=c["attention_multiplier"], **fields)
    except ValueError as why:
        raise Refused(f"Check the Granite sizes in config.json ({why}).") from None
    return final_context(result, context, maximum)


def shapes(c):
    width, hidden, heads = c.mamba_heads * c.mamba_width, c.hidden, c.mamba_heads
    return dict(mamba=(width + c.channels + heads, hidden), filter=(c.channels, 4), conv_bias=(c.channels,),
                dt_bias=(heads,), rate=(heads,), skip=(heads,), out_norm=(width,), o=(hidden, width))

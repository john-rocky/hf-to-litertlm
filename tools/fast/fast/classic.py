"""Decoders with affine LayerNorm and a single projection into GELU.

The GPT families can use an absolute position table. NeoX can run the second
norm in parallel with attention. Phi shares even the first norm.
"""
import json
import re

from . import earlier
from .errors import Refused
from .hf_experts import boolean, integer
from .hf_rotation import rope_settings
from .lengths import final_context
from .record import Config

GPT = dict(n_layer=12, n_embd=768, n_head=12, n_positions=1024, n_inner=None, vocab_size=50257,
           layer_norm_epsilon=1e-5, scale_attn_weights=True, scale_attn_by_inverse_layer_idx=False,
           reorder_and_upcast_attn=False, activation_function="gelu_new")
NEOX = dict(num_hidden_layers=44, hidden_size=6144, num_attention_heads=64, intermediate_size=24576,
            vocab_size=50432, use_parallel_residual=True, attention_bias=True)
PHI = dict(num_hidden_layers=24, hidden_size=2048, num_attention_heads=32, intermediate_size=8192,
           vocab_size=51200, num_key_value_heads=None)
DEFAULTS = earlier.DEFAULTS | {"gpt2": GPT, "gpt_neox": NEOX, "phi": PHI}
GPT_UNUSED = ("attn_pdrop _num_labels n_ctx summary_activation summary_first_dropout summary_last_dropout "
              "summary_proj_to_labels summary_type summary_use_proj")


def pairs(**names):
    return {role + suffix: path + end for role, path in names.items() for suffix, end in (("", ".weight"), ("_bias", ".bias"))}


def types(Type):
    return earlier.types(Type, config, pairs) | {
        "gpt2": Type("GPT2LMHeadModel", loader=config, tied=True, begin={"transformer.": ""},
                     tensors=dict(embed="wte.weight", position="wpe.weight",
                                  **pairs(norm="ln_f", in_norm="ln_1", post_norm="ln_2", o="attn.c_proj",
                                          up="mlp.c_fc", down="mlp.c_proj")),
                     joined=pairs(qkv="attn.c_attn")),
        "gpt_neox": Type("GPTNeoXForCausalLM", loader=config,
                         tensors=dict(embed="gpt_neox.embed_in.weight",
                                      **pairs(norm="gpt_neox.final_layer_norm", in_norm="input_layernorm",
                                              post_norm="post_attention_layernorm", o="attention.dense",
                                              up="mlp.dense_h_to_4h", down="mlp.dense_4h_to_h")),
                         joined=pairs(qkv="attention.query_key_value")),
        "phi": Type("PhiForCausalLM", loader=config,
                    tensors=pairs(norm="model.final_layernorm", head="lm_head", in_norm="input_layernorm",
                                  o="self_attn.dense", up="mlp.fc1", down="mlp.fc2")),
    }


def canonical(kind, name):
    if kind in ("GPT2LMHeadModel", "GPTBigCodeForCausalLM", "GPTNeoForCausalLM", "FalconForCausalLM", "BloomForCausalLM"):
        if kind == "GPTNeoForCausalLM" and re.fullmatch(r"h\.\d+\.attn\.attention\.(masked_)?bias", name):
            return None
        if kind in ("GPT2LMHeadModel", "GPTBigCodeForCausalLM") and re.fullmatch(r"h\.\d+\.attn\.(masked_)?bias", name):
            return None
        if name.startswith("h."):
            return "model.layers." + name[2:]
    if kind == "GPTNeoXForCausalLM":
        if re.fullmatch(r"gpt_neox\.layers\.\d+\.attention\.(masked_)?bias", name):
            return None
        if name == "embed_out.weight":
            return "lm_head.weight"
        if name.startswith("gpt_neox.layers."):
            return "model." + name[len("gpt_neox."):]
    return name


def positive(value, name):
    if type(value) not in (int, float) or not 2**-126 <= value <= 3.4028234663852886e38:
        raise Refused(f"Give a positive finite 32-bit number for {name}.")
    return value


def rotary(c, d, phi, *, full=False):
    from .hf_config import in_groups

    rope = rope_settings(c)
    if rope.pop("rope_type", "default") != "default":
        raise Refused("Use default rope_type for this decoder.")

    def number(key, old, default):
        value = positive(rope.pop(key, c.get(old, default)), key)
        if old in c and positive(c[old], old) != value:
            raise Refused(f"Give one value for {old} and rope_parameters.{key}.")
        return value

    theta = number("rope_theta", "rope_theta" if phi else "rotary_emb_base", 10000.)
    if full:
        if rope or d is not None and d % 2:
            raise Refused("Use default full rotation with an even head width.")
        return dict(theta=theta)
    share = number("partial_rotary_factor", "partial_rotary_factor" if phi else "rotary_pct", .5 if phi else .25)
    if rope:
        raise Refused(f"Check the unsupported rotary setting {min(rope)}.")
    if share > 1:
        raise Refused("Turn at most the whole head with the rotary fraction.")
    turned = in_groups(int(d * share), d)
    return dict(theta=theta, turned=turned if turned != d else 0)


def checked(settings, defaults, allowed, fixed):
    """Refuse any switch that would change the decoder before looking for its weights."""
    kind = settings["model_type"]
    for name, value in fixed.items():
        given = boolean(settings, name, value) if type(value) is bool else settings.get(name, value)
        if type(given) is not type(value) or given != value:
            raise Refused(f"Use {kind} with {name} set to {json.dumps(value)}.")
    if extra := settings.keys() - allowed - defaults.keys() - fixed.keys():
        raise Refused(f"Check the unsupported {kind} setting {min(extra)} in config.json.")
    return defaults | settings


def config(settings, context):
    from .hf_config import DECODERS, GENERATION, SILENT, check_class, choose_context

    kind = settings["model_type"]
    if kind in earlier.DEFAULTS:
        return earlier.config(settings, context)
    gpt, phi = kind == "gpt2", kind == "phi"
    check_class(settings, DECODERS[kind].name)
    fixed = dict(add_cross_attention=False, is_encoder_decoder=False, mlp_bias=True, lm_head_bias=phi)
    allowed = SILENT | GENERATION | {"tie_word_embeddings", "is_decoder"}
    defaults = DEFAULTS[kind]
    if gpt:
        fixed.update(attention_bias=True)
        allowed.update(GPT_UNUSED.split())
    else:
        defaults = defaults | dict(max_position_embeddings=2048, layer_norm_eps=1e-5)
        fixed.update(hidden_act="gelu_new" if phi else "gelu")
        allowed.update(("rope_scaling", "rope_parameters"))
        if phi:
            fixed.update(qk_layernorm=False, attention_bias=True)
            allowed.update(("partial_rotary_factor", "rope_theta", "head_dim"))
        else:
            allowed.update(("rotary_pct", "rotary_emb_base", "hidden_dropout", "classifier_dropout"))
    c = checked(settings, defaults, allowed, fixed)
    boolean(c, "tie_word_embeddings", gpt)
    keys = ("n_layer", "n_embd", "n_head", "n_positions") if gpt else (
        "num_hidden_layers", "hidden_size", "num_attention_heads", "max_position_embeddings")
    layers, h, heads, maximum = (integer(c, key) for key in keys)
    if h % heads:
        raise Refused("Give a hidden size divisible by the number of attention heads.")
    d = integer(c, "head_dim") if phi and "head_dim" in c else h // heads
    kv = integer(c, "num_key_value_heads") if c.get("num_key_value_heads") is not None else heads
    eps = "layer_norm_epsilon" if gpt else "layer_norm_eps"
    if gpt:
        activation = c["activation_function"]
        if activation not in ("gelu", "gelu_fast", "gelu_pytorch_tanh", "gelu_new"):
            raise Refused("Use gelu, gelu_fast, gelu_pytorch_tanh or gelu_new for activation_function.")
        width = 4 * h if c["n_inner"] is None else integer(c, "n_inner")
        fields = dict(theta=10000., learned_positions=maximum, unrotated=tuple(range(layers)),
                      inverse_layer_scale=boolean(c, "scale_attn_by_inverse_layer_idx"),
                      q_scale=0. if boolean(c, "scale_attn_weights") else 1.)
        if boolean(c, "reorder_and_upcast_attn"):
            fields["activation_note"] = "fp32"
    else:
        activation = fixed["hidden_act"]
        width = integer(c, "intermediate_size")
        fields = rotary(c, d, phi)
    reason = "The learned position table has only {} rows" if gpt else "The model was made for {} positions"
    cache = choose_context(context, [(maximum, reason)])
    if gpt:
        earlier.stay_inside(cache, maximum)
    bias = boolean(c, "attention_bias", True)
    try:
        result = Config(layers, h, heads, kv, d, width, integer(c, "vocab_size"), cache, norm_eps=positive(c[eps], eps),
                        centered_norms=True, layer_norm_bias=True, qkv_bias=bias, o_bias=bias, mlp_bias=True,
                        head_bias=phi, ungated=True, activation="gelu" if activation == "gelu" else "gelu_tanh",
                        side_by_side=phi, parallel_mlp=boolean(c, "use_parallel_residual"), **fields)
    except ValueError as why:
        raise Refused(f"Check the {kind} sizes in config.json ({why}).") from None
    return final_context(result, context, maximum)

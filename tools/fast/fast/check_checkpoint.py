"""Validate expert checkpoints independently for the weights and numerical checks."""
import json
import math
import re
from pathlib import Path

import numpy as np

from . import ocr, check_corrected, check_laguna, check_latent, check_rotation, fp8, read_hf
from .check_expert_weights import Sources
from .check_vision_experts import CheckedWeight, Columns, VisionSources
from .errors import Refused, Unusable
from .expert_weights import Bank
from .given import context_for, largest_room, opened
from .hf_rotation import dynamic_ntk, read_rotation
from .library_names import REMARKS
from .read_hf import Original, Vector, Weight
from .wholes import FLAT_MINICPM, IDEFICS, INTERNVL, LLAVA, intern_decoder, llava_text, minicpm_defaults, minicpm_text
from .record import Config, ExpertConfig, ExpertMixedConfig, Mixture

# The authors give the two Qwens separate dense and expert widths.
FIELDS = ("hidden_size num_hidden_layers num_attention_heads num_key_value_heads vocab_size "
          "intermediate_size rms_norm_eps max_position_embeddings num_experts_per_tok num_experts").split()
VL = "qwen3_vl_moe_text"
ERNIE = "ernie4_5_moe"
SEED = "seed_oss"
DEFAULTS = {
    VL: (2048, 24, 16, 16, 151936, 5632, 1e-6, 128000, 4, 60),
    "mixtral": (4096, 32, 32, 8, 32000, 14336, 1e-5, 131072, 2, 8),
    "olmoe": (2048, 16, 16, None, 50304, 2048, 1e-5, 4096, 8, 64),
    "qwen2_moe": (2048, 24, 16, 16, 151936, 5632, 1e-6, 32768, 4, 60),
    "qwen3_moe": (2048, 24, 32, 4, 151936, 6144, 1e-6, 32768, 8, 128),
}
KINDS = set(DEFAULTS) | set(check_latent.KINDS) | set(check_corrected.KINDS) | {"laguna", "lfm2_moe", ocr.TEXT, ERNIE, SEED}


def with_defaults(settings):
    kind = settings["model_type"]
    if kind == "lfm2_moe":
        return dict(hidden_size=2048, num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
                    vocab_size=65536, intermediate_size=7168, norm_eps=1e-5, max_position_embeddings=128000,
                    num_experts_per_tok=4, num_experts=32, moe_intermediate_size=1792, num_dense_layers=2,
                    conv_L_cache=3, conv_bias=False, use_expert_bias=True, norm_topk_prob=True) | settings
    s = dict(zip(FIELDS, DEFAULTS[kind], strict=True)) | settings
    if kind == VL:
        s.setdefault("architectures", ["Qwen3VLMoeTextModel"])
        s.setdefault("norm_topk_prob", True)
        if s["num_key_value_heads"] is None:
            s["num_key_value_heads"] = s["num_attention_heads"]
    if "num_experts" not in settings and (kind == "mixtral" or "num_local_experts" in settings):
        default_count = s.pop("num_experts")
        s.setdefault("num_local_experts", default_count)
    if kind in ("mixtral", "olmoe"):
        if s["num_key_value_heads"] is None:
            s["num_key_value_heads"] = s["num_attention_heads"]
        if "intermediate_size" not in settings and "moe_intermediate_size" in s:
            s["intermediate_size"] = s["moe_intermediate_size"]
    else:
        s.setdefault("moe_intermediate_size", 768 if kind == "qwen3_moe" else 1408)
        if kind == "qwen2_moe":
            s.setdefault("shared_expert_intermediate_size", 5632)
    return s


# These settings describe the checkpoint, training, tokenization or returned data.
METADATA = set(REMARKS) | set("""
    attention_dropout attention_probs_dropout_prob bos_token_id
    chunk_size_feed_forward dropout dtype embd_pdrop end_token_id eos_token_id hidden_dropout_prob id2label
    initializer_range is_llama_config keys_to_ignore_at_inference label2id model_name model_version output_attentions output_hidden_states
    output_router_logits pad_token_id pretraining_tp problem_type resid_pdrop return_dict router_aux_loss_coef
    tokenizer_padding_side torch_dtype transformers.js_config transformers_version unk_token_id unsloth_fixed unsloth_version use_cache
""".split())
OPTIONS = set(FIELDS) | set("""
    model_type num_experts num_local_experts head_dim hidden_act norm_topk_prob moe_intermediate_size
    mlp_layer_types tie_word_embeddings layer_types max_window_layers sliding_window use_sliding_window
    original_max_position_embeddings partial_rotary_factor rope_parameters rope_scaling rope_theta
""".split())
CLASSES = {VL: "Qwen3VLMoeTextModel", SEED: "SeedOssForCausalLM", ERNIE: "Ernie4_5_MoeForCausalLM",
           "lfm2_moe": "Lfm2MoeForCausalLM", "mixtral": "MixtralForCausalLM", "olmoe": "OlmoeForCausalLM",
           "qwen2_moe": "Qwen2MoeForCausalLM", "qwen3_moe": "Qwen3MoeForCausalLM"}
OFF = {"attention_bias", "mlp_bias", "lm_head_bias", "rope_interleaved", "use_mrope", "is_encoder_decoder"}
ALIASES = dict(ffn_hidden_size="intermediate_size", kv_channels="head_dim", num_query_groups="num_key_value_heads",
               rotary_base="rope_theta", seq_length="max_position_embeddings", block_dim="hidden_size",
               conv_dim="hidden_size", conv_dim_out="hidden_size", num_heads="num_attention_heads", theta="rope_theta")


def validate(s):
    kind = s["model_type"]
    if kind in (VL, ERNIE, SEED):
        if s.get("sliding_window") is not None or s.get("max_window_layers") is not None or s.get("use_sliding_window"):
            raise Refused("Use full attention in the original.")
        types = s.get("layer_types")
        if types is not None and (not isinstance(types, list) or len(types) != s["num_hidden_layers"] or
                                  any(t not in ("attention", "full_attention") for t in types)):
            raise Refused("Check layer_types for full attention in the original.")
    if kind == VL and s["norm_topk_prob"] is not True:
        raise Refused("Normalize the chosen vision experts.")
    if s.get("architectures") != [CLASSES[kind]]:
        raise Refused(f"Check architectures for {kind} in the original.")
    keys = OPTIONS | METADATA | {"architectures"}
    if kind in (SEED, ERNIE):
        keys.difference_update("num_experts num_local_experts num_experts_per_tok moe_intermediate_size mlp_layer_types norm_topk_prob".split())
        if kind == SEED:
            keys.update(("attention_bias", "residual_dropout"))
            if type(s.get("attention_bias", True)) is not bool:
                raise Refused("Check attention_bias in the original.")
        else:
            from .hf_config import own_code
            if isinstance(s.get("auto_map"), dict):
                keys.update(own_code(s))
            keys.update(("_attn_implementation multi_token_pred_lambda moe_layer_start_index moe_layer_end_index moe_layer_interval moe_k "
                         "moe_num_experts moe_num_shared_experts moe_intermediate_size moe_norm_min").split())
            for key, value in dict(moe_gate="top2_fused", moe_capacity=[64]*3, moe_use_aux_free=True, use_bias=False).items():
                if key in s and (s[key] != value or type(s[key]) is not type(value)):
                    raise Refused(f"Check {key} in the original.")
                keys.add(key)
            for key in ("num_mtp_layers", "num_nextn_predict_layers"):
                if s.get(key) is not None and (type(s[key]) is not int or s[key] not in (0, 1)):
                    raise Refused(f"Check {key} in the original.")
                keys.add(key)
    elif kind == "lfm2_moe":
        if s.get("mlp_hidden_act", "silu") != "silu":
            raise Refused("The original needs silu for mlp_hidden_act.")
        keys.add("mlp_hidden_act")
        keys.update("conv_bias conv_L_cache num_dense_layers norm_eps use_expert_bias routed_scaling_factor tie_embedding".split())
        for key, value in dict(use_expert_bias=True, norm_topk_prob=True, conv_bias=False).items():
            if s[key] is not value:
                raise Refused(f"Check {key} in the original.")
        if s["conv_L_cache"] != 3 or s.get("sliding_window") is not None or s.get("use_sliding_window"):
            raise Refused("Use conv_L_cache of three and full attention in the original.")
    elif kind == "mixtral":
        keys.add("router_jitter_noise")
    elif kind != "olmoe":
        keys.update(("mlp_only_layers", "decoder_sparse_step"))
        if kind == "qwen2_moe":
            keys.update(("qkv_bias", "shared_expert_intermediate_size"))
        if kind == "qwen3_moe":
            if s.get("use_qk_norm") is True:
                keys.add("use_qk_norm")
            shared = s.get("shared_expert_intermediate_size")
            if shared is not None:
                if type(shared) is not int or shared != 0:
                    raise Refused("The original Qwen3 MoE needs an integer zero for shared_expert_intermediate_size.")
                keys.add("shared_expert_intermediate_size")
    for key in s.keys() - keys:
        value = s[key]
        if value is None or key in ALIASES and value == s.get(ALIASES[key]):
            continue
        if key == "auto_map" and isinstance(value, dict) and not value.keys() - {"AutoTokenizer"}:
            continue
        if (key in OFF or kind == SEED and key == "attention_out_bias") and value is False:
            continue
        if kind in (SEED, ERNIE, VL):
            raise Refused(f"The original uses an unsupported setting for {key}.")
        if key not in OFF | {"scoring_func", "router_score_func", "router_score_function", "capacity_policy", "mlp_hidden_act", "topk_method", "clip_qkv"}:
            if value is False or isinstance(value, str):
                continue
        raise Refused(f"The original uses an unsupported setting for {key}.")
    if s.get("hidden_act", "silu") != "silu":
        raise Refused("The original needs silu for hidden_act.")
    for key in ("use_sliding_window", "qkv_bias"):
        if key in s and type(s[key]) is not bool and not (kind == "olmoe" and s[key] is None):
            raise Refused(f"The original needs true or false for {key}.")
    if kind == "olmoe":
        for key in ("sliding_window", "max_window_layers", "use_sliding_window"):
            if s.get(key) is not None and not (key == "use_sliding_window" and s[key] is False):
                raise Refused(f"The original cannot use {key} with full attention.")
    if kind == "mixtral" and "use_sliding_window" in s and s["use_sliding_window"] != (s.get("sliding_window") is not None):
        raise Refused("The original has contradictory use_sliding_window and sliding_window settings.")
    if kind == "qwen2_moe" and "max_window_layers" in s:
        if type(s["max_window_layers"]) is not int or s["max_window_layers"] < 0:
            raise Refused("The original needs a nonnegative integer for max_window_layers.")


def rotation_for(s, width):
    rope = check_rotation.declarations(s)
    if s.get("rope_theta", 1) is None and "rope_theta" not in rope:
        raise Refused("Check rope_theta in the original.")
    base = 1000000. if s["model_type"] in ("mixtral", "lfm2_moe") else 10000.
    if s["model_type"] in (ERNIE, VL):
        base = 500000.
    if s["model_type"] == VL:
        if rope.get("rope_type", "default") != "default" or rope.pop("mrope_interleaved", True) is not True:
            raise Refused("Check the interleaved rotation of the vision decoder.")
        sections = rope.pop("mrope_section", None)
        if sections is not None and not (isinstance(sections, list) and len(sections) == 3 and
                all(type(x) is int and x > 0 for x in sections) and sum(sections) <= width // 2):
            raise Refused("Check mrope_section in the original.")
    theta = None
    for group in (s, rope):
        value = group.get("rope_theta")
        if value is not None:
            if type(value) not in (float, int) or not 0 < value <= 3.4028234663852886e38 or theta not in (None, value):
                raise Refused("The original needs one positive finite value for rope_theta.")
            theta = value
        if group.get("partial_rotary_factor") not in (None, 1):
            raise Refused("The original needs partial_rotary_factor equal to one.")

    rope.pop("rope_theta", None)
    rope.pop("partial_rotary_factor", None)
    before = "original_max_position_embeddings"
    if s.get(before) and rope.get(before, s[before]) != s[before]:
        raise Refused(f"The original gives two values for {before}.")
    method = rope.get("rope_type", "default")
    if method == "default":
        rope.pop(before, None)
    elif method not in ("yarn", "llama3"):
        raise Refused(f"The original has an unsupported rope_type of {method}.")
    elif s.get(before):
        rope[before] = s[before]
    return read_rotation(rope, base if theta is None else theta, width, s["max_position_embeddings"])


def routing(s, layers):
    mixtral = s["model_type"] == "mixtral"
    n = s.get("num_experts", s.get("num_local_experts"))
    if type(n) is not int or n < 0 or s.get("num_local_experts") not in (None, n):
        raise Refused("Check num_experts and num_local_experts in the original.")
    excluded = [] if s.get("mlp_only_layers") is None else s["mlp_only_layers"]
    if not isinstance(excluded, list) or any(type(i) is not int or i not in range(layers) for i in excluded):
        raise Refused(f"Check mlp_only_layers = {excluded} in the original.")
    step = s.get("decoder_sparse_step", 1)
    if type(step) is not int or step < 1:
        raise Refused(f"Check decoder_sparse_step = {step} in the original.")
    routed = set(range(step - 1, layers, step)).difference(excluded) if n else set()
    kinds = s.get("mlp_layer_types")
    if kinds is not None and kinds != ["sparse" if i in routed else "dense" for i in range(layers)]:
        raise Refused("The original mlp_layer_types disagrees with the expert schedule.")
    sparse = tuple(sorted(routed))
    width = s.get("moe_intermediate_size")
    normalized = s.get("norm_topk_prob", mixtral)
    if type(normalized) is not bool:
        raise Refused(f"Check norm_topk_prob = {normalized} in the original.")
    if mixtral or s["model_type"] == "olmoe":
        if len(sparse) != layers:
            raise Refused("The original needs experts in every layer.")
        if mixtral and not normalized:
            raise Refused("Mixtral needs normalized softmax in every layer.")
        if width not in (None, s["intermediate_size"]):
            raise Refused("The original moe_intermediate_size and intermediate_size disagree.")
        width = s["intermediate_size"]
    mix = Mixture(n, s["num_experts_per_tok"], width, "chosen" if normalized else "all") if sparse else None
    return sparse, mix


WRAPPERS = {
    "kimi_vl": ("deepseek_v3",),
    **dict.fromkeys(LLAVA, ("qwen2", "mistral", "llama")),
    "idefics3": ("llama",),
    "smolvlm": ("llama",),
    "internvl": ("qwen2", "qwen3", "qwen3_moe", "llama"),
    "internvl_chat": ("qwen2", "qwen3", "qwen3_moe", "llama", "internlm2"),
    "muse_glimmer": ("muse_glimmer_text",),
    "granite_docling": ("granite_docling_text",),
    "llava_onevision2_5": ("qwen3_5_text",),
    "paddleocr_vl": ("paddleocr_vl_text",),
    "mistral3": {"llama", "mistral", "ministral3", "mistral4"},
    "qwen3_5": {"qwen3_5_text"},
    "qwen3_5_moe": {"qwen3_5_moe_text"},
    "qwen3_vl": {"qwen3_vl_text"},
    "qwen3_vl_moe": {VL},
    "minicpmv4_6": {"qwen3_5_text"},
    "minicpmv4_7": {"qwen3_5_text", "qwen3_5_moe_text"},
    "minicpm_ocr": {"qwen3_5_text"},
    "lfm2_vl": {"lfm2"},
    "lfm3_vl": {"lfm3"},
}


def decoder(outer):
    outer = minicpm_defaults(outer)
    if not isinstance(outer, dict) or not isinstance(outer.get("model_type"), str):
        raise Refused("Check model_type in the original decoder settings.")
    if outer["model_type"] == "got_ocr2":
        return ocr.got_settings(outer)["text_config"]
    if outer["model_type"] in ocr.KINDS:
        return ocr.language(outer)[0]
    if outer["model_type"] in ("qwen2_vl", "qwen2_5_vl"):
        text = outer.get("text_config", outer)
        kind = outer["model_type"]
        if not isinstance(text, dict) or text.get("model_type") not in (kind, kind + "_text", "qwen2"):
            raise Refused("Check the original Qwen2 vision text_config.")
        return text | {"model_type": "qwen2"}
    if outer["model_type"] == "phi3_v":
        return outer | {"model_type": "phi3"}
    if outer["model_type"] in FLAT_MINICPM:
        return outer | {"model_type": minicpm_text(outer)}
    if outer["model_type"] == "paddleocr_vl" and outer.get("text_config") is None:
        return outer | {"model_type": "paddleocr_vl_text"}
    if outer["model_type"] in INTERNVL:
        outer = intern_decoder(outer)
    c = outer.get("text_config", outer)
    if outer["model_type"] == "kimi_vl" and c is not outer and isinstance(c, dict):
        c = {"model_type": "deepseek_v3"} | c
    if not isinstance(c, dict) or not isinstance(c.get("model_type"), str):
        raise Refused("Check text_config in the original for a decoder and model_type.")
    if c is not outer:
        fits = {"qwen3"} if outer["model_type"] == "mistral3" and outer.get("architectures") == ["LightOnOCRForConditionalGeneration"] else WRAPPERS.get(outer["model_type"], ())
        if c["model_type"] not in fits:
            raise Refused(f"Check model_type {outer['model_type']} with {c['model_type']} in text_config.")
        nested = c.get("rope_scaling") or c.get("rope_parameters")
        inside = nested | c if isinstance(nested, dict) else c
        for key in outer.keys() & inside.keys() - METADATA - {"model_type", "architectures", "auto_map", "tie_word_embeddings"}:
            # Idefics reads decoder settings from text_config alone.
            if outer["model_type"] not in IDEFICS and outer[key] != inside[key]:
                raise Refused(f"Check {key} inside and outside the original text_config.")
    if "num_hidden_layers" in c and c["num_hidden_layers"] is None:
        raise Refused("Check num_hidden_layers in the original.")
    return llava_text(outer) if outer["model_type"] in LLAVA else c


def dimensions(settings, context, text=None):
    if text is None:
        text = decoder(settings)
    if text["model_type"] not in KINDS:
        raise Refused("Check model_type for a supported original expert decoder.")
    if text["model_type"] == ocr.TEXT:
        ocr.configuration(text, None)
        if opened(context) > text["max_position_embeddings"]:
            raise Refused("The context exceeds max_position_embeddings.")
        layers = tuple(range(text["first_k_dense_replace"], text["num_hidden_layers"]))
        width = text["moe_intermediate_size"]
        mix = Mixture(text["n_routed_experts"], text["num_experts_per_tok"], width, "all")
        extra = {}
        cls = ocr.Unlimited if settings["model_type"] == "unlimited_ocr" else ExpertConfig
        if settings["model_type"] == ocr.DASH:
            from .ocr_dash import Dash
            cls = Dash
            extra["page_id"] = settings["sparse_attention_config"]["page_token_id"]
        return cls(text["num_hidden_layers"], text["hidden_size"], text["num_attention_heads"],
                            text["num_key_value_heads"], text["hidden_size"] // text["num_attention_heads"],
                            text["intermediate_size"], text["vocab_size"], context, 10000., 1e-6,
                            expert_layers=layers, shared_layers=layers, shared_width=width * text["n_shared_experts"], mixture=mix, **extra)
    if text["model_type"] == "laguna":
        return check_laguna.dimensions(text, context)
    if text["model_type"] in check_corrected.KINDS:
        return check_corrected.dimensions(text, context)
    if text["model_type"] in check_latent.KINDS:
        return check_latent.dimensions(settings, context, text)
    simple = text["model_type"] in (SEED, ERNIE)
    s = dict(text) if simple else with_defaults(text)
    if s["model_type"] == SEED:
        s.setdefault("head_dim", 128)
        if s.get("num_key_value_heads") is None:
            s["num_key_value_heads"] = s["num_attention_heads"]
    for key in set(FIELDS) - {"rms_norm_eps", "num_experts", "num_experts_per_tok"}:
        if type(s[key]) is not int or s[key] < 1:
            raise Refused(f"The original needs a positive integer for {key}.")
    layers, h, heads = (s[key] for key in ("num_hidden_layers", "hidden_size", "num_attention_heads"))
    d = h // heads if s.get("head_dim") is None else s["head_dim"]
    mixtral = s["model_type"] == "mixtral"
    olmoe = s["model_type"] == "olmoe"
    qwen2 = s["model_type"] == "qwen2_moe"
    validate(s)
    eps = s["norm_eps"] if s["model_type"] == "lfm2_moe" else s["rms_norm_eps"]
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise Refused("The original needs a positive finite rms_norm_eps.")
    if opened(context) > s["max_position_embeddings"]:
        raise Refused("The requested context exceeds max_position_embeddings in the original.")
    if olmoe and d * heads != h:
        raise Refused("The original needs head_dim times num_attention_heads to equal hidden_size.")
    kv = s["num_key_value_heads"]
    if heads % kv:
        raise Refused("The original needs num_key_value_heads to divide num_attention_heads.")
    if type(d) is not int or d <= 0 or d % 2 or s.get("head_dim") is None and h % heads:
        raise Refused("Check head_dim, hidden_size and num_attention_heads in the original.")
    if simple:
        return full_attention(s, context, d)
    if s["model_type"] == "lfm2_moe":
        first, kinds = s["num_dense_layers"], s.get("layer_types")
        if type(first) is not int or first not in range(layers):
            raise Refused("Check num_dense_layers in the original.")
        if not isinstance(kinds, list) or len(kinds) != layers or any(k not in ("conv", "full_attention") for k in kinds):
            raise Refused("Check layer_types in the original.")
        conv = tuple(i for i, k in enumerate(kinds) if k == "conv")
        total = check_rotation.rotary_number("routed_scaling_factor", s.get("routed_scaling_factor", 1.))
        if check_rotation.declarations(s).get("rope_type", "default") != "default":
            raise Refused("Check rope_type in the original.")
        mix = Mixture(s["num_experts"], s["num_experts_per_tok"], s["moe_intermediate_size"],
                      "sigmoid", bias=True, total=total, epsilon=1e-6)
        return ExpertMixedConfig(layers, h, heads, kv, d, s["intermediate_size"], s["vocab_size"], context,
                                 rotation_for(s, d).base, eps, qk_norm="before", conv_layers=conv, conv_length=3,
                                 expert_layers=tuple(range(first, layers)), mixture=mix)
    sparse, mix = routing(s, layers)
    window = s.get("sliding_window", 4096) if s.get("use_sliding_window") else None
    if mixtral:
        window = s.get("sliding_window")
    if window is not None and (type(window) is not int or window <= 0) or qwen2 and s.get("use_sliding_window") and not window:
        raise Refused(f"Check sliding_window = {window} in the original.")
    local = tuple(range(layers)) if window and window < largest_room(context) else ()
    shared = {}
    if qwen2:
        if s.get("layer_types") is None:
            local = tuple(i for i in local[::2] if i < s.get("max_window_layers", 28))
        else:
            attention = s["layer_types"]
            if len(attention) != layers or set(attention) - {"full_attention", "sliding_attention"} or not window and "sliding_attention" in attention:
                raise Refused(f"Check layer_types = {attention} in the original.")
            local = tuple(i for i in local if attention[i] == "sliding_attention")
        shared["qkv_bias"] = s.get("qkv_bias", True)
        if sparse:
            if type(s["shared_expert_intermediate_size"]) is not int or s["shared_expert_intermediate_size"] < 1:
                raise Refused("The original needs a positive integer for shared_expert_intermediate_size.")
            shared.update(shared_width=s["shared_expert_intermediate_size"], shared_layers=sparse, gated_shared=sparse)
    elif s.get("layer_types") is not None:
        wanted = {"sliding_attention"} if window else {"attention", "full_attention"}
        if len(s["layer_types"]) != layers or set(s["layer_types"]) - wanted:
            raise Refused(f"Check layer_types = {s['layer_types']} in the original.")
    if s["model_type"] == "qwen3_moe" and (plain := dynamic_ntk(s)):
        if largest_room(context) > s["max_position_embeddings"]:
            raise Refused(f"The original changes rotation beyond {s['max_position_embeddings']} positions.")
        s = plain
    rotation = rotation_for(s, d)
    if rotation.longest and opened(context) > rotation.longest:
        raise Refused("The requested context exceeds original_max_position_embeddings in the original.")
    if mix:
        shared.update(expert_layers=sparse, mixture=mix)
    record = ExpertConfig if mix else Config
    return record(layers, h, heads, kv, d, s["intermediate_size"], s["vocab_size"], context, rotation.base, eps,
                  qk_norm="none" if mixtral or qwen2 else "whole" if olmoe else "before",
                  frequencies=rotation.frequencies, rope_gain=rotation.gain,
                  window=window if local else 0, window_layers=local, **shared)


def full_attention(s, context, d):
    """Derive the dense and routed widths from the original layer numbers."""
    seed = s["model_type"] == SEED
    r = rotation_for(s, d)
    n = s["num_hidden_layers"]
    fields = dict(qkv_bias=seed and s.get("attention_bias", True))
    if not seed:
        begin, end, step = (s.get("moe_layer_" + key, default) for key, default in (("start_index", 1), ("end_index", -1), ("interval", 1)))
        if any(type(x) is not int for x in (begin, end, step)) or step < 1:
            raise Refused("Check the original expert layer interval.")
        if end == -1:
            end = n - 1
        if not 0 <= begin <= end < n:
            raise Refused("Check the original expert layer range.")
        chosen = tuple(i for i in range(step - 1, n, step) if begin <= i <= end)
        shared = s.get("moe_num_shared_experts", 2)
        if type(shared) is not int or shared < 0:
            raise Refused("Check moe_num_shared_experts in the original.")
        if chosen:
            m = Mixture(s.get("moe_num_experts", 64), s.get("moe_k", 6), s.get("moe_intermediate_size", 1536),
                        "corrected", bias=True, minimum=s.get("moe_norm_min", 1e-12))
            fields.update(expert_layers=chosen, shared_layers=chosen if shared else (), shared_width=shared*m.width,
                          mixture=m, activation_note="fp32")
    cls = ExpertConfig if "mixture" in fields else Config
    return cls(n, s["hidden_size"], s["num_attention_heads"], s["num_key_value_heads"], d, s["intermediate_size"],
               s["vocab_size"], context, r.base, s["rms_norm_eps"], frequencies=r.frequencies, rope_gain=r.gain, **fields)


def tied(settings):
    if settings["model_type"] == "qwen3_vl_moe" and settings.get("tie_word_embeddings") is not None:
        from .hf_decoder import ties, validate
        validate(settings)
        return ties(settings, dict(settings["text_config"]))["tie_word_embeddings"]
    if settings["model_type"] in (ERNIE, VL) and "tie_word_embeddings" not in settings:
        return True
    if settings["model_type"] == "lfm2_moe":
        value = settings.get("tie_embedding", settings.get("tie_word_embeddings", True))
        if type(value) is not bool:
            raise Refused("Check tie_word_embeddings in the original.")
        return value
    return check_latent.tied(intern_decoder(settings) if settings["model_type"] in INTERNVL else settings)


def lfm_weights(c):
    h, d = c.hidden, c.head_dim
    yield "model.embed_tokens.weight", "embed", "table", (c.vocab, h)
    yield "model.embedding_norm.weight", "norm", "last norm", (h,)
    yield "lm_head.weight", "head", "head", (c.vocab, h)
    for i in range(c.layers):
        p = f"model.layers.{i}."
        yield p + "operator_norm.weight", "in_norm", "first norm", (h,)
        yield p + "ffn_norm.weight", "post_norm", "second norm", (h,)
        if i in c.conv_layers:
            yield p + "conv.in_proj.weight", "abc", "a b c", (3 * h, h)
            yield p + "conv.conv.weight", "filter", "filter", (h, 1, 3)
            yield p + "conv.out_proj.weight", "o", "o", (h, h)
        else:
            for part in "qkv":
                rows = (c.heads if part == "q" else c.kv_heads) * d
                yield p + f"self_attn.{part}_proj.weight", part, part, (rows, h)
            for part in "qk":
                yield p + f"self_attn.{part}_layernorm.weight", part + "n", part + "n", (d,)
            yield p + "self_attn.out_proj.weight", "o", "o", (h, c.heads * d)
        if i in c.expert_layers:
            yield p + "feed_forward.gate.weight", "expert_router", "expert_router", (c.mixture.experts, h)
            yield p + "feed_forward.expert_bias", "expert_bias", "expert bias", (c.mixture.experts,)
        else:
            for j, part in enumerate(("gate", "down", "up"), 1):
                shape = (h, c.ffn) if j == 2 else (c.ffn, h)
                yield p + f"feed_forward.w{j}.weight", part, part, shape


def expected(c, kind=None):
    """Checkpoint name, decoder role, name in the weights check, shape."""
    if kind == "lfm2_moe":
        yield from lfm_weights(c)
        return
    h, d = c.hidden, c.head_dim
    yield "model.embed_tokens.weight", "embed", "table", (c.vocab, h)
    yield "model.norm.weight", "norm", "last norm", (h,)
    yield "lm_head.weight", "head", "head", (c.vocab, h)
    for i in range(c.layers):
        p = f"model.layers.{i}."
        yield p + "input_layernorm.weight", "in_norm", "first norm", (h,)
        yield p + "post_attention_layernorm.weight", "post_norm", "second norm", (h,)
        if c.latent:
            yield from check_latent.expected(c, p)
        else:
            heads = c.heads_at(i)
            if c.head_gates:
                yield p + "self_attn.g_proj.weight", "head_gate", "head gate", (heads, h)
            for part in "qkv":
                rows = (heads if part == "q" else c.kv_heads) * d
                yield p + f"self_attn.{part}_proj.weight", part, part, (rows, h)
                if c.qkv_bias:
                    yield p + f"self_attn.{part}_proj.bias", part + "_bias", part + " bias", (rows,)
                if c.qk_norm != "none" and part != "v":
                    yield p + f"self_attn.{part}_norm.weight", part + "n", part + "n", (rows if c.qk_norm == "whole" else d,)
            yield p + "self_attn.o_proj.weight", "o", "o", (h, heads * d)
        if getattr(c, "dash", False):
            for part in "kq":
                stem = p + "self_attn.dash_router." + part
                yield stem + "_proj.weight", "idx_" + part, "idx_" + part, (d, h)
                yield stem + "_norm.weight", "idx_" + part + "n", "idx_" + part + "n", (d,)
            yield p + "self_attn.dash_router.head_cls", "head_cls", "head_cls", (d,)
        prefix, width = p + "mlp.", c.ffn
        if i in c.expert_layers:
            yield p + "mlp.gate.weight", "expert_router", "expert_router", (c.mixture.experts, h)
            if kind == ERNIE:
                yield p + "mlp.moe_statics.e_score_correction_bias", "expert_bias", "expert bias", (1, c.mixture.experts)
            elif c.mixture.bias:
                correction = check_laguna.CORRECTION if kind == "laguna" else "mlp.gate.e_score_correction_bias"
                yield p + correction, "expert_bias", "expert bias", (c.mixture.experts,)
            if i not in c.shared_layers:
                continue
            if i in c.gated_shared:
                yield p + "mlp.shared_expert_gate.weight", "shared_gate", "shared_gate", (1, h)
            prefix, width = p + ("mlp.shared_experts." if c.latent or kind == ERNIE or kind in ocr.KINDS or kind in check_corrected.KINDS else "mlp.shared_expert."), c.shared_width
        for part in ("gate", "up", "down"):
            shape = (h, width) if part == "down" else (width, h)
            yield prefix + f"{part}_proj.weight", part, part, shape


def decoder_tensors(outer, text, raw):
    """Leave original tensor names intact until FP8 scales have been paired."""
    kind = text["model_type"]
    if kind == ERNIE:
        return {k: v for k, v in raw.items() if not re.search(r"(?:^|\.)mtp[_.]", k)}
    if kind == VL:
        found = {}
        for name, value in raw.items():
            if name.startswith("model.visual."):
                continue
            key = name.replace("model.language_model.", "model.", 1)
            if key in found:
                raise Refused(f"Give just one weight for {key}.")
            found[key] = value
        return found
    if kind == ocr.TEXT:
        return {k: v for k, v in raw.items() if not k.startswith(ocr.eyes(outer))}
    if kind in check_corrected.KINDS:
        skip = check_corrected.prediction_layers(text)
    elif kind in check_latent.KINDS:
        skip = check_latent.prediction_layers(text)
    elif kind == "laguna":
        skip = range(0)
    else:
        return raw
    found = {}
    for key, entry in raw.items():
        name = key
        if outer is not text:
            name = key.removeprefix("language_model.")
            if name.removeprefix("model.").startswith(("vision_tower.", "multi_modal_projector.")):
                continue
        if name.startswith(("mtp.", "model.mtp.", "model.mtp_layers.", "mtp_layers.")):
            continue
        layer = re.match(r"model\.layers\.(0|[1-9][0-9]*)\.", name)
        if layer and int(layer[1]) in skip:
            continue
        found[key] = entry
    return found


def tensors_of(folder, outer=None, text=None, *, everything=False):
    """{name: (file, byte offset, type, shape)} of the decoder in all safetensors files of the model, or of `everything` in them."""
    try:
        from . import check_fp8
        from .check_rounding import NOT_THE_DECODER

        raw = read_hf.read_tensors(folder, keep_rotary=everything)
        if everything:
            return {name: (path, offset, kind, shape or [1]) for name, (path, kind, shape, offset) in raw.items()}
        if outer is None and (folder / "config.json").is_file():
            outer = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if outer is not None:
            if text is None:
                text = decoder(outer)
            kind = text["model_type"]
            if outer["model_type"] == "phi3_v":
                raw = {k: v for k, v in raw.items() if not k.startswith("model.vision_embed_tokens.")}
            if outer["model_type"] in FLAT_MINICPM:  # everything but llm. belongs to its eyes, ears and voice
                if minicpm_text(outer, raw) != kind:
                    raise Refused("Check the MiniCPM decoder against its weights.")
                other = {k.split(".")[0] for k in raw} - {"llm", "vpm", "resampler", "apm", "audio_projection_layer", "tts"}
                if other:
                    raise Refused(f"The original has unexpected tensors that begin with {min(other)}.")
                raw = {k.removeprefix("llm."): v for k, v in raw.items() if k.startswith("llm.")}
            for name in raw:
                layer = re.match(r"^(?:(?:model|language_model)\.)*layers\.([^.]+)\.", name)
                if layer and not re.fullmatch(r"0|[1-9][0-9]*", layer[1]):
                    raise Refused(f"Check the decimal layer number in {name} for leading zeros or other characters.")
            raw = {k: v for k, v in raw.items() if not k.endswith("rotary_emb.inv_freq")}
            if outer["model_type"] in INTERNVL:
                decoder_weights = {}
                for name, value in raw.items():
                    if name.removeprefix("model.").startswith(("vision_model.", "mlp1.", "vision_tower.", "multi_modal_projector.")):
                        continue
                    key = name.replace("model.language_model.", "model.", 1).removeprefix("language_model.")
                    if key in decoder_weights:
                        raise Refused(f"Give just one InternVL weight for {key}.")
                    decoder_weights[key] = value
                raw = decoder_weights
            if kind in KINDS:
                raw = decoder_tensors(outer, text, raw)
            else:
                raw = {k: v for k, v in raw.items() if not re.sub(r"^(model\.|language_model\.)+", "", k).startswith(NOT_THE_DECODER)}
        entries = check_fp8.paired(raw, outer)
    except Unusable as why:
        raise Refused(str(why)) from None
    return {name: (path, offset, kind, shape or [1]) for name, (path, kind, shape, offset) in entries.items()}


def read(folder, settings, context, text=None):
    """Validate the list of ordinary tensors and the locations of each expert's rows."""
    from .check_sources import NUMBERS, mapped_tensor

    if text is None:
        text = decoder(settings)
    try:
        c = dimensions(settings, context, text)
    except (ValueError, KeyError, TypeError, ArithmeticError) as why:
        raise Refused(f"Check the original expert settings ({why}).") from None
    entries = tensors_of(folder, settings, text)
    if c.latent:
        entries = check_latent.entries(settings, entries)
    if getattr(c, "dash", False):
        for i in range(c.layers):
            for side in "qk":
                for role, shape in (("norm", (c.head_dim,)), ("proj", (c.head_dim, c.hidden))):
                    name = f"model.layers.{i}.self_attn.indexer.{side}_{role}.weight"
                    entry = entries.pop(name, None)
                    if not entry or tuple(entry[3]) != shape or entry[2] not in NUMBERS:
                        raise Refused(f"The original needs {name} of shape {shape} with floating point weights.")
    old = {i for i in c.expert_layers if settings["model_type"] in ("mixtral", "minimax_m2") and f"model.layers.{i}.block_sparse_moe.gate.weight" in entries}
    table = entries.get("model.embed_tokens.weight")
    tensors = []
    for name, role, part, shape in expected(c, settings.get("model_type")):
        i = int(name.split(".")[2]) if name.startswith("model.layers.") else None
        if role == "expert_bias" and settings["model_type"] == "minimax_m2":
            branch = "block_sparse_moe" if i in old else "mlp"
            name = f"model.layers.{i}.{branch}.e_score_correction_bias"
        if role == "expert_router" and i in old:
            name = f"model.layers.{i}.block_sparse_moe.gate.weight"
        shared = role == "head" and tied(settings)
        entry = entries.pop(name, None)
        if entry is None and not shared:
            raise Refused(f"The original needs {name} for its layer schedule.")
        if entry and role == "q" and text["model_type"] in check_corrected.KINDS and entry[3] and entry[3][0] != shape[0]:
            rows = entry[3][0]
            actual = rows // c.heads if rows % c.heads == 0 else f"{rows}/{c.heads}"
            raise Refused(f"The original needs head_dim {c.head_dim} ({shape[0]} rows) but {name} has width {actual} ({rows} rows).")
        if entry and (tuple(entry[3]) != shape or entry[2] not in NUMBERS and not isinstance(entry[2], fp8.Scales)):
            raise Refused(f"The original needs {name} of shape {shape} with floating point weights.")
        if shared and entry:
            files = {}
            a, b = mapped_tensor(files, table), mapped_tensor(files, entry)
            for start in range(0, c.vocab, 256):
                if not np.array_equal(a.floats(start, start + 256), b.floats(start, start + 256)):
                    raise Refused("The original's tied output and token weights disagree.")
        if role == "expert_bias" and text["model_type"] == ERNIE:
            entry = (*entry[:3], (c.mixture.experts,))
        if not shared:
            tensors.append((i, role, part, name, entry))

    banks = {i: VisionSources(c, i, entries) if text["model_type"] == VL else Sources(dict(hidden_size=c.hidden), mixture=c.mixture)
             for i in c.expert_layers}
    lfm = settings["model_type"] == "lfm2_moe"
    for name, entry in entries.items():
        match = re.fullmatch(r"model\.layers\.(0|[1-9][0-9]*)\.(mlp|block_sparse_moe|feed_forward)\.experts\.(.+)", name)
        if not match or int(match[1]) not in banks:
            raise Refused(f"The original has an unexpected tensor {name}.")
        layer, suffix = int(match[1]), match[3]
        if layer in old or lfm:
            row = re.fullmatch(r"(\d+)\.w([123])\.weight", suffix)
            if match[2] != ("feed_forward" if lfm else "block_sparse_moe") or not row:
                raise Refused(f"The original mixes expert layouts at {name}.")
            projection = ("gate", "down", "up")[int(row[2]) - 1]
            suffix = f"{row[1]}.{projection}_proj.weight"
        elif match[2] != "mlp":
            raise Refused(f"The original needs mlp weights in layer {layer}.")
        if not banks[layer].add(name, suffix, entry):
            raise Refused(f"The original has an unexpected tensor {name}.")
    for i, source in banks.items():
        source.complete(i)
    return c, tensors, banks


def paired_rows(rows, width):
    return np.arange(rows).reshape(-1, width // 2, 2).transpose(0, 2, 1).ravel()


class OriginalPairs(Weight):
    def rows(self, start, count):
        indexes = paired_rows(self.shape[0], self.run)[start:start+count]
        if not count:
            return np.empty((0, self.shape[1]), "f4")
        low = int(indexes.min())
        return self.read(low, int(indexes.max()) + 1 - low)[indexes - low]


def original(folder, context, count=None):
    folder = Path(folder)
    settings = read_hf.read_json(folder, "config.json")
    text = decoder(settings)
    if text["model_type"] not in KINDS:
        return read_hf.read_model(folder, context_for(context), count)
    c, tensors, banks = read(folder, settings, context, text)
    weights, vectors = {}, {}
    for i, role, _, name, (path, start, dtype, shape) in tensors:
        key = role if i is None else f"{i}.{role}"
        if text["model_type"] == ERNIE and role in ("q", "k"):
            w = OriginalPairs(path, name, dtype, shape, start, run=c.head_dim)
        else:
            w = Weight(path, name, dtype, shape, start)
        if len(shape) == 1 or role == "filter":
            vectors[key] = Vector(w)
        else:
            weights[key] = w
    if c.latent:
        check_latent.fold(c, weights)
    if tied(settings):
        weights["head"] = weights["embed"]
    for i, source in banks.items():
        for part, rows in source.parts.items():
            key = f"{i}.expert_{part}"
            weights[key] = Bank(CheckedWeight(r, key) if isinstance(r, Columns) else Weight(r.path, key, r.kind, r.shape, r.start)
                                for _, r in sorted(rows.items()))
    return Original(text["model_type"], c, weights, vectors, [], folder)

"""Reads config.json of an original model: which decoder it describes, and under which names the checkpoint keeps its weights.

config.json decides what the model computes, so nothing in it is passed over: a type that is not listed here, a value that the graph can not
express, and a key that this module does not know all end the work with one sentence. Only a text and a switch that is off are taken for
remarks when their key is not known, and the user is told; what changes a model comes with a number, a list or a switch that is on.
"""
from ctypes import c_float
from dataclasses import replace
import json

from . import aion, internlm, ernie, inkling, sage, ocr, bailing, flint, muse_glimmer, nanbeige, qwen_next, mixtures, olmicro, passes as looped, hf_corrected, hf_decoder, hf_experts, hf_latent, laguna, wholes
from .errors import Refused, Unusable
from .given import Open, largest_room, place_holder
from .graph import frequencies
from .hf_layers import active_window, check_schedule, scheduled, unturned_layers
from .hf_rotation import dynamic_ntk, olmo_rotations, read_rotation, relic_rotations, one_spelling, qwen_beta, rope_settings
from .hf_types import CONVOLUTION, DECODERS, ENDS, GRANITE, HYBRIDS, LAYER, PICTURES, SHORT, TYPES, Type
from .lengths import final_context
from .library_names import REMARKS
from .record import Config, GlimmerConfig, ExpertLinearConfig, ExpertMixedConfig, LinearConfig, MixedConfig, Mixture
from .wholes import WHOLES, kind_of

CONTEXT = 4096  # room for the prompt and the answer, when nobody asks for more

# Names, training, and what metadata.py reads. None of it changes a number of the decoder.
SILENT = set(REMARKS) | set(
    "attention_dropout attention_probs_dropout_prob bos_token_id chunk_size_feed_forward dropout "
    "embd_pdrop end_token_id eos_token_id hidden_dropout_prob id2label initializer_range is_llama_config "
    "keys_to_ignore_at_inference label2id model_name model_type model_version output_attentions output_hidden_states pad_token_id pretraining_tp problem_type resid_pdrop return_dict tokenizer_padding_side transformers.js_config "
    "unk_token_id unsloth_fixed unsloth_version use_cache".split()
)
SIZES = {
    "layers": "num_hidden_layers",
    "hidden": "hidden_size",
    "heads": "num_attention_heads",
    "kv_heads": "num_key_value_heads",
    "ffn": "intermediate_size",
    "vocab": "vocab_size",
    "norm_eps": "rms_norm_eps",
}
# Switches that the graph knows in one position only.
ONLY = {
    "hidden_act": ("silu",),
    "attention_bias": (False, None),
    "is_encoder_decoder": (False, None),
    "mlp_bias": (False, None),
    "rope_interleaved": (False, None),
    "use_mrope": (False, None),
}
HANDLED = set(SIZES.values()) | set(ONLY) | set(
    "head_dim layer_types max_position_embeddings max_window_layers rope_parameters rope_scaling rope_theta sliding_window tie_word_embeddings use_sliding_window".split()
)
OWN_CODE = wholes.OWN_CODE | hf_latent.CODE | {"laguna": {"AutoConfig": "configuration_laguna.LagunaConfig", "AutoModelForCausalLM": "modeling_laguna.LagunaForCausalLM"}}
OWN_CODE["falcon"] = {"AutoConfig": "configuration_falcon.FalconConfig"} | {
    "AutoModel" + suffix: "modeling_falcon.Falcon" + (suffix or "Model")
    for suffix in ("", "ForCausalLM", "ForSequenceClassification", "ForTokenClassification", "ForQuestionAnswering")
}
OWN_CODE[aion.KIND] = aion.CODE
OWN_CODE[ernie.KIND] = dict(AutoConfig="configuration_ernie4_5_moe.Ernie4_5_MoeConfig",
                           AutoModel="modeling_ernie4_5_moe.Ernie4_5_Model",
                           AutoModelForCausalLM="modeling_ernie4_5_moe.Ernie4_5_MoeForCausalLM")
OWN_CODE["spark2_5"] = {"AutoConfig": "configuration_spark.Spark2_5Config", "AutoModel": "modeling_spark.Spark2_5Model",
                       "AutoModelForCausalLM": "modeling_spark.Spark2_5ForCausalLM"}
WHOLE_TEXT = "full_attention", "attention"  # what layer_types calls a layer that sees the whole text


def needed(c, key):
    if c.get(key) is None:
        raise Refused(f"config.json does not say {key}, and this tool does not guess it.")
    return c[key]


# Older exports include generation defaults and the unused resampler settings.
GENERATION = set("""
    bad_words_ids begin_suppress_tokens decoder_start_token_id diversity_penalty do_sample early_stopping
    encoder_no_repeat_ngram_size exponential_decay_length_penalty finetuning_task forced_bos_token_id
    forced_eos_token_id length_penalty max_length min_length no_repeat_ngram_size num_beam_groups num_beams
    num_return_sequences output_scores prefix remove_invalid_values repetition_penalty return_dict_in_generate
    sep_token_id suppress_tokens task_specific_params temperature tf_legacy_loss tokenizer_class top_k top_p
    torchscript typical_p use_bfloat16 _flash_attn_2_enabled neftune_noise_alpha
""".split())


# What the training held still.
FROZEN = {"freeze_lm_head", "freeze_text_layers", "freeze_text_module_exceptions", "freeze_vision_layers", "freeze_vision_module_exceptions"}


def flat_idefics(outer):
    """Settings that some checkpoints repeat beside text_config."""
    for key in ("use_resampler", "qk_layer_norms"):
        if outer.get(key, False) is not False:
            raise Refused(f"Use a checkpoint with {key} disabled.")
    if outer.get("pixel_shuffle_factor", outer.get("scale_factor")) != outer.get("scale_factor"):
        raise Refused("Match pixel_shuffle_factor to scale_factor in config.json.")


def idefics_text(outer, text):
    if text.get("architectures") not in (None, ["LlamaForCausalLM"], ["VLlama3ForCausalLM"], ["Idefics3ForVisionText2Text"]):
        raise Refused("Use a Llama or VLlama3 decoder in text_config.")
    for key in ("use_resampler", "qk_layer_norms", "add_cross_attention", "tie_encoder_decoder"):
        if text.pop(key, False) is not False:
            raise Refused(f"Use a Llama checkpoint with {key} disabled.")
    if text.pop("pruned_heads", {}) != {} or text.pop("cross_attention_hidden_size", None) is not None:
        raise Refused("Use a Llama decoder without head pruning or cross attention.")
    if text.pop("pixel_shuffle_factor", outer.get("scale_factor")) != outer.get("scale_factor"):
        raise Refused("Match pixel_shuffle_factor to scale_factor in config.json.")
    if text.get("auto_map") == {"AutoConfig": "configuration_idefics3.Idefics3Config", "AutoModelForCausalLM": "modeling_idefics3.Idefics3ForVisionText2Text"}:
        del text["auto_map"]
    for key in GENERATION | {"perceiver_config", "is_decoder"}:
        text.pop(key, None)
    if extra := unknown(text, known_keys(text)):
        raise Refused(f"Check the unsupported text_config setting {min(extra)} against a Llama checkpoint.")
    # LlamaConfig defaults omitted from the compact SmolVLM2 checkpoints.
    text.setdefault("num_attention_heads", 32)
    text.setdefault("rms_norm_eps", 1e-5)
    return text


def language_part(c):
    """(the settings of the decoder, the Whole that it is a part of, or None)"""
    if isinstance(c, dict) and c.get("model_type") == "inkling2_loop":
        return inkling.unpack(c, WHOLES["inkling2_loop"])
    if isinstance(c, dict) and c.get("model_type") in ("GOT", "got_ocr2"):
        c = ocr.got_settings(c)
    c = hf_decoder.unpack(c)
    if c["model_type"] in ocr.KINDS:
        return ocr.language(c)
    whole = wholes.minicpm_decoder(c) if c["model_type"] in wholes.FLAT_MINICPM else WHOLES.get(kind_of(c))
    if whole is None:
        return hf_latent.defaults(settled(c)), None
    check_class(c, whole.name)
    if c["model_type"] in wholes.QWEN2_VL:
        return qwen2_text(c, whole), whole
    if whole.flat:
        kind = whole.decoder or needed(c, "text_model_type")
        others = {*whole.keys.split(), *own_code(c)}
        if kind not in TYPES:
            raise Refused(unknown_type(kind))
        text = {k: v for k, v in c.items() if k not in others} | {"model_type": kind, "architectures": [TYPES[kind].name]}
        if c["model_type"] == "phi3_v" and text.get("num_key_value_heads") is None:
            text["num_key_value_heads"] = needed(text, "num_attention_heads")
        if c["model_type"] == "phi3_v" or c["model_type"] == "minicpmv" and kind in ("llama", "qwen2"):
            for key in ("num_attention_heads", "hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size",
                        "max_position_embeddings", "num_key_value_heads", "head_dim"):
                if key in text:
                    hf_experts.integer(text, key)
            for key in ("attention_bias", "mlp_bias", "use_sliding_window"):
                if key in text:
                    hf_experts.boolean(text, key)
        if c["model_type"] == "phi3_v":
            return phi3_text(text), whole
        if wholes.earlier_minicpm(c) and (extra := unknown(text, known_keys(text))):
            raise Refused(f"Check {min(extra)} against the original MiniCPM decoder settings.")
        return text, whole
    if c["model_type"] == "paddleocr_vl" and c.get("text_config") is None:
        outer = set(whole.keys.split()) | own_code(c) | {"model_type", "architectures", "text_config"}
        inner = {k: v for k, v in c.items() if k not in outer}
        return inner | {"model_type": whole.decoder, "architectures": [TYPES[whole.decoder].name]}, whole
    if c["model_type"] in wholes.INTERNVL and "architectures" in c["text_config"]:
        check_class(c["text_config"], TYPES[c["text_config"]["model_type"]].name)
    text = dict(needed(c, "text_config"))
    if c["model_type"] in wholes.IDEFICS:
        text = idefics_text(c, text)
    if c["model_type"] in wholes.LLAVA:
        if "architectures" in text:
            check_class(text, TYPES[text["model_type"]].name)
        allowed = set(whole.keys.split()) | SILENT | own_code(c) | {"text_config", "tie_word_embeddings", "vocab_size", "rope_theta"}
        if extra := (c.keys() - allowed) | unknown(text, known_keys(text)).keys():
            raise Refused(f"Check the unsupported LLaVA setting {min(extra)} against config.json.")
        c = wholes.llava_ties(c)
        text = wholes.llava_text(c)
        if "vocab_size" in c and c["vocab_size"] != text["vocab_size"]:
            raise Refused("Match vocab_size inside and outside text_config.")
    inner = hf_latent.defaults(settled(text))
    if c["model_type"] in wholes.IDEFICS and False in (c.get("tie_word_embeddings"), inner.get("tie_word_embeddings")):
        inner |= {"tie_word_embeddings": False}  # one no is enough for Transformers; the output then has to be in the checkpoint
    else:
        inner = hf_decoder.ties(c, inner)
    inside = {**(inner.get("rope_parameters") or inner.get("rope_scaling") or {}), **c["text_config"]}  # some authors write a setting of the rotation once more outside
    allowed = set(whole.keys.split()) | SILENT | own_code(c) | {"text_config", "tie_word_embeddings"}
    if c["model_type"] == "kimi_vl":
        extra = (c.keys() - allowed - {"vocab_size"}) | unknown(inner, known_keys(inner), strict=True).keys()
        if extra:
            raise Refused(f"Check the unsupported Kimi-VL setting {min(extra)}.")
        if type(inner.get("ep_size", 1)) is not int or inner.get("ep_size", 1) != 1:
            raise Refused("Use ep_size equal to one for Kimi-VL.")
        if any(inside.get(key, "default") != "default" for key in ("type", "rope_type")):
            raise Refused("Use the original Kimi-VL rotation without scaling.")
        if inner.get("rope_interleave", True) is not True:
            raise Refused("Use interleaved rotary pairs in Kimi-VL.")
    if c["model_type"] in wholes.INTERNVL:
        extra = {k for k in c.keys() - allowed - inside.keys() if c[k] is not None} | unknown(inner, known_keys(inner)).keys()
        if extra:
            raise Refused(f"Check the unsupported InternVL setting {min(extra)} in config.json against the checkpoint.")
    if c["model_type"] in ("qwen3_5", "qwen3_5_moe"):
        allowed.add("router_aux_loss_coef")
    if c["model_type"] == "minicpmv4_6":
        allowed.update(("finetuning_task", "gradient_checkpointing"))
    if whole.decoder == muse_glimmer.TEXT:
        muse_glimmer.wrapper(c, allowed, TYPES[whole.decoder].name)
    for key in c.keys() - allowed:
        if key in inside and c[key] != inside[key] and c["model_type"] not in wholes.IDEFICS:  # there the library reads the inner ones alone
            raise Refused(f"Check {key} inside and outside text_config.")
    flag = {"qwen3_5_moe": "language_model_only", "qwen3_5": "unsloth_fixed_mtp"}.get(c["model_type"])
    if flag and c.get(flag) is True:
        allowed.add(flag)
    if c["model_type"] in wholes.IDEFICS:
        allowed |= GENERATION | FROZEN | {"perceiver_config", "is_decoder", "use_resampler", "qk_layer_norms", "pixel_shuffle_factor"}
        flat_idefics(c)
    extra = unknown({k: v for k, v in c.items() if k not in inside and v != inner.get(k)}, allowed)
    if extra and c["model_type"] in (*wholes.IDEFICS, "minicpmv4_6"):
        raise Refused(f"Check the unsupported setting {min(extra)} against the original config.json.")
    if c["model_type"] == "qwen3_vl_moe":
        if extra:
            raise Refused(f"Check the unknown vision setting {min(extra)} in config.json.")
        if "architectures" in inner:
            check_class(inner, TYPES[hf_experts.VL].name)
        inner.setdefault("tie_word_embeddings", False)
    refuse_unknown(extra)
    if inner.get("model_type") not in TYPES:
        raise Refused(unknown_type(inner.get("model_type")))
    return inner | {"architectures": [TYPES[inner["model_type"]].name]}, whole


def phi3_text(c):
    """The vision decoder always turns whole heads and calls LongRoPE 'su'."""
    # Phi-3 vision takes the mask width directly from sliding_window.
    c.pop("use_sliding_window", None)
    if extra := unknown(c, known_keys(c)):
        raise Refused(f"Check the unsupported Phi-3 vision decoder setting {min(extra)}.")
    hidden, heads = (hf_experts.integer(c, key) for key in ("hidden_size", "num_attention_heads"))
    if hidden % heads or c.get("head_dim", hidden//heads) != hidden//heads:
        raise Refused("Use hidden_size divided by num_attention_heads for head_dim.")
    if c.get("partial_rotary_factor", 1) != 1:
        raise Refused("Use full rotary heads for Phi-3 vision.")
    if c.get("rope_parameters") is not None or c.get("rope_scaling") is not None:
        rope = rope_settings(c)
        keys = {"rope_type", "short_factor", "long_factor", "rope_theta", "original_max_position_embeddings"}
        if rope.get("rope_type") not in ("su", "longrope") or rope.keys() - keys:
            raise Refused("Use longrope with short_factor and long_factor for Phi-3 vision.")
        hf_experts.integer(c, "original_max_position_embeddings")
        c["rope_parameters"] = dict(rope, rope_type="longrope")
        c.pop("rope_scaling", None)
    return c


def qwen2_text(outer, whole):
    """Older checkpoints put the decoder beside vision_config. Some repeat it with a shorter context inside."""
    wrapper = set(whole.keys.split()) | {"text_config", "model_type", "architectures"}
    flat = {k: v for k, v in outer.items() if k not in wrapper}
    inner = {k: v for k, v in (outer.get("text_config") or {}).items() if k not in wrapper or k in outer and v != outer[k] and v is not None}
    for key in flat.keys() & inner.keys() - SILENT:
        if key == "max_position_embeddings" or key == "sliding_window" and not inner.get("use_sliding_window"):
            continue
        if flat[key] != inner[key]:
            raise Refused(f"Check {key} inside and outside text_config.")
    if outer.get("text_config") is not None and (only := flat.keys() - inner.keys() - SILENT - {"tie_word_embeddings"}):
        raise Refused(f"Check {min(only)}: config.json says it outside text_config only.")
    text = flat | inner | {"model_type": "qwen2", "architectures": [TYPES["qwen2"].name]}
    text.pop("vision_token_id", None)
    if text.get("use_sliding_window", False) is None:
        del text["use_sliding_window"]
    if text.get("num_key_value_heads", 0) is None:
        text["num_key_value_heads"] = text.get("num_attention_heads")
    if extra := unknown(text, known_keys(text)):
        raise Refused(f"Check the unsupported Qwen2 decoder setting {min(extra)} in config.json.")
    if text.get("use_sliding_window", False) is not False:
        raise Refused("Use a Qwen2 vision checkpoint with use_sliding_window disabled.")
    text["use_sliding_window"] = False
    rope = rope_settings(text, qwen2_vl=True)
    if rope.pop("rope_type", "default") not in ("mrope", "default") or rope.pop("mrope_interleaved", False) is not False:
        raise Refused("Use default or mrope rotation with consecutive sections for Qwen2 vision.")
    # Text puts all three axes at the same position, so each pair turns at the ordinary Qwen2 rate.
    sections = rope.pop("mrope_section", None)
    heads, hidden = needed(text, "num_attention_heads"), needed(text, "hidden_size")
    if type(heads) is not int or heads < 1 or type(hidden) is not int or hidden < 1 or hidden % heads:
        raise Refused("Give a positive hidden_size divisible by num_attention_heads for Qwen2 vision.")
    width = text.get("head_dim")
    if width is not None and (type(width) is not int or heads * width != hidden):
        raise Refused("Check hidden_size, head_dim and num_attention_heads for Qwen2 vision.")
    if sections is not None and not (isinstance(sections, list) and len(sections) == 3
                                     and all(type(n) is int and n > 0 for n in sections) and 2 * sum(sections) * heads == hidden):
        raise Refused("Give three positive mrope_section lengths covering half the head width.")
    text.pop("rope_scaling", None)
    text["rope_parameters"] = rope
    text.setdefault("rope_theta", rope.get("rope_theta", 1000000.))
    return settled(text)


def settled(c):
    """LFM has names of its own for three settings, and they win over the usual names; a fourth says how the width of the feed-forward part is made.
    The settings with the usual names alone, as the classes of these models make them. Relic is told from Qwen 3 by its class alone."""
    if c.get("model_type") == "llama":
        c = c | {key: False for key in ("attention_bias", "mlp_bias") if c.get(key) == 0}
    if c.get("model_type") == bailing.KIND:
        return bailing.settings(c)
    if c.get("model_type") == olmicro.KIND:
        return olmicro.settings(c)
    if c.get("model_type") == "qwen3" and c.get("architectures") == [TYPES["relic"].name]:
        return {**c, "model_type": "relic"}
    if c.get("model_type") == "lfm2_moe":
        c = dict(c)
        if "tie_embedding" in c:
            c["tie_word_embeddings"] = c.pop("tie_embedding")
        return hf_experts.with_defaults(c)
    if c.get("model_type") not in ("lfm2", "lfm3"):
        return scheduled(c)
    check_schedule(c)
    c = dict(c)
    for own, usual in (("tie_embedding", "tie_word_embeddings"), ("block_ff_dim", "intermediate_size")):
        if (said := c.pop(own, None)) is not None:
            c[usual] = said
    attention, count = c.get("full_attn_idxs"), c.get("num_hidden_layers")
    if c.get("layer_types") is None and attention is not None and count:
        c["layer_types"] = ["full_attention" if i in attention else SHORT for i in range(count)]
    if c["model_type"] == "lfm2" and c.get("block_auto_adjust_ff_dim", True) and c.get("intermediate_size"):
        width, times, every = int(2 * c["intermediate_size"] / 3), c.get("block_ffn_dim_multiplier", 1.0), c.get("block_multiple_of", 256)
        c["intermediate_size"] = width if times is None else -(-int(times * width) // every) * every
    return c


def local_classes(code):
    """A saved class name can start with OWNER/REPO--."""
    return {k: v.split("--")[-1] if isinstance(v, str) else v for k, v in code.items()}


def own_code(c):
    """{"auto_map"} where it names the code that this module was written for, or none."""
    code = local_classes(c.get("auto_map") or {})
    code.pop("AutoTokenizer", None)
    if c["model_type"] in internlm.KINDS:
        native = internlm.CODE[c["model_type"]]
        return {"auto_map"} if all(k in native and v == native[k] for k, v in code.items()) else set()
    if c["model_type"] == "falcon":
        native = OWN_CODE["falcon"]
        return {"auto_map"} if all(k in native and v == native[k] for k, v in code.items()) else set()
    if c["model_type"] == "minicpmv4_6":
        native = {"AutoConfig": "configuration_minicpmv4_6.MiniCPMV4_6Config",
                  "AutoModel": "modeling_minicpmv4_6.MiniCPMV4_6Model",
                  "AutoModelForImageTextToText": "modeling_minicpmv4_6.MiniCPMV4_6ForConditionalGeneration"}
        if code and all(k in native and v == native[k] for k, v in code.items()):
            return {"auto_map"}
    return {"auto_map"} if code == OWN_CODE.get(c["model_type"], {}) or c["model_type"] == "laguna" and c.get("auto_map") == {} else set()


def unknown_type(kind):
    return f"Models of the type {kind} are not supported; supported are {', '.join([*DECODERS, *WHOLES])}."


def check_class(c, name):
    if name == "BailingHybridForCausalLM" and c.get("architectures") == [bailing.AUTHOR]:
        return
    if name == "MiniCPM5MoeForCausalLM" and c.get("architectures") == ["MiniCPM5MoEForCausalLM"]:
        return
    if c.get("architectures") != [name]:
        raise Refused(f"config.json names the class {c.get('architectures')}; for the type {c['model_type']} this tool knows {name} only.")


# Other names for the same numbers, as some tools for training write them beside the known ones.
SAME = {
    "ffn_hidden_size": "intermediate_size", "kv_channels": "head_dim", "num_query_groups": "num_key_value_heads", "rotary_base": "rope_theta", "seq_length": "max_position_embeddings",
    "block_dim": "hidden_size", "conv_dim": "hidden_size", "conv_dim_out": "hidden_size", "num_heads": "num_attention_heads", "block_norm_eps": "norm_eps", "theta": "rope_theta",
}  # fmt: skip


def unknown(c, known, *, strict=False):
    return {k: v for k, v in c.items() if k not in known and (strict or v is not None) and not (k in SAME and v == c.get(SAME[k]))}


def is_remark(value):
    return value is False or isinstance(value, str)


def refuse_unknown(found):
    if names := sorted(k for k, v in found.items() if not is_remark(v)):
        raise Refused(f"config.json holds {', '.join(names)}, which this tool does not know; it may change what the model computes.")


def known_keys(c):
    t = TYPES[c["model_type"]]
    keys = SILENT | HANDLED | set(t.keys.split()) | set(t.must) | set(t.only) | set(t.sizes.values()) | {"lm_head_bias"} | own_code(c)
    if c["model_type"] in ("deepseek_v2", "deepseek_v3"):
        keys.add("router_aux_loss_coef")
        keys.update(key for key in ("auto_map", "quantization_config") if c.get(key) is None)
    if c["model_type"] == "llama" and type(c.get("max_sequence_length")) is int and c["max_sequence_length"] > 0:
        keys.add("max_sequence_length")
    if c["model_type"] == "qwen3_moe":
        if c.get("use_qk_norm") is True:
            keys.add("use_qk_norm")
        shared = c.get("shared_expert_intermediate_size")
        if type(shared) is int and shared == 0:
            keys.add("shared_expert_intermediate_size")
    return keys


def qwen_norms(c, config, tensors, whole=None):
    """A wrapped decoder can omit both norms when it declares use_qk_norm."""
    if c["model_type"] != "qwen3":
        return config, []
    if not any(name.endswith((LAYER["qn"], LAYER["kn"])) for name in tensors):
        if whole is None:
            raise Refused(f"The Qwen3 checkpoint has no {LAYER['qn']} or {LAYER['kn']}.")
        if c.get("use_qk_norm") is not None:
            config = replace(config, qk_norm="none")
    warning = qwen_norm_note(c.get("use_qk_norm"), config)
    return config, [warning] if warning else []


def qwen_norm_note(flag, config):
    enabled = config.qk_norm != "none"
    if flag is not None and enabled != flag:
        action = "enable" if enabled else "disable"
        return f"The checkpoint weights {action} query and key normalization despite use_qk_norm={json.dumps(flag)}."


def notes(c, whole):
    """Sentences for the user: what of the model is left out, and what was taken for a remark."""
    if c["model_type"] == ocr.TEXT:
        return [whole.note] if whole else []
    if c["model_type"] == inkling.KIND:
        return [inkling.NOTE]
    if c["model_type"] in HYBRIDS:
        return ["Each visit to a repeated layer has its own cache."] if c.get("repeat") or c.get("shared_layer_indices") else []
    if c["model_type"] in ("nemotron_h", sage.KIND):
        return []
    if c["model_type"] in hf_corrected.TYPES:
        return ["Look-ahead layers (MTP), if present, are left out."]
    found = [f"{k} = {json.dumps(v)[:60]}" for k, v in sorted(unknown(c, known_keys(c)).items())]
    told = f"config.json also holds {', '.join(found)}. This tool does not know that and takes it for a remark that changes nothing."
    again = f"The model runs its {c['num_hidden_layers']} layers {passes(c)} times. Here every pass counts as layers of its own; their weights are stored once."
    ahead = "The author's layers for guessing several tokens ahead (mtp), if the checkpoint has them, are left out. No answer depends on them."
    if c["model_type"] == "laguna":
        return ["The separate model for guessing tokens ahead is left out."] + ([told] if found else [])
    cache = [nanbeige.NOTE] if nanbeige.has_schedule(c) else []
    if qwen_beta(c):
        cache.append("Qwen3 ignores llama_4_scaling_beta in the rotary settings.")
    draft = c["model_type"] == qwen_next.KIND or c.get("mtp_num_hidden_layers") or c.get("num_nextn_predict_layers") or c.get("num_mtp_layers")
    return cache + ([whole.note] if whole else []) + ([ahead] if draft else []) + ([again] if passes(c) > 1 else []) + ([told] if found else [])


def check_spark(c, found):
    if found:
        raise Refused(f"Spark does not support {min(found)} in config.json.")
    for key in ("attention_bias", "mlp_bias", "headwise_attn_output_gate", "tie_word_embeddings", "use_cache"):
        hf_experts.boolean(c, key)
    for key in ("hidden_size", "intermediate_size", "num_attention_heads", "vocab_size", "max_position_embeddings"):
        hf_experts.integer(c, key)
    for key in ("head_dim", "num_key_value_heads"):
        if c.get(key) is not None:
            hf_experts.integer(c, key)
    if c.get("num_key_value_heads") and c["num_attention_heads"] % c["num_key_value_heads"]:
        raise Refused("Give a multiple of num_key_value_heads for num_attention_heads.")
    eps = needed(c, "rms_norm_eps")
    eps = c_float(eps).value if type(eps) in (float, int) and 0 < eps < 2**128 else 0
    if not 0 < eps < float("inf"):
        raise Refused("Give a positive finite 32-bit number for rms_norm_eps.")
    kinds = kinds_of_layers(c)
    if any(k not in ("sliding_attention", "full_attention") for k in kinds):
        raise Refused("Give full_attention or sliding_attention for each Spark layer in layer_types.")
    if "sliding_attention" in kinds:
        hf_experts.integer(c, "sliding_window")


def check(c):
    kind = c.get("model_type")
    if kind not in TYPES:
        raise Refused(unknown_type(kind))
    t = TYPES[kind]
    check_class(c, t.name)
    if kind == "llama":
        for key in ("attention_bias", "mlp_bias"):
            if c.get(key) is not None:
                hf_experts.boolean(c, key)
    if kind == "qwen3" and c.get("use_qk_norm") is not None and type(c["use_qk_norm"]) is not bool:
        raise Refused("Give true or false for use_qk_norm.")
    if kind == "laguna":
        laguna.validate(c)
    known = known_keys(c)
    if kind in internlm.KINDS:
        internlm.validate(c, known)
    found = unknown(c, known, strict=kind == "deepseek_v2")
    if kind in (ernie.KIND, "seed_oss", hf_experts.VL):
        if found:
            raise Refused(f"Check the unsupported setting {min(found)} in config.json.")
        for flag in ("attention_bias", "attention_out_bias", "mlp_bias", "use_bias", "tie_word_embeddings", "moe_use_aux_free", "use_sliding_window"):
            if flag in c:
                hf_experts.boolean(c, flag)
        if c.get("use_sliding_window") or c.get("sliding_window") is not None or c.get("max_window_layers") is not None:
            raise Refused("Use full attention without a sliding window.")
        if c.get("layer_types") is not None and any(layer not in WHOLE_TEXT for layer in kinds_of_layers(c)):
            raise Refused("Give full_attention for each layer.")
    if kind == aion.KIND and (extra := c.keys() - known):
        raise Refused(f"Check the unknown Aion setting {min(extra)} in config.json.")
    if kind == "deepseek_v2" and found:
        raise Refused(f"Check the unsupported DeepSeek-V2 setting {min(found)}.")
    if kind == muse_glimmer.TEXT:
        muse_glimmer.validate(c, known)
    if kind == "spark2_5":
        check_spark(c, found)
    if kind in hf_experts.KINDS or kind in ("lfm2_moe", qwen_next.KIND, "qwen3_5_moe_text"):
        for key, value in found.items():
            if kind == "qwen3_moe" and key == "shared_expert_intermediate_size":
                hf_experts.refuse(key, value, "only integer zero means no shared expert in Qwen3 MoE")
            if not is_remark(value) or key in ("scoring_func", "router_score_func", "router_score_function",
                                               "mlp_hidden_act", "topk_method", "capacity_policy", "norm_topk_prob"):
                hf_experts.refuse(key, value, "the graph does not support this setting")
    refuse_unknown(found)
    if nanbeige.has_schedule(c):
        nanbeige.check_schedule(c, needed(c, "num_hidden_layers"))
    for key, allowed in {**ONLY, "lm_head_bias": (False, None), **t.only}.items():
        if key in c and c[key] not in allowed:
            raise Refused(f"config.json sets {key} to {json.dumps(c[key])}; this tool can only write {json.dumps(allowed[0])}.")
    for key, value in t.must.items():
        allowed = value if isinstance(value, tuple) else (value,)
        if c.get(key) not in allowed:
            raise Refused(f"config.json sets {key} to {json.dumps(c.get(key))}; for the type {kind} this tool can only write {json.dumps(allowed[0])}.")
    if other := sorted(set(c.get("layer_types") or ()) - {*WHOLE_TEXT, "sliding_attention", t.mixed}):
        raise Refused(f"Some layers are of the kind {other[0]} (layer_types); for the type {kind} this tool can not write them.")


# The rotary positions


def one_rotation(c, rope, width):
    rope = one_spelling(rope)
    inside, outside = rope.pop("rope_theta", None), c.get("rope_theta")
    base = inside if inside is not None else c.get("rope_theta", TYPES[c["model_type"]].base)
    if base is None:
        raise Refused("config.json does not say rope_theta, and this tool does not guess it.")
    if outside not in (None, base):
        raise Refused(f"config.json gives two values for rope_theta, {inside} and {outside}.")
    before = "original_max_position_embeddings"
    if c.get(before) and rope.get(before) not in (None, c[before]):
        raise Refused(f"config.json gives two values for {before}.")
    for key in (before, "partial_rotary_factor"):  # some authors keep these two beside the other settings
        rope[key] = c.get(key) or rope.get(key)
    if rope.pop("partial_rotary_factor") not in (None, turned_share(c)):
        raise Refused("config.json gives no single partial_rotary_factor, and this tool does not guess it.")
    if c["model_type"] == hf_experts.VL:
        sections = rope.get("mrope_section")
        if "mrope_section" in rope and not (isinstance(sections, list) and len(sections) == 3 and
                all(type(n) is int and n > 0 for n in sections) and 2 * sum(sections) <= width):
            raise Refused("Give three positive mrope_section lengths that fit half a head.")
        if rope.get("mrope_interleaved", True) is not True:
            raise Refused("Use interleaved picture positions.")
    if c["model_type"] == "paddleocr_vl_text" and "mrope_section" in rope:
        sections = rope["mrope_section"]
        if not isinstance(sections, list) or len(sections) != 3 or not all(type(n) is int and n > 0 for n in sections) or 2 * sum(sections) != width:
            raise Refused("PaddleOCR needs three mrope_section lengths that add up to half the head width.")
    for key in TYPES[c["model_type"]].rope:
        rope.pop(key, None)
    way = rope.get("rope_type", "default")
    if way not in TYPES[c["model_type"]].ways:
        raise Refused(f"The rotary positions are scaled in a way that this tool does not know for the type {c['model_type']} ({way}).")
    if c["model_type"] == "lfm3" or (c["model_type"] == "qwen3" and way == "yarn"):
        if type(base) in (float, int) and base < 1:
            raise Refused("With rope_theta below 1 the frequencies grow along the head.")
    if way == "default":
        rope.pop(before)  # it says nothing where nothing is scaled
    return read_rotation(rope, base, width, needed(c, "max_position_embeddings"))


def turned_share(c):
    """The part of a head that the positions turn, given on its own or among the rotary settings."""
    key = "partial_rotary_factor"
    if key not in TYPES[c["model_type"]].rope:
        return c.get(key) or 1.0
    said = {x for x in (c.get(key), rope_settings(c).get(key)) if x is not None}
    if not said and c["model_type"] in ("qwen3_5_text", "qwen3_5_moe_text", qwen_next.KIND):
        return 0.25
    if len(said) != 1:
        raise Refused(f"config.json gives no single {key}, and this tool does not guess it.")
    return said.pop()


def kinds_of_layers(c):
    kinds = c.get("layer_types") or ()
    if len(kinds) != needed(c, "num_hidden_layers"):
        raise Refused("config.json does not say for every layer which kind it is (layer_types).")
    return kinds


# Checkpoint normalization and layer fields for decoders with routed experts or settings of their own.
EXPERTS = {
    ernie.KIND: (ernie.settings, ernie.layers),
    "minicpm5_moe": (mixtures.minicpm_settings, mixtures.minicpm),
    "flint": (flint.settings, flint.experts),
    bailing.KIND: (bailing.settings, bailing.fields),
    olmicro.KIND: (olmicro.settings, olmicro.fields),
}


def mixed_layers(c):
    """The class of record that knows the layers of this type of model, and its fields about those without an ordinary attention."""
    if c["model_type"] == "seed_oss":
        return Config, dict(qkv_bias=hf_experts.boolean(c, "attention_bias", True))
    if c["model_type"] == muse_glimmer.TEXT:
        return GlimmerConfig, dict(post_norm_eps=c["post_norm_eps"], logit_scale=c["output_multiplier"],
                                   logit_cap=c["final_logit_softcapping"])
    if c["model_type"] == "laguna":
        return laguna.layers(c)
    if handlers := EXPERTS.get(c["model_type"]):
        return handlers[1](c)
    if c["model_type"] in internlm.KINDS:
        return Config, internlm.biases(c)
    if c["model_type"] == "llama":
        attention = c.get("attention_bias", False)
        return Config, dict(qkv_bias=attention, o_bias=attention, mlp_bias=c.get("mlp_bias", False))
    mixed = TYPES[c["model_type"]].mixed
    if not mixed:
        return Config, {}
    fields = {"conv_layers": tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind == mixed)}
    if c["model_type"] == "lfm2_moe":
        first = hf_experts.integer(c, "num_dense_layers", 0)
        if first >= c["num_hidden_layers"]:
            raise Refused("Set num_dense_layers low enough to leave an expert layer.")
        return ExpertMixedConfig, fields | dict(conv_length=3, expert_layers=tuple(range(first, c["num_hidden_layers"])),
                                                 mixture=mixtures.read(c))
    if mixed == SHORT:
        return MixedConfig, fields | {"conv_length": needed(c, "conv_L_cache")}
    sizes = {"linear_heads": "linear_num_value_heads", "linear_keys": "linear_num_key_heads", "linear_value": "linear_value_head_dim"}
    fields |= {ours: needed(c, theirs) for ours, theirs in sizes.items()}
    if c["model_type"] == qwen_next.KIND:
        experts = qwen_next.experts(c)
        return (ExpertLinearConfig if experts else LinearConfig), fields | experts
    if "num_experts" not in TYPES[c["model_type"]].keys.split():
        return LinearConfig, fields
    every = tuple(range(c["num_hidden_layers"]))  # the layers with experts, with a dense part beside them, and with a gate for that part
    mixture = Mixture(*(needed(c, key) for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size")))
    return ExpertLinearConfig, fields | dict(expert_layers=every, shared_layers=every, gated_shared=every, shared_width=needed(c, "shared_expert_intermediate_size"), mixture=mixture)


def window(c):
    if nanbeige.has_schedule(c):
        return None
    return active_window(c, DECODERS[c["model_type"]].window)


def near_layers(c, cache):
    """The fields of record.Config about the layers that see only the last tokens, where the file has room for more."""
    if not TYPES[c["model_type"]].near or not window(c) or window(c) >= largest_room(cache):
        return {}
    layers = tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind == "sliding_attention")
    return {"window": window(c), "window_layers": layers} if layers else {}


def in_groups(turned, width):
    """How many numbers of a head turn. A graph for a GPU has no way to turn a part of a head but in groups of eight."""
    if turned <= 0:
        raise Refused("No part of the head would turn. Use a partial_rotary_factor that turns at least one group of eight.")
    if turned != width and turned % 8:
        raise Refused(f"The positions turn {turned} of the {width} numbers of a head. Choose a partial_rotary_factor that turns a multiple of eight.")
    return turned


def two_rotations(c, width):
    """LFM 3 uses a separate base for window layers. Older two-entry settings also call proportional rotation default."""
    rope = rope_settings(c)
    near, far = (one_spelling(rope.get(kind) or {}) for kind in ("sliding_attention", "full_attention"))
    layers = tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind in WHOLE_TEXT)
    if not layers and "sliding_attention" in rope:
        return {"theta": one_rotation(c, near, width).base}, None
    share = far.pop("partial_rotary_factor", None)
    kinds = {"sliding_attention", "full_attention"}
    extra = rope.keys() - kinds
    if not kinds <= rope.keys() or extra - {"rope_type", "rope_theta"} or not share or near.get("partial_rotary_factor") not in (None, 1):
        raise Refused("config.json does not say for both kinds of layers how their heads turn (rope_parameters), and this tool does not guess it.")
    if extra:
        if any(rope[key] != far.get(key) for key in extra):
            raise Refused("Check rope_type and rope_theta against full_attention in rope_parameters.")
        if type(share) not in (float, int) or not 0 < share <= 1:
            raise Refused("Check partial_rotary_factor in full_attention.")
        if far.get("rope_type", "default") == "default" and share != 1:
            raise Refused("With these rope_parameters, default rotation turns the whole head in full_attention, but the graph would leave part fixed with this partial_rotary_factor.")
    if far.get("rope_type") == "proportional":
        far["rope_type"] = "default"
    near, far = one_rotation(c, near, width), one_rotation(c, far, width)
    turns = frequencies(far.base, width)
    turns[in_groups(int(share * width), width) // 2 :] = 0
    return {"theta": near.base, "frequencies": tuple(turns.tolist()), "frequency_layers": layers}, None


def spark_rotations(c, width):
    """Spark pairs the halves of the prefix that turns, with frequencies for that width (modeling_spark.py:25-57)."""
    rope = needed(c, "rope_parameters")
    if extra := rope.keys() - {"sliding_attention", "full_attention"}:
        raise Refused(f"Spark does not support {min(extra)} in rope_parameters.")
    if width % 8:
        raise Refused("Give a multiple of eight for head_dim in Spark.")

    def rotation(kind):
        part = rope.get(kind, {})
        if not isinstance(part, dict):
            raise Refused(f"Give an object for rope_parameters.{kind}.")
        if part.get("rope_type", "default") != "default":
            raise Refused(f"Spark supports only the default rope_type in rope_parameters.{kind}.")
        if extra := part.keys() - {"rope_theta", "partial_rotary_factor", "rope_type"}:
            raise Refused(f"Spark does not support {min(extra)} in rope_parameters.{kind}.")
        share = part.get("partial_rotary_factor", 1.)
        if type(share) not in (int, float) or not 0 < share <= 1:
            raise Refused(f"Give a partial_rotary_factor above zero and at most one for {kind}.")
        turned = in_groups(int(width * share), width)
        base = read_rotation({}, part.get("rope_theta", 10000.), turned, c["max_position_embeddings"]).base
        return base, turned

    near, far = rotation("sliding_attention"), rotation("full_attention")
    layers = tuple(i for i, kind in enumerate(c["layer_types"]) if kind == "full_attention")
    if len(layers) == c["num_hidden_layers"]:
        near = far
    fields = dict(theta=near[0], turned=near[1] if near[1] != width else 0)
    if layers and far != near:
        fields.update(frequencies=tuple(frequencies(*far).tolist()), frequency_layers=layers)
    return fields, None


def rotation_fields(c, head_dim):
    """(the fields of record.Config about the rotation, the number of positions up to which they hold)"""
    if c["model_type"] == "laguna":
        return laguna.rotation(c, head_dim)
    if c["model_type"] == "lfm3":
        return two_rotations(c, head_dim)
    if c["model_type"] == "spark2_5":
        return spark_rotations(c, head_dim)
    if c["model_type"] == "relic":
        return relic_rotations(c, tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind in WHOLE_TEXT), head_dim)
    turned = c["qk_rope_head_dim"] if c["model_type"] == bailing.KIND else in_groups(int(head_dim * turned_share(c)), head_dim)
    if c["model_type"] == aion.KIND:
        return aion.rotations(c, head_dim)
    if c["model_type"] == "olmo3":
        layers = tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind in WHOLE_TEXT)
        return olmo_rotations(c, layers, turned)
    dynamic = c["model_type"] in (*internlm.KINDS, "llama", "qwen2", "qwen3", "qwen3_moe") and dynamic_ntk(c)
    r = one_rotation(dynamic or c, {} if dynamic else rope_settings(c), turned)
    longest = c["max_position_embeddings"] if dynamic else r.longest
    return {"theta": r.base, "frequencies": r.frequencies, "rope_gain": r.gain, "turned": 0 if turned == head_dim else turned}, longest


# The whole


def passes(c):
    """How many times the model runs its layers."""
    return needed(c, "num_loops") if "num_loops" in DECODERS[c["model_type"]].keys.split() else 1


def limits(c, turn_limit):
    found = [(needed(c, "max_position_embeddings"), "The model was made for {} positions")]
    if (length := window(c)) and not TYPES[c["model_type"]].near:
        found.append((length, "The model looks back over {} positions only"))
    if turn_limit:
        found.append((turn_limit, "Behind {} positions the model turns its heads in another way"))
    return found


def choose_context(asked, found):
    longest, why = min(found)
    if asked is None:
        if longest < 64:
            raise Unusable("No default context fits the model, which needs at least 64 positions for --context.")
        return min(CONTEXT, longest // 64 * 64)
    if isinstance(asked, Open):
        if longest < 256:
            raise Unusable(f"{why.format(longest)}. Open lengths need at least 256 positions.")
        most = min(asked.most or CONTEXT, longest // 256 * 256)
        if largest_room(place_holder(most)) > longest:
            most -= 256
        if asked.most is None:
            return place_holder(most)
        if asked.most > most or asked.prime and largest_room(asked.prime) > longest:
            best = min(most, asked.most - 256)
            advice = f"give at most --context open:{best}" if best else "give a fixed length"
            raise Unusable(f"{why.format(longest)}, so {advice}.")
        return asked.prime or place_holder(asked.most)
    if asked > longest:
        raise Unusable(f"{why.format(longest)}; {asked} were asked for.")
    if asked < 64 or asked % 4:  # a GPU joins the operators of an attention only for a cache of such a length
        raise Unusable(f"The context has to be a multiple of 4 and at least 64; {asked} was asked for.")
    return asked


def to_config(c, context=None, count=None, *, whole=None):
    """The Config for the graph writer. `context` is a fixed length, an Open request or None."""
    if c.get("model_type") == "dory2":
        return looped.settings(c, context, count)
    if count is not None:
        raise Unusable("--passes is only for models of type dory2.")
    if isinstance(c, dict) and ("text_config" in c or c.get("model_type") in ("internvl_chat", "got_ocr2", "GOT", *ocr.KINDS, *wholes.QWEN2_VL)):
        c, whole = language_part(c)
    spec = DECODERS.get(c.get("model_type"))
    if spec and spec.loader:
        return spec.loader(c, context)
    hf_decoder.validate(c)
    if c["model_type"] == "llama":
        c = settled(c)
    if c["model_type"] in internlm.KINDS:
        c = internlm.defaults(c)
    if c.get("model_type") == "granitemoehybrid" and c.get("position_embedding_type") != "rope":
        from .granite import config
        return config(c, context)
    if c.get("model_type") in hf_corrected.TYPES:
        return hf_corrected.configuration(c, context)
    if c.get("model_type") in hf_latent.TYPES:
        return hf_latent.configuration(c, context, kimi=whole is WHOLES["kimi_vl"])
    if c.get("model_type") == "lfm2_moe":
        c = settled(c)
        hf_experts.check_rotation(c)
        for key in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "vocab_size", "max_position_embeddings"):
            hf_experts.integer(c, key)
        if c.get("head_dim") is not None:
            hf_experts.integer(c, "head_dim")
        for key in ("use_expert_bias", "norm_topk_prob", "conv_bias", "tie_word_embeddings"):
            hf_experts.boolean(c, key)
        for key in ("norm_eps", "routed_scaling_factor"):
            if type(c.get(key, 1)) not in (int, float) or not 2**-149 <= c.get(key, 1) <= 3.4028234663852886e38:
                raise Refused(f"Give a positive finite 32-bit number for {key}.")
        if not isinstance(c.get("layer_types"), list) or any(k not in ("conv", "full_attention") for k in kinds_of_layers(c)):
            raise Refused("Use conv or full_attention for each entry in layer_types.")
    if handlers := EXPERTS.get(c.get("model_type")):
        c = handlers[0](c)
    if c.get("model_type") == "seed_oss":
        c = dict(head_dim=128) | c
    if c.get("model_type") in ("seed_oss", ernie.KIND):
        hf_experts.check_rotation(c)
        for key in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "vocab_size", "max_position_embeddings"):
            hf_experts.integer(c, key)
        for key in ("num_key_value_heads", "head_dim"):
            if c.get(key) is not None:
                hf_experts.integer(c, key)
        if type(c.get("rms_norm_eps")) not in (int, float) or not 2**-126 <= c["rms_norm_eps"] <= 3.4028234663852886e38:
            raise Refused("Give a positive finite 32-bit number for rms_norm_eps.")
    c = scheduled(c)
    if c["model_type"] == "spark2_5" and c.get("layer_types") is None:
        c = dict(c, layer_types=["full_attention"] * needed(c, "num_hidden_layers"))
    if c["model_type"] == "laguna":
        c = laguna.whole_sizes(c)
    ordinary = c.get("model_type") in hf_experts.KINDS
    if ordinary:
        c, kind, more = hf_experts.ordinary(c)
        if isinstance(context, int) and context > c["max_position_embeddings"]:
            raise Unusable(f"The context of {context} exceeds max_position_embeddings ({c['max_position_embeddings']}).")
    check(c)
    t = TYPES[c["model_type"]]
    sizes = {ours: needed(c, theirs if c.get(theirs) is not None else t.same.get(theirs, theirs)) for ours, theirs in {**SIZES, **t.sizes}.items()}
    head_dim = c.get("head_dim") or t.head_dim
    if c["model_type"] == bailing.KIND:
        sizes["kv_heads"], head_dim, _ = bailing.sizes(c)
    if head_dim is None and sizes["hidden"] % sizes["heads"]:
        raise Refused("config.json gives no head_dim, and hidden_size is not a multiple of num_attention_heads.")
    head_dim = head_dim or sizes["hidden"] // sizes["heads"]
    if c["model_type"] in ("seed_oss", ernie.KIND) and head_dim % 2:
        raise Refused("Give an even head_dim for the rotary positions.")
    for key in ("attention_head_dim", "kv_channels", "rope_head_dim"):
        if c.get(key) not in (None, head_dim):
            raise Refused(f"config.json gives two sizes of a head (head_dim and {key}).")
    rotation, turn_limit = rotation_fields(c, head_dim)
    bounds = limits(c, turn_limit)
    if context is None and (rope := qwen_beta(c)) and rope.get("attn_factor") is None:
        before = c.get("original_max_position_embeddings") or rope["original_max_position_embeddings"]
        bounds.append((int(before), "The old default stops at {} positions"))
    cache = choose_context(context, bounds)
    if c["model_type"] == "spark2_5":
        sizes["norm_eps"] = c_float(sizes["norm_eps"]).value
    if turn_limit and largest_room(cache) > turn_limit and dynamic_ntk(c):
        raise Unusable(f"An open cache could exceed the dynamic rotation limit of {turn_limit} positions, so use --context {opened(cache)}.")
    scale = float(needed(c, "attention_multiplier")) if "attention_multiplier" in t.keys else 0.0
    if "attention_multiplier" in t.keys and scale == 0:
        raise Refused("This tool cannot write zero attention scaling. Use a checkpoint with a nonzero attention_multiplier.")
    if c["model_type"] == bailing.KIND:
        scale = bailing.sizes(c)[2]
    if c["model_type"] == muse_glimmer.TEXT:
        scale = c["qk_scale_factor"] * head_dim ** -0.5
    own, sizes["layers"] = sizes["layers"], sizes["layers"] * passes(c)
    between = tuple(range(own - 1, sizes["layers"] - 1, own))
    try:
        if not ordinary:
            kind, more = mixed_layers(c)
        if c["model_type"] == qwen_next.KIND and len(more.get("expert_layers", ())) == own:
            sizes["ffn"] = more["shared_width"]
        config = kind(**sizes, head_dim=head_dim, cache=cache, q_scale=scale, unrotated=unturned_layers(c), norms_between=between, **rotation, **more, **near_layers(c, cache), **t.config)
        return final_context(config, context, min(bounds)[0])
    except ValueError as e:
        raise Refused(f"config.json describes a decoder that this tool can not write: {e}.") from None


def factors(c):
    """Granite multiplies the token vectors, what each part adds, and the scores. Here the weights carry these factors. The last matrix gets
    the factor of the token table, so that a table which serves as both is stored once, and the gain of the last norm makes up for it."""
    if "residual_multiplier" not in DECODERS[c["model_type"]].keys:
        return {}
    part, table = float(needed(c, "residual_multiplier")), float(needed(c, "embedding_multiplier"))
    logits = float(needed(c, "logits_scaling"))
    if not table or not logits:
        raise Refused("Cannot scale the last norm. Use a checkpoint with nonzero embedding_multiplier and logits_scaling.")
    return {"embed": table, "head": table, "norm": 1 / (table * logits), "o": part, "down": part}


def check_options(config, a):
    """Options that require the ordinary decoder or a reusable file layout."""
    if isinstance(config, sage.Sage):
        sage.options(a)
    if isinstance(config, inkling.Inkling):
        from .inkling_file import options
        options(a)
    hybrid = getattr(config, "hybrid", None)
    if hybrid or config.query_rank or config.channels_apart:
        kind = hybrid or (olmicro.KIND if config.channels_apart else bailing.KIND)
        if a.layers_from:
            raise Refused(f"{kind} needs the original checkpoint for its state updates. Omit --layers-from.")
        if a.long_outputs and hybrid:
            raise Refused(f"Omit --long-outputs for {kind} because its recurrent layers use a separate reference.")
    if config.query_rank or config.sinks:
        if getattr(a, "device", "cpu") != "cpu" or getattr(a, "torch_cpu", False):
            raise Refused("Use --device cpu without --torch-cpu for this router.")

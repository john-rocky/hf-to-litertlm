"""The settings and tensor names of DFlash 2."""

from dataclasses import replace

import numpy as np

from . import draft_parent, draft_settings
from .errors import Refused, Unusable

CHANNELS, RANK, BEST = 16, 256, 16
KERNELS = "attention_conv", "mlp_conv"
LAYER = {k: k + ".kernel_projection.weight" for k in KERNELS} | {k + "_base": k + ".base_kernel" for k in KERNELS}
SELECT = dict(state="candidate_selector.hidden_projection.weight", pred="candidate_selector.predecessor_codebook", succ="candidate_selector.successor_codebook")
OTHER = {
    "mlp.w1.weight": "mlp.gate_proj.weight", "mlp.w2.weight": "mlp.down_proj.weight", "mlp.w3.weight": "mlp.up_proj.weight",
    "self_attn.out_proj.weight": "self_attn.o_proj.weight", "self_attn.q_layernorm.weight": "self_attn.q_norm.weight", "self_attn.k_layernorm.weight": "self_attn.k_norm.weight",
}

BLOCK = dict(conv_kernel_size=2, conv_group_size=CHANNELS, selector_rank=RANK, selector_top_k=BEST)
WORDS = set("""
input_embedding_scale architectures attention_bias attention_dropout attention_mode auto_map aux_hidden_state_layer_ids block_size bos_token_id checkpoint_format
draft_vocab_size dtype eos_token_id head_dim hidden_act hidden_size initializer_range intermediate_size is_causal layer_types markov_head_type mask_token_id
max_position_embeddings max_window_layers mlp_bias model_type norm_eps num_attention_heads num_hidden_layers num_key_value_heads
num_target_layers pad_token_id prediction_tokens rms_norm_eps rope_is_neox_style rope_parameters rope_theta sample_from_anchor
sliding_window sliding_window_non_causal speculators_config speculators_model_type speculators_version target_hidden_size target_layer_ids
target_model target_vocab_size tie_word_embeddings torch_dtype trained_context_length transformers_version use_cache use_sliding_window verified_anchor_tokens vocab_size
""".split()) | BLOCK.keys() | draft_parent.DIGESTS | {"target_revision", "base_model_name_or_path"}


def require(ok, what):
    if not ok:
        raise Refused(f"This tool cannot read DFlash 2 with {what}. Choose a matching DFlash 2 checkpoint with standard settings.")


def fields(s, names):
    require(isinstance(s, dict), "settings that are not an object")
    if extra := sorted(s.keys() - names):
        require(False, f"the unknown setting {extra[0]}")


def recognized(s):
    for part in (s, s.get("dflash_config"), s.get("native_model_kwargs"), s.get("transformer_layer_config")):
        if isinstance(part, dict) and part.keys() & (BLOCK.keys() | {"candidate_selector"}):
            return True
    return any("dflash2" in str(s.get(key)).lower() for key in ("architectures", "model_type", "speculators_model_type"))


def optional(s):
    """Some exporters spell out disabled options. Reject any change in their effect."""
    for key in ("use_gemma_norm", "attention_sink_bias", "has_embed_tokens", "has_lm_head"):
        require(s.get(key, False) is False, f"{key} other than false")
    if "has_lm_head" in s:
        require(s.get("draft_vocab_size") in (None, s.get("vocab_size")), "has_lm_head=false with a short vocabulary")
    for alias, key, kind in (("causal", "is_causal", bool), ("swa_window_size", "sliding_window", int)):
        if alias in s:
            require(type(s[alias]) is kind and type(s.get(key)) is kind and s[alias] == s[key],
                    f"{alias} without matching {key}")
    if "tap_shift" in s:
        require(type(s["tap_shift"]) is int and s["tap_shift"] == 0, "tap_shift other than zero")
    for key in ("attention_value_scale", "projector_type", "final_logit_softcapping", "quantization_config"):
        if s.get(key) is not None:
            raise Refused(f"DFlash 2 sets {key}={s[key]!r}. Choose a checkpoint trained without {key}.")
    for key in ("output_multiplier", "partial_rotary_factor"):
        value = s.get(key, 1)
        require(type(value) in (float, int) and value == 1, f"{key}={value!r} instead of one")
    if "is_neox_style" in s:
        require(type(s["is_neox_style"]) is bool and s["is_neox_style"] is s.get("rope_is_neox_style", True),
                "is_neox_style inconsistent with rope_is_neox_style")
    if "mask_token" in s:
        require(isinstance(s["mask_token"], str) and s["mask_token"], "an empty or invalid mask_token")
    if "specforge_artifact" in s:
        info = s["specforge_artifact"]
        fields(info, {"format", "version", "converter_version", "sglang_commit"})
        require(info.get("format") == "sglang" and all(type(info.get(k)) is int and info[k] > 0 for k in ("version", "converter_version"))
                and isinstance(info.get("sglang_commit"), str), "an invalid specforge_artifact")


OPTIONS = set("""
use_gemma_norm attention_sink_bias has_embed_tokens attention_value_scale projector_type final_logit_softcapping
output_multiplier partial_rotary_factor is_neox_style mask_token specforge_artifact quantization_config
dynamic_size tap_shift causal swa_window_size has_lm_head
""".split())


def settings(s):
    """Bring the words about a block together, keeping the library's layer numbers for drafter.known."""
    s = s.copy()
    for key in ("native_model_kwargs", "dflash_config"):
        more = s.pop(key, {})
        require(isinstance(more, dict), f"{key}={more!r}")
        for k, v in more.items():
            require(k not in s or s[k] == v, f"two values for {k}")
        s.update(more)
    layers = s.get("transformer_layer_config", {})
    library = draft_settings.library(s)
    kind = s.get("speculators_model_type")
    require(isinstance(layers, dict) and (kind == "dflash2" if library else kind is None), f"speculators_model_type={kind!r}")
    if not library:
        if "target_feature_sources" in s:
            raise Refused("DFlash 2 needs target_layer_ids alone. Choose a checkpoint without extra target_feature_sources.")
        if "feature_tap_mode" in s:
            raise Refused(f"Unknown feature_tap_mode={s['feature_tap_mode']!r}. Choose a draft that reads layer outputs directly.")
        if "ora" in s:
            raise Refused("The ora settings require a separate mask embedding and kept positions. Choose standard DFlash 2.")
        optional(s)
    fields(s, WORDS | ({"transformer_layer_config"} if library else OPTIONS))
    fields(layers, WORDS - BLOCK.keys())
    if library:
        layers = s["transformer_layer_config"] = layers.copy()
        if "rope_is_neox_style" in s:
            require(layers.get("rope_is_neox_style", s["rope_is_neox_style"]) == s["rope_is_neox_style"], "two values for rope_is_neox_style")
            layers["rope_is_neox_style"] = s["rope_is_neox_style"]
        if s.get("sample_from_anchor") is not False:
            raise Refused("DFlash 2 reserves the anchor row. Choose a checkpoint trained with sample_from_anchor=false.")
        require(s.get("target_hidden_size") in (None, layers.get("hidden_size")), "a different target_hidden_size")
        require("is_causal" not in s and "is_causal" not in layers, "is_causal in a speculators model")
    else:
        require("sliding_window_non_causal" not in s, "sliding_window_non_causal outside a speculators model")
    for part in (s, layers):
        kind = str(part.get("model_type", "")).lower()
        require(kind not in ("dspark", "dflash"), f"model_type={kind}")
        if part is s:
            require(kind not in ("qwen3_5", "qwen3_5_text"), f"model_type={kind}")
        require(part.get("speculators_model_type", "dflash2") == "dflash2", "another draft type")
        scale = part.get("input_embedding_scale", 1.0)
        require(type(scale) in (float, int) and scale == 1, "input_embedding_scale other than one")
    layout = dict(BLOCK, conv_group_size=32, selector_rank=128) if s.get("conv_group_size") == 32 else BLOCK
    if layout is BLOCK and not library and s.get("architectures") == ["DFlash2DraftModel"]:
        if s.get("selector_rank") == 32:
            layout = dict(BLOCK, selector_rank=32)
        elif (s.get("selector_rank"), s.get("selector_top_k")) == (128, 32):
            layout = dict(BLOCK, selector_rank=128, selector_top_k=32)
    for key, value in layout.items():
        require(type(s.get(key)) in (int, float) and s[key] == value, f"{key}={s.get(key)!r} instead of {value}")  # some makers write 16.0
        s[key] = value
    if s.get("mask_token_id") is None:
        raise Refused(draft_settings.NO_MASK)
    c = layers if library else s
    key = "aux_hidden_state_layer_ids" if library else "target_layer_ids"
    taps = s.get(key)
    require(isinstance(taps, list) and taps and all(type(i) is int for i in taps), f"no usable list for {key}")
    check_layers(c, library, layout["conv_group_size"])
    if "dynamic_size" in s:
        width = 4 * (c["hidden_size"] // s["conv_group_size"])
        require(type(s["dynamic_size"]) is int and s["dynamic_size"] == width, f"dynamic_size different from the kernel projection width {width}")
    block, vocab = s.get("block_size"), c["vocab_size"]
    require(type(block) is int and block >= 2, f"block_size={block!r}")
    require(type(s["mask_token_id"]) is int and 0 <= s["mask_token_id"] < vocab, f"mask_token_id={s['mask_token_id']!r}")
    known = vocab if s.get("draft_vocab_size") is None else s["draft_vocab_size"]
    require(type(known) is int and s["selector_top_k"] <= known <= vocab, f"draft_vocab_size={known!r}")
    for key, value in dict(attention_mode="gqa", markov_head_type="vanilla", verified_anchor_tokens=1, prediction_tokens=block - 1, sample_from_anchor=False).items():
        require(s.get(key, value) == value, f"{key}={s.get(key)!r}")
    for key in ("rope_is_neox_style", "is_causal", "use_sliding_window", "sliding_window_non_causal"):
        require(type(c.get(key, s.get(key, False))) is bool, f"an invalid {key}")
    if "speculators_config" in s:
        check_proposals(s["speculators_config"], block)
    return s


def check_layers(c, library, channels):
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size"):
        require(type(c.get(key)) is int and c[key] > 0, f"{key}={c.get(key)!r}")
    require(c["num_attention_heads"] % c["num_key_value_heads"] == 0, "unequal groups of query heads")
    width = c["head_dim"]
    require(width >= 8 and width & (width - 1) == 0, f"head_dim={width} outside the powers of two from 8 up")
    require(c["hidden_size"] % channels == 0, f"hidden_size outside groups of {channels}")
    eps = c.get("rms_norm_eps")
    require(draft_settings.positive_float(eps), f"rms_norm_eps={eps!r}")
    rope = c.get("rope_parameters") or {}
    fields(rope, {"rope_type", "rope_theta", "partial_rotary_factor"})
    if c.get("rope_theta") is not None:
        require(rope.get("rope_theta", c["rope_theta"]) == c["rope_theta"], "two values for rope_theta")
    theta = rope.get("rope_theta", c.get("rope_theta"))
    require(draft_settings.positive_float(theta), f"rope_theta={theta!r}")
    if c.get("layer_types") is not None:
        kinds = c["layer_types"]
        require(isinstance(kinds, list) and len(kinds) == c["num_hidden_layers"] and all(isinstance(k, str) for k in kinds), "an invalid layer_types list")
        if "sliding_attention" in kinds:
            window = c.get("sliding_window")
            require(c.get("use_sliding_window", not library) and type(window) is int and window > 0, "sliding attention without a window")


def check_proposals(spec, block):
    draft_settings.proposals(spec, "dflash2")
    for key in ("algorithm", "default_proposal_method"):
        require(key in spec, f"no {key}")
    for method in spec.get("proposal_methods", []):
        require(method.get("speculative_tokens") == block - 1, "speculative_tokens inconsistent with block_size")
        for key in ("proposal_type", "accept_tolerance", "verifier_accept_k"):
            require(key in method, f"no {key}")


def shapes(d):
    n = d.config.hidden
    layer = {k: (4 * (n // d.group), n) for k in KERNELS} | {k + "_base": (2, 2, n) for k in KERNELS}
    return {f"{i}.{key}": size for i in range(d.config.layers) for key, size in layer.items()} | {
        "state": (d.selector, n), "pred": (d.config.vocab, d.selector), "succ": (d.short or d.config.vocab, d.selector)}


def standard(tensors):
    found = {}
    for name, entry in tensors.items():
        if name.endswith("_codebook.weight"):
            name = name.removesuffix(".weight")
        if name.startswith("layers.") and name.count(".") >= 2:
            _, layer, role = name.split(".", 2)
            name = f"layers.{layer}.{OTHER.get(role, role)}"
        require(name not in found, f"two tensors for {name}")
        found[name] = entry
    return found


def with_kernels(checkpoint):
    """Only these small constants have to be read before the graph is written."""
    bases = {}
    for i in range(checkpoint.drafter.config.layers):
        for kind in KERNELS:
            weight = checkpoint(f"{i}.{kind}_base")
            base = weight.rows(0, 4).reshape(weight.shape)
            if not np.isfinite(base).all():
                raise Unusable(f"{weight.name} has values that are not finite. Check the weights of the draft model.")
            bases[f"d{i}.{kind}"] = base
    return replace(checkpoint.drafter, bases=bases)

"""Resolve duplicate declarations before interpreting a draft checkpoint."""
import json
import math
from pathlib import Path

from .errors import Refused, Unusable

FLAGS = set("""
is_causal use_sliding_window sliding_window_non_causal rope_is_neox_style sample_from_anchor
attention_bias mlp_bias tie_word_embeddings use_cache
""".split())


def check(ok, name, why):
    if not ok:
        raise Refused(f"The draft setting {name} {why}.")


def merge(a, b):
    for name in a.keys() & b.keys():
        if a[name] != b[name] or type(a[name]) is not type(b[name]):
            raise Refused(f"The draft model gives two values for {name}.")
    return a | b


def load(folder):
    def pairs(items):
        found = {}
        for name, value in items:
            if name in found:
                merge({name: found[name]}, {name: value})
            found[name] = value
        return found

    path = Path(folder, "config.json")
    try:
        settings = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
    except (ValueError, OSError, RecursionError):
        raise Unusable(f"Cannot read draft settings from {path}.") from None
    if not isinstance(settings, dict):
        raise Unusable(f"{path} must hold a JSON object.")
    return settings


def library(settings):
    return "transformer_layer_config" in settings


def read(settings, language):
    s = settings.copy()
    for key in ("native_model_kwargs", "dflash_config"):
        part = s.pop(key, {})
        check(isinstance(part, dict), key, "must be an object")
        s = merge(s, part)
    layers = s.get("transformer_layer_config", {})
    check(isinstance(layers, dict), "transformer_layer_config", "must be an object")
    # A library wrapper and its transformer can have different model types.
    combined = merge({k: v for k, v in s.items() if k not in ("model_type", "architectures")}, layers)
    for key in FLAGS & combined.keys():
        check(type(combined[key]) is bool, key, "must be a boolean")
    for name, expected in (("target_hidden_size", language.hidden), ("target_vocab_size", language.vocab),
                           ("num_target_layers", language.layers)):
        if combined.get(name) is not None:
            check(type(combined[name]) is int and combined[name] == expected, name, f"must match OLD ({expected})")
    for key in ("target_layer_ids", "aux_hidden_state_layer_ids"):
        if key in combined:
            taps = combined[key]
            check(isinstance(taps, list) and taps and all(type(i) is int for i in taps), key, "needs a nonempty list of layer numbers")
    if "aux_hidden_state_layer_ids" in combined and "target_layer_ids" in combined:
        check([i - 1 for i in combined["aux_hidden_state_layer_ids"]] == combined["target_layer_ids"],
              "target_layer_ids", "disagrees with aux_hidden_state_layer_ids")
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "block_size", "markov_rank"):
        if key in combined:
            check(type(combined[key]) is int and combined[key] >= int(key != "markov_rank"), key, "has an invalid size")
    if "num_attention_heads" in combined and "num_key_value_heads" in combined:
        check(combined["num_attention_heads"] % combined["num_key_value_heads"] == 0, "num_key_value_heads", "must divide num_attention_heads")
    if "head_dim" in combined:
        check(not combined["head_dim"] % 2, "head_dim", "must be even for rotation")
    if "mask_token_id" in combined:
        mask = combined["mask_token_id"]
        check(type(mask) is int and 0 <= mask < language.vocab, "mask_token_id", "must be inside the token table")
    if combined.get("draft_vocab_size") is not None:
        size = combined["draft_vocab_size"]
        check(type(size) is int and 0 < size <= language.vocab, "draft_vocab_size", "must fit the vocabulary")
    if "norm_eps" in combined and "rms_norm_eps" in combined:
        check(combined["rms_norm_eps"] == combined["norm_eps"], "norm_eps", "disagrees with rms_norm_eps")
    if "sample_from_anchor" in combined and not library(s):
        check(combined["sample_from_anchor"] == bool(s.get("markov_rank")), "sample_from_anchor", "disagrees with the draft type")
    check(combined.get("attention_mode", "gqa") == "gqa", "attention_mode", "must be gqa")
    if library(s):
        check("is_causal" not in combined, "is_causal", "is unsupported with transformer_layer_config")
        check(combined.get("hidden_act", "silu") == "silu", "hidden_act", "must be silu")
        check(combined.get("markov_head_type", "vanilla") == "vanilla", "markov_head_type", "must be vanilla")
    else:
        check("sliding_window_non_causal" not in combined, "sliding_window_non_causal", "needs transformer_layer_config")
        check(not (s.get("markov_rank") and s.get("is_causal")), "is_causal", "cannot be true for this DSpark model")
    kinds = combined.get("layer_types")
    if kinds is not None:
        check(isinstance(kinds, list) and kinds and all(isinstance(x, str) for x in kinds), "layer_types", "needs a nonempty list of layer types")
        if "sliding_attention" in kinds:
            window = combined.get("sliding_window")
            check(combined.get("use_sliding_window", not library(s)) and type(window) is int and window > 0,
                  "sliding_window", "needs a positive window with use_sliding_window enabled")
    rope = combined.get("rope_parameters")
    rope = {} if rope is None else rope
    check(isinstance(rope, dict), "rope_parameters", "must be an object")
    for name in rope.keys() - {"rope_theta", "rope_type", "partial_rotary_factor"}:
        check(False, "rope_parameters." + name, "is unsupported")
    for name in ("rope_scaling", "rotary_pct", "rope_interleaved", "attention_type", "attention_multiplier", "attn_logit_softcapping"):
        check(combined.get(name) is None, name, "is unsupported")
    for name, default in (("partial_rotary_factor", 1.), ("rope_type", "default")):
        check(combined.get(name, default) == default, name, "is unsupported")
    if combined.get("rope_theta") is not None:
        check(rope.get("rope_theta", combined["rope_theta"]) == combined["rope_theta"], "rope_theta", "disagrees with rope_parameters")
    for key in ("rope_theta", "rms_norm_eps", "norm_eps"):
        value = rope.get(key, combined.get(key))
        if value is not None:
            check(type(value) in (float, int) and math.isfinite(value) and value > 0, key, "must be positive and finite")
    if library(s):
        layers = s["transformer_layer_config"] = layers.copy()
        for key in ("rope_theta", "rope_parameters", "rope_is_neox_style", "layer_types", "sliding_window", "use_sliding_window",
                    "attention_bias", "mlp_bias", "norm_eps", "rms_norm_eps", "hidden_size", "vocab_size", "num_hidden_layers",
                    "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size"):
            if key in s:
                layers[key] = s[key]
        for key in ("sliding_window_non_causal", "target_model", "mask_token_id", "aux_hidden_state_layer_ids", "sample_from_anchor",
                    "draft_vocab_size", "block_size", "markov_rank", "prediction_tokens", "verified_anchor_tokens", "speculators_config"):
            if key in layers:
                s[key] = layers[key]
    if "norm_eps" in combined:
        s.get("transformer_layer_config", s)["rms_norm_eps"] = combined["norm_eps"]
    target(s)
    return s


def target(settings):
    spec = settings.get("speculators_config") or {}
    verifier = spec.get("verifier") if isinstance(spec, dict) else None
    named = verifier.get("name_or_path") if isinstance(verifier, dict) else None
    direct = settings.get("target_model")
    check(not direct or not named or direct == named, "target_model", "disagrees with verifier.name_or_path")
    return direct or named

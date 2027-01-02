"""Checks that depend on several settings of the Muse Glimmer decoder."""
import math

from .errors import Refused

TEXT = "muse_glimmer_text"


def defaults(c):
    """Both schedules count back from the last layer, independently of any explicit schedule."""
    c = dict(hidden_activation="silu", attention_bias=False, tie_word_embeddings=False,
             post_norm_eps=1e-8, sliding_window=2048, rms_norm_eps=1e-5, qk_scale_factor=3.87,
             output_multiplier=0.19611613513818404, final_logit_softcapping=20.) | c
    if c.get("attention_dropout") is None:
        c["attention_dropout"] = 0.
    size(c, "num_hidden_layers")
    layers = range(c["num_hidden_layers"] - 1, -1, -1)
    if c.get("layer_types") is None:
        c["layer_types"] = ["sliding_attention" if i % 4 else "full_attention" for i in layers]
    if c.get("layer_rope_theta") is None:
        base = rotation(c)
        c["layer_rope_theta"] = [base if i % 4 else 0 for i in layers]
    return c


def positive(c, key):
    value = c.get(key)
    if type(value) not in (int, float) or not 2**-149 <= value <= 3.4028234663852886e38:
        raise Refused(f"Give a positive finite 32-bit number for {key}.")
    return value


def size(c, key, minimum=1):
    if type(c.get(key)) is not int or c[key] < minimum:
        raise Refused(f"Give an integer of at least {minimum} for {key}.")


def rotation(c):
    rope = c.get("rope_parameters")
    if not isinstance(rope, dict) or rope.get("rope_type") != "default" or set(rope) != {"rope_type", "rope_theta"}:
        raise Refused("Give only rope_type default and rope_theta in rope_parameters.")
    base = positive(rope, "rope_theta")
    if base <= 1:
        raise Refused("Give a rope_theta greater than one.")
    return base


def metadata(c):
    if "dtype" in c and c["dtype"] not in ("bfloat16", "float16", "float32"):
        raise Refused("Use bfloat16, float16 or float32 for dtype.")
    if "transformers_version" in c and not isinstance(c["transformers_version"], str):
        raise Refused("Give transformers_version as text.")


def wrapper(c, keys, name):
    metadata(c)
    if extra := c.keys() - keys:
        raise Refused(f"Check the unsupported Muse Glimmer setting {min(extra)} outside text_config.")
    if c["text_config"].get("architectures", [name]) != [name]:
        raise Refused(f"Use {name} for architectures inside text_config.")
    for key in ("image_token_id", "video_token_id", "out_hidden_size", "projector_hidden_size"):
        if key in c:
            size(c, key, 0 if key.endswith("_id") else 1)
    if c.get("projector_hidden_act", "gelu") != "gelu":
        raise Refused("Use a Muse Glimmer checkpoint with projector_hidden_act set to gelu.")
    if c.get("vision_config") is not None:
        vision(c["vision_config"])


def vision(c):
    """The file leaves the picture encoder out, so its settings change nothing. Only its name is checked."""
    if not isinstance(c, dict) or c.get("model_type", "muse_glimmer_vision") != "muse_glimmer_vision":
        raise Refused("Give a muse_glimmer_vision object for vision_config.")


def validate(c, known):
    metadata(c)
    known = known - {"rope_theta", "rope_scaling", "max_window_layers", "use_sliding_window"}
    if extra := c.keys() - known:
        raise Refused(f"Check the unsupported Muse Glimmer setting {min(extra)} in text_config.")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size", "max_position_embeddings",
                "head_dim", "num_attention_heads", "num_key_value_heads"):
        size(c, key)
    if c["num_attention_heads"] % c["num_key_value_heads"]:
        raise Refused("Give a multiple of num_key_value_heads for num_attention_heads.")
    if c["hidden_size"] % c["num_attention_heads"]:
        raise Refused("Give a multiple of num_attention_heads for hidden_size.")
    if c["head_dim"] % 8:
        raise Refused("Give a multiple of eight for head_dim.")
    for key in ("rms_norm_eps", "post_norm_eps", "qk_scale_factor", "output_multiplier", "final_logit_softcapping"):
        positive(c, key)
    if not 2**-149 <= c["output_multiplier"] / c["final_logit_softcapping"] <= 3.4028234663852886e38:
        raise Refused("Choose output_multiplier and final_logit_softcapping with a positive finite 32-bit ratio.")
    if c["qk_scale_factor"] * c["head_dim"] ** -.5 < 2**-149:
        raise Refused("Give a qk_scale_factor large enough for a positive 32-bit query scale.")
    if "initializer_range" in c:
        positive(c, "initializer_range")
    for key in ("bos_token_id", "pad_token_id", "eos_token_id"):
        if c.get(key) is not None:
            ids = c[key] if key == "eos_token_id" and isinstance(c[key], list) else [c[key]]
            if not ids or any(type(i) is not int or not 0 <= i < c["vocab_size"] for i in ids):
                raise Refused(f"Give valid vocabulary indices for {key}.")
    if type(c.get("attention_dropout", 0)) not in (int, float) or c.get("attention_dropout", 0) != 0:
        raise Refused("Set attention_dropout to zero for Muse Glimmer.")
    for key in ("attention_bias", "tie_word_embeddings", "mlp_bias", "lm_head_bias"):
        if c.get(key, False) is not False:
            raise Refused(f"Set {key} to false for Muse Glimmer.")
    if c.get("use_cache", True) is not True:
        raise Refused("Set use_cache to true for Muse Glimmer.")
    schedule(c)


def schedule(c):
    rotation(c)
    kinds, turns = c.get("layer_types"), c.get("layer_rope_theta")
    for key, entries in (("layer_types", kinds), ("layer_rope_theta", turns)):
        if not isinstance(entries, list) or len(entries) != c["num_hidden_layers"]:
            raise Refused(f"Give one entry per layer in {key}.")
    # The forward pass computes one set of waves and only tests each entry for zero.
    for i, (kind, theta) in enumerate(zip(kinds, turns)):
        if kind not in ("sliding_attention", "full_attention"):
            raise Refused(f"Use sliding_attention or full_attention in layer_types at layer {i}.")
        if type(theta) is not int and (type(theta) is not float or not math.isfinite(theta)):
            raise Refused(f"Give a finite number in layer_rope_theta at layer {i}.")
    if c["sliding_window"] is not None or "sliding_attention" in kinds:
        size(c, "sliding_window")

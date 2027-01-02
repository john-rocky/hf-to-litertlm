"""Layer schedules and windows supplied by the authors' configuration classes."""
from . import aion, muse_glimmer, olmicro, qwen_next
from .errors import Refused


def interval(c, key):
    value = c.get(key, 4)
    if type(value) is not int or value < 1:
        raise Refused(f"Cannot determine the layer schedule. Give a positive integer for {key} in config.json.")
    return value


def check_schedule(c):
    count = c.get("num_hidden_layers")
    if count is not None and (type(count) is not int or count < 1):
        raise Refused("Cannot determine the layer schedule. Give a positive integer for num_hidden_layers in config.json.")
    for key, item in (("layer_types", str), ("no_rope_layers", int), ("full_attn_idxs", int)):
        values = c.get(key)
        if values is not None and (not isinstance(values, list) or not all(isinstance(v, item) for v in values)):
            raise Refused(f"Cannot determine the layer schedule. Check the list of values for {key} in config.json.")


def scheduled(c):
    check_schedule(c)
    kind = c.get("model_type")
    if kind == aion.KIND:
        return aion.settings(c)
    if kind == muse_glimmer.TEXT:
        return muse_glimmer.defaults(c)
    if kind == qwen_next.KIND:
        c = qwen_next.settings(c)
    if kind not in ("qwen3_5_text", "qwen3_5_moe_text", qwen_next.KIND, "smollm3", "qwen3") or c.get("num_hidden_layers") is None:
        return c
    layers = range(c["num_hidden_layers"])
    if kind == "smollm3" and c.get("no_rope_layers") is None:
        every = interval(c, "no_rope_layer_interval")
        c = dict(c, no_rope_layers=[int((i + 1) % every != 0) for i in layers])
    if c.get("layer_types") is not None:
        if len(c["layer_types"]) != len(layers):
            raise Refused("Give a layer type for every layer in config.json (layer_types).")
        return c
    if kind in ("qwen3_5_text", "qwen3_5_moe_text", qwen_next.KIND):
        every = interval(c, "full_attention_interval")
        return dict(c, layer_types=["linear_attention" if (i + 1) % every else "full_attention" for i in layers])
    if not c.get("use_sliding_window") or c.get("sliding_window", 4096 if kind == "qwen3" else None) is None:
        return c
    if kind == "qwen3":
        first = c.get("max_window_layers", 28)
        if type(first) is not int:
            raise Refused("Cannot locate the first window. Give an integer for max_window_layers in config.json.")
        sliding = [i >= first for i in layers]
    else:
        sliding = [not turn for turn in c["no_rope_layers"]]
    return dict(c, layer_types=["sliding_attention" if active else "full_attention" for active in sliding])


def active_window(c, default):
    kind = c["model_type"]
    length = c.get("sliding_window", default)
    sliding = "sliding_attention" in (c.get("layer_types") or ())
    # Qwen clears the length when disabled. SmolLM keeps it for the mask of an explicit sliding layer.
    if kind == "qwen3" and not c.get("use_sliding_window"):
        return None
    if kind in ("qwen3", "smollm3"):
        if not sliding:
            return None
    elif kind != "ministral3" and c.get("use_sliding_window") is False:
        length = None
    if length is None and sliding:
        raise Refused("Some layers look back over a window (layer_types), but config.json does not say how long it is.")
    if length is not None and (type(length) is not int or length < 1):
        raise Refused("Cannot write this window. Give a positive integer for sliding_window in config.json.")
    return length


def unturned_layers(c):
    if c["model_type"] == muse_glimmer.TEXT:
        return tuple(i for i, theta in enumerate(c["layer_rope_theta"]) if theta == 0)
    if c["model_type"] in ("flint", olmicro.KIND):
        return tuple(i for i, kind in enumerate(c["layer_types"]) if kind == "full_attention")
    if c["model_type"] != "smollm3":
        return ()
    turns = c["no_rope_layers"]
    if len(turns) != c["num_hidden_layers"]:
        raise Refused("no_rope_layers in config.json does not have one value for every layer.")
    return tuple(i for i, turn in enumerate(turns) if not turn)

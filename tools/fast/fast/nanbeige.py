"""Tamaki-3B ships the Nanbeige 4.3 decoder unchanged.

NanbeigeModel.forward builds one causal mask before the loops and uses an
independent cache index for each visit. It constructs DynamicCache without
a config. A caller that supplies a sliding cache can get different logits.
Recognize the published schedule format only, and tell the user which
calculation the graph implements.
"""
from .errors import Refused

KEYS = "hybrid_layer_types sliding_window_pattern shared_kv_from sliding_window_sink_tokens"
NOTE = (
    "This file follows the Nanbeige forward pass with its own cache. "
    "Every layer sees the whole prefix and keeps separate keys and values on each pass. "
    "The Tamaki window, sink tokens and cache sharing settings do not take effect. "
    "Generation with an external sliding cache can give different answers."
)


def has_schedule(c):
    return c["model_type"] == "nanbeige" and any(c.get(k) is not None for k in KEYS.split())


def check_schedule(c, layers):
    """One entry per logical layer. A shared layer can have its own window flag."""
    loops = c.get("num_loops")
    if type(loops) is not int or loops < 1:
        raise Refused("Tamaki needs a positive integer for num_loops.")
    count = layers * loops
    for key in ("hybrid_layer_types", "sliding_window_pattern", "shared_kv_from"):
        if not isinstance(c.get(key), list) or len(c[key]) != count:
            raise Refused(f"Tamaki needs {count} entries in {key}, one for each layer across all passes.")
    if type(c.get("sliding_window")) is not int or c["sliding_window"] < 1:
        raise Refused("Tamaki needs a positive integer for sliding_window.")
    sinks = c.get("sliding_window_sink_tokens")
    if type(sinks) is not int or sinks < 0:
        raise Refused("Tamaki needs a nonnegative integer for sliding_window_sink_tokens.")
    for key in ("layer_types", "use_sliding_window", "max_window_layers"):
        if c.get(key) is not None:
            raise Refused(f"This tool does not know Tamaki settings with {key}.")
    kinds = c["hybrid_layer_types"]
    for i, (kind, sliding, source) in enumerate(zip(kinds, c["sliding_window_pattern"], c["shared_kv_from"])):
        if kind not in ("full_attention", "sliding_attention", "shared_kv"):
            raise Refused(f"Unknown layer in hybrid_layer_types at position {i}.")
        if type(sliding) is not bool or (kind != "shared_kv" and sliding != (kind == "sliding_attention")):
            raise Refused(f"Check sliding_window_pattern for layer {i} against hybrid_layer_types.")
        if kind == "shared_kv":
            if type(source) is not int or not 0 <= source < i or kinds[source] == "shared_kv":
                raise Refused(f"shared_kv_from for layer {i} must name an earlier layer with its own keys and values.")
        elif source is not None:
            raise Refused(f"Only a shared_kv layer can name a source in shared_kv_from. Check layer {i}.")

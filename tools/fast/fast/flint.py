"""Flint's attention and expert schedules are independent."""
from .errors import Refused
from . import mixtures
from .record import ExpertConfig


def settings(c):
    c = dict(c)
    c.setdefault("head_dim", 128)
    c.setdefault("decoder_sparse_step", 1)
    c.setdefault("sliding_window", 513)
    for key in ("head_dim", "decoder_sparse_step", "sliding_window",
                "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_size", "intermediate_size",
                "vocab_size", "max_position_embeddings", "shared_expert_intermediate_size", "num_experts",
                "moe_intermediate_size", "num_experts_per_tok"):
        if type(c.get(key)) is not int or c[key] < 1:
            raise Refused(f"Give a positive integer for {key} in config.json.")
    if c["head_dim"] % 8:
        raise Refused("Use a head_dim divisible by eight.")
    for key in ("tie_word_embeddings", "attention_bias", "norm_topk_prob", "use_sliding_window"):
        if key in c and type(c[key]) is not bool:
            raise Refused(f"Set {key} to true or false.")

    def positive(key, value):
        if type(value) not in (int, float) or not 2**-149 <= value <= 3.4028234663852886e38:
            raise Refused(f"Give a positive finite 32-bit number for {key}.")

    positive("rms_norm_eps", c.get("rms_norm_eps"))
    for key in ("rope_parameters", "rope_scaling", None):
        source = c if key is None else c.get(key)
        if source is None:
            continue
        if not isinstance(source, dict):
            raise Refused(f"Give {key} as an object.")
        if "rope_theta" in source:
            positive("rope_theta", source["rope_theta"])

    count = c["num_hidden_layers"]
    if c.get("layer_types") is None:
        c["layer_types"] = ["full_attention" if i < 2 or i == count - 1 or i % 4 == 1 else "sliding_attention" for i in range(count)]
    layers = c["layer_types"]
    if not isinstance(layers, list) or len(layers) != count or any(x not in ("full_attention", "sliding_attention") for x in layers):
        raise Refused("Give full_attention or sliding_attention for every layer in layer_types.")
    full = [i for i, kind in enumerate(layers) if kind == "full_attention"]
    indices = c.get("no_rope_layer_indices", full)
    if indices != full or any(type(i) is not int for i in indices):
        raise Refused("List the full attention layers in order in no_rope_layer_indices.")
    return c


def sparse_layers(c):
    n, step = c["num_hidden_layers"], c.get("decoder_sparse_step", 1)
    dense = c.get("mlp_only_layers")
    if dense is None:
        dense = [0, 1]
    if (not isinstance(dense, list) or any(type(i) is not int or not 0 <= i < n for i in dense)
            or len(set(dense)) != len(dense)):
        raise Refused("Give distinct layer numbers in mlp_only_layers.")
    layers = tuple(i for i in range(step - 1, n, step) if i not in dense)
    if not layers:
        raise Refused("Leave at least one expert layer in mlp_only_layers and decoder_sparse_step.")
    return layers


def experts(c):
    layers = sparse_layers(c)
    mixture = mixtures.read(c)
    return ExpertConfig, dict(expert_layers=layers, shared_layers=layers, mixture=mixture, shared_width=c["shared_expert_intermediate_size"])

"""Read the routed experts from the settings of a checkpoint."""
from dataclasses import dataclass

from .errors import Refused
from .record import ExpertConfig, Mixture


@dataclass(frozen=True)
class UngatedConfig(ExpertConfig):
    """Attention layers with squared ReLU and an optional shared projection."""

    activation: str = "relu2"

    def __post_init__(self):
        if self.activation != "relu2" or (self.mixture is not None and self.mixture.gate):
            raise ValueError("use squared ReLU for experts without a gate")
        if self.expert_layers != tuple(range(self.layers)):
            raise ValueError("use experts in every layer")
        # Config checks the activation of the dense gate even when no layer has one.
        object.__setattr__(self, "activation", "silu")
        super().__post_init__()
        object.__setattr__(self, "activation", "relu2")


def read(settings):
    """The correction can be dropped with replace(mixture, bias=False) once all layers' weights prove it is zero."""
    counts = [settings[k] for k in ("num_experts", "n_routed_experts", "num_local_experts") if settings.get(k) is not None]
    if not counts or any(n != counts[0] for n in counts):
        raise Refused("Give one consistent number of experts in config.json.")
    for key in ("num_experts_per_tok", "moe_intermediate_size"):
        if settings.get(key) is None:
            raise Refused(f"Give {key} in config.json.")
    for key in ("n_group", "topk_group"):
        value = settings.get(key, 1)
        if value is not None and (type(value) is not int or value != 1):
            raise Refused(f"Use a router without groups ({key} must be 1).")
    if settings.get("moe_latent_size") is not None:
        raise Refused("Use experts that read the full hidden state (moe_latent_size must be null).")
    if settings.get("mlp_bias", False) is not False:
        raise Refused("Use expert matrices without a bias (mlp_bias must be false).")
    activation = settings.get("mlp_hidden_act", settings.get("hidden_act", "silu"))
    if activation not in ("silu", "gelu", "relu2"):
        raise Refused(f"Use SiLU, GELU or squared ReLU for the experts instead of {activation!r}.")
    normalize = settings.get("norm_topk_prob", True)
    if type(normalize) is not bool:
        raise Refused("Set norm_topk_prob to true or false in config.json.")
    corrected = settings.get("model_type") == "minicpm5_moe"
    factor = settings.get("routed_scaling_factor", 3.66 if corrected else 1.)
    gate = activation != "relu2"
    flint = settings.get("model_type") == "flint"
    lfm = settings.get("model_type") == "lfm2_moe"
    sigmoid = corrected or not gate or flint or lfm
    if type(factor) not in (int, float) or not factor > 0 or ((not sigmoid or not normalize) and factor != 1):
        raise Refused("Use a positive routed_scaling_factor of 1 unless the router normalizes sigmoid shares.")
    shares = "sigmoid" if sigmoid else "chosen" if normalize else "all"
    try:
        return Mixture(counts[0], settings["num_experts_per_tok"], settings["moe_intermediate_size"], shares,
                       gate=gate, bias=corrected or not gate or lfm, total=factor if normalize and sigmoid else 0.,
                       epsilon=0. if flint else 1e-6 if lfm else 1e-20)
    except ValueError as why:
        raise Refused(f"Check the experts in config.json because {why}.") from None


def minicpm_settings(c):
    """MiniCPM5 uses different defaults for missing and explicitly null head sizes."""
    c = dict(c)
    for key in ("num_hidden_layers", "num_attention_heads", "hidden_size", "intermediate_size", "vocab_size", "max_position_embeddings"):
        if type(c.get(key)) is not int or c[key] < 1:
            raise Refused(f"Give a positive integer for {key} in config.json.")
    heads = c["num_attention_heads"]
    if c.get("head_dim", 128) is None:
        c["head_dim"] = c["hidden_size"] // heads
    if c.get("num_key_value_heads", 2) is None:
        c["num_key_value_heads"] = heads
    c.setdefault("num_key_value_heads", 2)
    for key in ("head_dim", "num_key_value_heads"):
        if key in c and (type(c[key]) is not int or c[key] < 1):
            raise Refused(f"Give a positive integer for {key} in config.json.")
    if c.get("head_dim", 128) % 2:
        raise Refused("Use an even head_dim for rotary positions.")

    def positive(key, value):
        if type(value) not in (int, float) or not 2**-149 <= value <= 3.4028234663852886e38:
            raise Refused(f"Give a positive finite 32-bit number for {key}.")

    positive("rms_norm_eps", c.get("rms_norm_eps"))
    positive("routed_scaling_factor", c.get("routed_scaling_factor", 3.66))
    if c.get("rope_theta") is not None:
        positive("rope_theta", c["rope_theta"])
    for key in ("rope_scaling", "rope_parameters"):
        rope = c.get(key)
        if rope is None:
            continue
        if not isinstance(rope, dict):
            raise Refused(f"Give the rotary settings in {key} as an object.")
        if "rope_theta" in rope:
            positive("rope_theta", rope["rope_theta"])
    layers = c.get("layer_types")
    if layers is not None and (not isinstance(layers, list) or len(layers) != c["num_hidden_layers"]
                               or any(k not in ("full_attention", "attention") for k in layers)):
        raise Refused("Use full attention for every entry in layer_types.")
    for key in ("n_group", "topk_group", "n_shared_experts"):
        if type(c.get(key, 1)) is not int or c.get(key, 1) != 1:
            raise Refused(f"MiniCPM5 needs {key} set to 1.")
    for key in ("norm_topk_prob", "use_gated_attention"):
        if c.get(key, True) is not True:
            raise Refused(f"MiniCPM5 needs {key} set to true.")
    if type(c.get("tie_word_embeddings", False)) is not bool:
        raise Refused("Set tie_word_embeddings to true or false.")
    return c


def sparse_layers(c):
    """The explicit list and the dense prefix must describe the same layers when both are given."""
    n = c["num_hidden_layers"]
    kinds = c.get("mlp_layer_types")
    first = c.get("first_k_dense_replace", 1 if kinds is None else 0)
    if type(first) is not int or not 0 <= first < n:
        raise Refused("Set first_k_dense_replace to a nonnegative integer that leaves at least one sparse layer.")
    if kinds is None:
        return tuple(range(first, n))
    if not isinstance(kinds, list) or len(kinds) != n or any(k not in ("dense", "sparse") for k in kinds) or "sparse" not in kinds:
        raise Refused("Give dense or sparse for each layer in mlp_layer_types and include at least one sparse layer.")
    layers = tuple(i for i, kind in enumerate(kinds) if kind == "sparse")
    if "first_k_dense_replace" in c and layers != tuple(range(first, n)):
        raise Refused("Give matching first_k_dense_replace and mlp_layer_types settings.")
    return layers


def minicpm(c):
    layers = sparse_layers(c)
    mixture = read(c)
    return ExpertConfig, dict(activation_note="fp32", expert_layers=layers, shared_layers=layers, mixture=mixture, shared_width=mixture.width)

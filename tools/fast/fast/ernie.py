"""ERNIE selects experts with a correction but pays them their uncorrected probabilities."""
from .errors import Refused
from .hf_experts import integer
from .record import Config, ExpertConfig, Mixture

KIND = "ernie4_5_moe"


def settings(c):
    s = dict(moe_layer_start_index=1, moe_layer_end_index=-1, moe_layer_interval=1, moe_num_experts=64,
             moe_num_shared_experts=2, moe_intermediate_size=1536, moe_k=6, moe_norm_min=1e-12) | c
    n = integer(s, "num_hidden_layers")
    first = integer(s, "moe_layer_start_index", 0)
    last = integer(s, "moe_layer_end_index", -1)
    if last == -1:
        s["moe_layer_end_index"] = last = n - 1
    if not first <= last < n:
        raise Refused("Give an inclusive range of expert layers within num_hidden_layers.")
    integer(s, "moe_layer_interval")
    integer(s, "moe_num_shared_experts", 0)
    integer(s, "moe_intermediate_size")
    if integer(s, "moe_k") > integer(s, "moe_num_experts"):
        raise Refused("Give moe_k no greater than moe_num_experts.")
    minimum = s["moe_norm_min"]
    if type(minimum) not in (int, float) or not 2**-126 <= minimum <= 3.4028234663852886e38:
        raise Refused("Give a positive finite 32-bit number for moe_norm_min.")
    for key in ("num_mtp_layers", "num_nextn_predict_layers"):
        if s.get(key) is not None and integer(s, key, 0) > 1:
            raise Refused("Give at most one look-ahead layer.")
    return s


def layers(s):
    indexes = range(s["moe_layer_start_index"], s["moe_layer_end_index"] + 1)
    sparse = tuple(i for i in indexes if (i + 1) % s["moe_layer_interval"] == 0)
    if not sparse:
        return Config, {}
    mix = Mixture(s["moe_num_experts"], s["moe_k"], s["moe_intermediate_size"], "corrected",
                  bias=True, minimum=s["moe_norm_min"])
    width = s["moe_num_shared_experts"] * mix.width
    # The denominator can be smaller than the least normal half.
    return ExpertConfig, dict(expert_layers=sparse, shared_layers=sparse if width else (), shared_width=width,
                              mixture=mix, activation_note="fp32")

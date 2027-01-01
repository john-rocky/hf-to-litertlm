"""Settings shared by the two 2.1 checkpoints."""
import math

from .errors import Refused
from .hf_rotation import check_number, read_rotation, rope_settings
from .record import ExpertConfig, Mixture

TYPES = {  # the fields of hf_config.Type
    "laguna": dict(
        name="LagunaForCausalLM",
        keys="num_attention_heads_per_layer mlp_layer_types gating_types num_experts num_experts_per_tok moe_intermediate_size "
             "shared_expert_intermediate_size router_aux_loss_coef partial_rotary_factor is_causal",
        must={"gating": "per-head", "norm_topk_prob": True, "decoder_sparse_step": 1, "mlp_only_layers": [0],
              "moe_apply_router_weight_on_input": False, "moe_routed_scaling_factor": 2.5, "moe_router_logit_softcapping": (0., None),
              "attention_bias": False, "tie_word_embeddings": False},
        config={"qk_norm": "before", "head_gates": True, "head_activation": "softplus"},
        tensors={"head_gate": "self_attn.g_proj.weight", "expert_router": "mlp.gate.weight", "expert_bias": "mlp.experts.e_score_correction_bias"},
        ways=("default", "yarn"), near=True,
    ),
}


SIZES = ("num_hidden_layers", "num_key_value_heads", "num_attention_heads", "head_dim",
         "hidden_size", "intermediate_size", "vocab_size", "max_position_embeddings",
         "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size")


def whole_sizes(c):
    """JSON can spell an integer with a decimal point."""
    def whole(value):
        return int(value) if isinstance(value, float) and value.is_integer() else value

    c = dict(c)
    for key in (*SIZES, "sliding_window", "decoder_sparse_step"):
        if key in c:
            c[key] = whole(c[key])
    for key in ("num_attention_heads_per_layer", "mlp_only_layers"):
        if isinstance(c.get(key), list):
            c[key] = [whole(value) for value in c[key]]
    return c


def validate(c):
    if c.get("is_causal", True) is not True:
        raise Refused("Laguna requires is_causal to be true.")
    if c.get("swa_rope_parameters") is not None:
        raise Refused("Omit swa_rope_parameters and give the sliding rotation under rope_parameters.")
    if "original_max_position_embeddings" in c:
        raise Refused("Give original_max_position_embeddings only inside the full attention rotation.")
    for key in ("initializer_range", "attention_dropout", "router_aux_loss_coef", "pad_token_id", "bos_token_id",
                "eos_token_id", "rope_parameters", "partial_rotary_factor", "num_attention_heads_per_layer",
                "layer_types", "mlp_layer_types", "gating_types", "moe_routed_scaling_factor", "sliding_window",
                "decoder_sparse_step", "mlp_only_layers"):
        if isinstance(c.get(key), (bool, str)):
            raise Refused(f"Give Laguna a valid value for {key} instead of a Boolean or text.")
    if c.get("gating") != "per-head":
        raise Refused('Laguna requires gating="per-head" as in the 2.1 checkpoints.')
    for key in SIZES:
        if type(c.get(key)) is not int or c[key] < 1:
            raise Refused(f"Give Laguna a positive integer for {key}.")
    if (c.get("attention_bias") is not False or c.get("tie_word_embeddings") is not False
            or type(c.get("decoder_sparse_step")) is not int or c.get("use_sliding_window") is False
            or c.get("mlp_only_layers") != [0] or type(c["mlp_only_layers"][0]) is not int):
        raise Refused("Use bias-free attention, separate output weights and a dense first layer.")
    eps = c.get("rms_norm_eps")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise Refused("Give a finite positive rms_norm_eps.")
    if type(c.get("moe_router_logit_softcapping", 0)) not in (float, int):
        raise Refused("Use zero or omit moe_router_logit_softcapping.")
    if c.get("rope_theta") is not None:
        raise Refused("Give rope_theta only inside the Laguna rotations.")
    if not isinstance(c.get("rope_parameters"), dict):
        raise Refused("Give both Laguna rotations under rope_parameters.")
    if not isinstance(c.get("layer_types"), list) or not all(isinstance(k, str) for k in c["layer_types"]):
        raise Refused("List the attention types for every layer.")


def layers(c):
    n = c["num_hidden_layers"]
    heads = c.get("num_attention_heads_per_layer")
    kinds = c.get("layer_types")
    sparse = tuple(range(1, n))
    if n < 2 or c.get("mlp_layer_types") != ["dense"] + ["sparse"] * (n - 1):
        raise Refused("Use one dense first layer and sparse layers after it.")
    if not isinstance(kinds, list) or len(kinds) != n or set(kinds) != {
        "full_attention", "sliding_attention"
    }:
        raise Refused("Give every Laguna layer its full or sliding attention type.")
    if type(c.get("sliding_window")) is not int or c["sliding_window"] < 1:
        raise Refused("Give Laguna a positive sliding_window.")
    j = c["num_key_value_heads"]
    if (type(j) is not int or j < 1 or not isinstance(heads, list)
            or len(heads) != n or heads[0] != c["num_attention_heads"]
            or any(type(h) is not int or h < 1 or h % j for h in heads)):
        raise Refused("Give each layer a positive multiple of the KV head count.")
    if c.get("gating_types") != ["per_head"] * n:
        raise Refused("Give each Laguna layer one gate per query head.")
    if (c.get("norm_topk_prob") is not True
            or c.get("moe_apply_router_weight_on_input") is not False):
        raise Refused("Use normalized shares on the outputs of the experts.")
    if c.get("swa_attention_sink_enabled"):
        raise Refused("Use Laguna without attention sinks.")
    m = Mixture(
        c["num_experts"], c["num_experts_per_tok"],
        c["moe_intermediate_size"], shares="sigmoid",
        gate=True, bias=True, total=c["moe_routed_scaling_factor"],
        direct=True,
    )
    return ExpertConfig, dict(
        heads_per_layer=tuple(heads), expert_layers=sparse,
        shared_layers=sparse, shared_width=c["shared_expert_intermediate_size"],
        gated_shared=(), mixture=m,
    )


def rotation(c, d):
    rp = rope_settings(c)
    if not isinstance(rp, dict) or not all(isinstance(x, dict) for x in rp.values()) or set(rp) != {"full_attention", "sliding_attention"}:
        raise Refused("Give Laguna both full and sliding rotary settings.")
    far = dict(rp["full_attention"])
    near = dict(rp["sliding_attention"])
    if (type(near.get("partial_rotary_factor")) not in (int, float)
            or far.pop("partial_rotary_factor", None) != .5
            or near.pop("partial_rotary_factor", None) != 1
            or c.get("partial_rotary_factor", .5) != .5
            or d % 16):
        raise Refused("Turn half a head in full layers and a whole head in sliding layers.")
    if far.get("rope_type") != "yarn" or near.get("rope_type") != "default":
        raise Refused("Use YaRN for full layers and default rotation for sliding layers.")
    params = {"factor", "original_max_position_embeddings", "beta_slow", "beta_fast", "attention_factor"}
    if set(far) - {"truncate"} != params | {"rope_type", "rope_theta"} or set(near) != {"rope_type", "rope_theta"}:
        raise Refused("Give both rope_theta values and the YaRN factor, attention_factor, original_max_position_embeddings, beta_fast and beta_slow.")
    for key in params:
        if key != "factor" or far[key] is not None:
            check_number(key, far[key])
    before = far["original_max_position_embeddings"]
    if int(before) != before:
        raise Refused("Give a whole number for original_max_position_embeddings.")
    far["original_max_position_embeddings"] = int(before)
    if far["beta_slow"] >= far["beta_fast"]:
        raise Refused("Use beta_slow below beta_fast.")
    longest = c["max_position_embeddings"]
    far_base, near_base = far.pop("rope_theta"), near.pop("rope_theta")
    for base in (far_base, near_base):
        check_number("rope_theta", base)
        if base <= 1:
            raise Refused("Give both rotations a rope_theta above one.")
    full = read_rotation(far, far_base, d // 2, longest)
    plain = read_rotation(near, near_base, d, longest)
    which = tuple(i for i, t in enumerate(c["layer_types"]) if t == "full_attention")
    return dict(theta=plain.base, frequencies=full.frequencies,
                frequency_layers=which, rope_gain=full.gain, turned=0), full.longest

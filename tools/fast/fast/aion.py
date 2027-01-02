"""Aion chooses a rotation by attention type, even when the cache fits inside a window."""
from .errors import Refused
from .hf_experts import boolean, integer
from .hf_rotation import check_number, olmo_rotations, rope_settings

KIND = "aion_instruct"
CODE = {"AutoConfig": "configuration_aion_instruct.AionInstructConfig",
        "AutoModel": "modeling_aion_instruct.AionInstructModel",
        "AutoModelForCausalLM": "modeling_aion_instruct.AionInstructForCausalLM"}
FULL, NEAR = "full_attention", "sliding_attention"
SIZES = dict(vocab_size=200029, hidden_size=2048, intermediate_size=8192, num_hidden_layers=28,
             num_attention_heads=24, num_key_value_heads=8, head_dim=128, max_position_embeddings=32768)


def settings(c):
    c = SIZES | dict(rms_norm_eps=1e-6, sliding_window=2048, tie_word_embeddings=True) | c
    if c["num_key_value_heads"] is None:
        c["num_key_value_heads"] = c["num_attention_heads"]
    for key in SIZES:
        integer(c, key)
    if c["head_dim"] % 2:
        raise Refused("Give an even head_dim so every number has a rotary partner.")
    eps = c["rms_norm_eps"]
    if type(eps) not in (int, float) or not 2**-126 <= eps <= 3.4028234663852886e38:
        raise Refused("Give a positive finite 32-bit number for rms_norm_eps.")
    for key in ("attention_bias", "tie_word_embeddings"):
        boolean(c, key)
    if c["num_attention_heads"] % c["num_key_value_heads"]:
        raise Refused("Give a multiple of num_key_value_heads for num_attention_heads.")
    if c.get("layer_types") is None:
        c["layer_types"] = [FULL] * c["num_hidden_layers"]
    if len(c["layer_types"]) != c["num_hidden_layers"] or any(t not in (FULL, NEAR) for t in c["layer_types"]):
        raise Refused("Give full_attention or sliding_attention for each layer in layer_types.")
    return c


def rotations(c, width):
    """Expand the shared spelling and the author's defaults before using the two-rotation reader."""
    rope = rope_settings(c)
    if not rope:
        rope = {FULL: dict(rope_type="yarn", factor=16., original_max_position_embeddings=2048)}
    if not rope.keys() & {FULL, NEAR}:
        rope = dict.fromkeys((FULL, NEAR), rope)
    if extra := rope.keys() - {FULL, NEAR}:
        raise Refused(f"Check {min(extra)} in rope_parameters against the two attention types.")
    groups = {}
    for kind in sorted(set(c["layer_types"])):
        group = rope.get(kind, {})
        if not isinstance(group, dict):
            raise Refused(f"Give an object for {kind} in rope_parameters.")
        if kind == NEAR and group.get("rope_type", "default") != "default":
            raise Refused("Use default rotation for sliding_attention.")
        if "llama_4_scaling_beta" in group:
            raise Refused("Use Aion rotation without llama_4_scaling_beta.")
        if "rope_theta" not in group:
            group = dict(group, rope_theta=c.get("rope_theta", 32000.))
        check_number("rope_theta", group["rope_theta"])
        groups[kind] = group
    full = tuple(i for i, kind in enumerate(c["layer_types"]) if kind == FULL)
    return olmo_rotations(dict(c, rope_parameters=groups, rope_theta=None, rope_scaling=None), full, width)

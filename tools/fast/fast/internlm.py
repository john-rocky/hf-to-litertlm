"""InternLM2 joins the projections by key head. InternLM3 gives Q, K and V their own bias switch."""
from .errors import Refused
from .hf_experts import boolean, integer
from .hf_rotation import LARGEST, SMALLEST

KINDS = "internlm2", "internlm3"
CODE = {
    "internlm2": dict(AutoConfig="configuration_internlm2.InternLM2Config",
                      AutoModel="modeling_internlm2.InternLM2ForCausalLM",
                      AutoModelForCausalLM="modeling_internlm2.InternLM2ForCausalLM",
                      AutoModelForSequenceClassification="modeling_internlm2.InternLM2ForSequenceClassification"),
    "internlm3": dict(AutoConfig="configuration_internlm3.InternLM3Config",
                      AutoModel="modeling_internlm3.InternLM3Model",
                      AutoModelForCausalLM="modeling_internlm3.InternLM3ForCausalLM"),
}


def defaults(c):
    c = dict(rms_norm_eps=1e-6, max_position_embeddings=2048) | c
    if c["model_type"] == "internlm3":
        # An explicit null means one key per query.
        c.setdefault("num_key_value_heads", 32)
        if c.get("head_dim") is None:
            c["head_dim"] = integer(c, "hidden_size") // integer(c, "num_attention_heads")
    return c


def validate(c, known):
    second = c["model_type"] == "internlm2"
    if extra := c.keys() - known:
        raise Refused(f"Check the unsupported InternLM setting {min(extra)} in config.json.")
    for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size", "vocab_size",
                "max_position_embeddings"):
        integer(c, key)
    if c.get("num_key_value_heads") is not None and c["num_attention_heads"] % integer(c, "num_key_value_heads"):
        raise Refused("Give a multiple of num_key_value_heads for num_attention_heads.")
    if c.get("head_dim") is not None:
        d = integer(c, "head_dim")
        if second and d * c["num_attention_heads"] != c["hidden_size"]:
            raise Refused("InternLM2 needs head_dim equal to hidden_size divided by num_attention_heads.")
    else:
        d = c["hidden_size"] // c["num_attention_heads"]
    if d % 2:
        raise Refused("Give an even head_dim for the rotary positions.")
    eps = c.get("rms_norm_eps")
    if type(eps) not in (int, float) or not SMALLEST <= eps <= LARGEST:
        raise Refused("Give a positive finite 32-bit number for rms_norm_eps.")
    for key in ("rope_scaling", "rope_parameters"):
        rope = c.get(key)
        if rope is not None and rope.get("rope_type", rope.get("type")) != "dynamic":
            raise Refused("Use dynamic rotation or leave it out for InternLM.")
    for key in ("bias", "tie_word_embeddings", "qkv_bias", "attention_bias", "mlp_bias", "lm_head_bias",
                "use_sliding_window", "is_encoder_decoder", "rope_interleaved", "use_mrope"):
        if key in c:
            boolean(c, key)
    if second and "pretraining_tp" in c and integer(c, "pretraining_tp") != 1:
        raise Refused("Use pretraining_tp of 1 for InternLM2 so that attention includes its biases.")
    for key in ("sliding_window", "max_window_layers", "layer_types", "cross_attention_hidden_size"):
        if c.get(key) is not None:
            raise Refused(f"Use InternLM without {key}.")
    if c.get("use_sliding_window"):
        raise Refused("Turn off use_sliding_window for InternLM.")


def biases(c):
    second = c["model_type"] == "internlm2"
    bias = c.get("bias", second)
    return dict(qkv_bias=bias if second else c.get("qkv_bias", False), o_bias=bias, mlp_bias=bias and not second)

"""Shape checks shared by Hub header inspection and the CPU merge. No torch imports."""

import math
import re

# Tinker Cookbook, tinker_cookbook/weights/_merge.py at 203f9b6:
# merge_lora_matrices, expand_expert_lora_tensors and apply_merge_op.
TINKER_SOURCE = "https://github.com/thinking-machines-lab/tinker-cookbook/blob/203f9b627df3fd16d1e5cbc3fb141eab129eb7fe/tinker_cookbook/weights/_merge.py"
ATTENTION = {
    "wq_du": "q_proj.linear",
    "wk_dv": "k_proj.linear",
    "wv_dv": "v_proj.linear",
    "wo_ud": "o_proj.linear",
    "wr_du": "relative_position_bias.linear",
    "gate_attn": "o_proj.gate_proj",
}
LAYER = re.compile(r"language_model\.layers\.(\d+)\.(attn|mlp\.experts)\.(\w+)")


def pairs(weights):
    modules = {}
    for key, tensor in weights.items():
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", key)
        if not match:
            raise ValueError(f"unused adapter tensor: {key}")
        modules.setdefault(match[1], {})[match[2]] = tensor
    if not modules or any(set(pair) != {"A", "B"} for pair in modules.values()):
        raise ValueError("expected complete LoRA A/B pairs")
    return modules


def broadcast_scale(config):
    if (
        config.get("target_modules") != "all-linear"
        or any(
            config.get(k)
            for k in (
                "use_dora",
                "use_rslora",
                "rank_pattern",
                "alpha_pattern",
                "fan_in_fan_out",
                "use_qalora",
                "alora_invocation_tokens",
                "layer_replication",
                "lora_bias",
                "modules_to_save",
                "target_parameters",
                "trainable_token_indices",
            )
        )
        or config.get("bias", "none") != "none"
    ):
        raise ValueError("broadcast expert adapters require standard all-linear scaling")
    return config["lora_alpha"] / config["r"]


def check_pair(name, a, b, rank, target):
    """A is [rank, in], B is [out, rank]. Each may carry its own expert axis."""

    def leading(shape):
        return len(shape) == 2 or (len(target) == len(shape) == 3 and shape[0] in (1, target[0]))

    if not (
        leading(a)
        and leading(b)
        and tuple(a[-2:]) == (rank, target[-1])
        and tuple(b[-2:]) == (target[-2], rank)
    ):
        raise ValueError(f"incompatible LoRA shapes for {name}: {a}, {b}, {target}")


def broadcast_target(name, text, b):
    hidden = text["hidden_size"]
    if name == "language_model.lm_head":
        padded = text["vocab_size"]
        return (padded if b[0] == padded else text.get("unpadded_vocab_size", padded), hidden)
    match = LAYER.fullmatch(name)
    if not match or int(match[1]) >= text["num_hidden_layers"]:
        raise ValueError(f"unknown LoRA target {name}")
    i, suffix = int(match[1]), match[3]
    if match[2] == "mlp.experts" and suffix in ("w1", "w2", "w3"):
        width = text.get("moe_intermediate_size") or text["intermediate_size"]
        dims = (hidden, width) if suffix == "w2" else (width, hidden)
        return (text["n_routed_experts"], *dims)
    if match[2] != "attn" or suffix not in ATTENTION:
        raise ValueError(f"unknown LoRA target {name}")
    types = text.get("layer_types")
    sliding = types[i] == "hybrid_sliding" if types else i in text.get("local_layer_ids", ())

    def size(key):
        return text.get("swa_" + key, text[key]) if sliding else text[key]

    heads = size("num_attention_heads")
    width = heads * size("head_dim")
    if suffix == "wo_ud":
        return (hidden, width)
    if suffix in ("wk_dv", "wv_dv"):
        width = size("num_key_value_heads") * size("head_dim")
    if suffix == "wr_du":
        width = heads * text["d_rel"]
    return (width, hidden)


def native_target(name, text):
    """Resolve the projections shared with the original checkpoint layout."""
    if name == "base_model.model.lm_head":
        return (text.get("unpadded_vocab_size", text["vocab_size"]), text["hidden_size"])
    match = re.fullmatch(r"base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.(.+)", name)
    if match:
        for original, native in ATTENTION.items():
            if native == match[2]:
                return broadcast_target(f"language_model.layers.{match[1]}.attn.{original}", text, None)
    # Other native linear targets are resolved by PEFT when binding.
    return None


def validate_header(tensors, config, text):
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha):
        raise ValueError("expected positive integer LoRA rank and finite lora_alpha")
    modules = pairs(tensors)
    broadcast = all(name.startswith("language_model.") for name in modules)
    if broadcast:
        broadcast_scale(config)
    for name, pair in modules.items():
        for tensor in pair.values():
            if tensor.dtype not in ("BF16", "F16", "F32") or len(tensor.shape) < 2 or min(tensor.shape) < 1:
                raise ValueError(f"invalid adapter tensor for {name}")
        a, b = pair["A"].shape, pair["B"].shape
        if broadcast:
            check_pair(name, a, b, rank, broadcast_target(name, text, b))
        else:
            if not name.startswith("base_model.model.") or len(a) != 2 or len(b) != 2:
                raise ValueError(f"unsupported PEFT key or layout for {name}")
            # PEFT resolves rank_pattern by the first matching module suffix.
            target_rank = next(
                (
                    r
                    for pattern, r in (config.get("rank_pattern") or {}).items()
                    if re.fullmatch(rf"(.*\.)?({pattern})", name)
                ),
                rank,
            )
            target = native_target(name, text)
            if target:
                check_pair(name, a, b, target_rank, target)
            elif a[0] != target_rank or b[1] != target_rank:
                raise ValueError(f"incompatible rank for {name}")
    return dict(tensor_count=len(tensors), layout="Tinker" if broadcast else "PEFT")

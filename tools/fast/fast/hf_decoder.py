"""Settings that can be written on a wrapper or its text decoder."""
from . import fp8, hf_latent
from .wholes import AUDIO_DECODERS, INTERN_TEXT, INTERNVL, LLAVA, QWEN2_VL, WHOLES, intern_decoder, kind_of, minicpm_defaults
from .errors import Refused


DECODERS = {
    "internvl": INTERN_TEXT,
    "internvl_chat": (*INTERN_TEXT, "internlm2"),
    **dict.fromkeys(LLAVA, ("qwen2", "mistral", "llama")),
    **{kind: (whole.decoder,) for kind, whole in WHOLES.items() if whole.decoder},
    **{kind: (kind, kind + "_text", "qwen2") for kind in QWEN2_VL},
    "mistral3": ("llama", "mistral", "ministral3", "mistral4"),
    "qwen3_5": ("qwen3_5_text",),
    "qwen3_5_moe": ("qwen3_5_moe_text",),
    "qwen3_vl": ("qwen3_vl_text",),
    "minicpmv4_7": ("qwen3_5_text", "qwen3_5_moe_text"),
    "minicpm_ocr": ("qwen3_5_text",),
    "minicpmo": AUDIO_DECODERS,
    "lfm2_vl": ("lfm2",),
    "lfm3_vl": ("lfm3",),
}


def validate(outer, *, head_only=False):
    if not isinstance(outer, dict):
        raise Refused("Give a decoder object with a model_type.")
    inner = outer.get("text_config", outer)
    if not isinstance(inner, dict):
        raise Refused("Give a decoder object with model_type for text_config.")
    for c in (outer, inner):
        if not (head_only and "model_type" not in c) and not isinstance(c.get("model_type"), str):
            raise Refused("Give a string for model_type in config.json and any text_config.")
    if inner is not outer and not head_only:
        wrapper, kind = outer["model_type"], inner["model_type"]
        if kind not in DECODERS.get(kind_of(outer), ()):
            raise Refused(f"The model_type {wrapper} cannot use {kind} as its text_config decoder.")
    if inner is not outer and inner.get("model_type") in hf_latent.CLASSES:
        expected = [hf_latent.CLASSES[inner["model_type"]]]
        if inner.get("architectures", expected) != expected:
            raise Refused("Check architectures in text_config.")
    if "num_hidden_layers" in inner and inner["num_hidden_layers"] is None:
        raise Refused("Give a positive integer for num_hidden_layers.")
    for c in (outer, inner):
        if c.get("auto_map") is not None and not isinstance(c["auto_map"], dict):
            raise Refused("Give an object for auto_map.")
        if c.get("tie_word_embeddings") is not None and type(c["tie_word_embeddings"]) is not bool:
            raise Refused("Use true or false for tie_word_embeddings.")
    types = inner.get("layer_types")
    if types is not None and (not isinstance(types, list) or not all(isinstance(x, str) for x in types)):
        raise Refused("Give layer_types as a list of names.")
    for key in ("rope_parameters", "rope_scaling"):
        if inner.get(key) is not None and not isinstance(inner[key], dict):
            raise Refused(f"Give an object or null for {key}.")


def unpack(outer, *, head_only=False):
    if isinstance(outer, dict) and outer.get("model_type") == "paddleocr_vl" and outer.get("text_config") is None:
        outer = {k: v for k, v in outer.items() if k != "text_config"}
    if isinstance(outer, dict) and outer.get("model_type") in INTERNVL:
        outer = intern_decoder(outer)
    if isinstance(outer, dict) and outer.get("model_type") == "kimi_vl":
        text = outer.get("text_config")
        if not isinstance(text, dict):
            raise Refused("Give Kimi-VL a decoder in text_config.")
        outer = dict(outer, text_config={"model_type": "deepseek_v3"} | text)
    outer = minicpm_defaults(outer)
    validate(outer, head_only=head_only)
    hf_latent.supported(outer)
    c = hf_latent.unwrapped(outer)
    if fp8.policy(c) is not None:
        raise Refused("The weights are already rounded with an unsupported quantization_config "
                      "(check quant_method, fmt, activation_scheme and weight_block_size).")
    return c


def ties(outer, inner):
    key = "tie_word_embeddings"
    if outer.get(key) is not None:
        # Qwen3-VL-MoE saves the text class default even when the wrapper has a separate head.
        if outer.get("model_type") != "qwen3_vl_moe" and inner.get(key) is not None and outer[key] != inner[key]:
            raise Refused("config.json says both true and false for tie_word_embeddings.")
        inner[key] = outer[key]
    return inner


def expert_counts(c):
    count = c["n_routed_experts"]
    key = "num_local_experts" if c["model_type"] == "minimax_m2" else "n_routed_experts"
    if count % 4:
        raise Refused(f"Give a multiple of four for {key}.")
    if c["num_experts_per_tok"] > count:
        raise Refused(f"Give num_experts_per_tok no greater than {key}.")

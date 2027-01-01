"""DSpark with a window in every layer and a learned sink, as NVIDIA publishes it for Nemotron 3.5 Lightning.

Each row of the block sees the rows in front of it and the last tokens of the text. A learned score for each head takes
part in the softmax and adds nothing to the result. The first row holds the last token of the reply and gives no draft.
"""
from .draft_settings import check


def recognized(s):
    return s.get("architectures") == ["Qwen3DSparkModel"] and s.get("model_type") == "qwen3" and s.get("attention_sink_bias") is True


def settings(s):
    """Take out the words of this format. `sinks` stands for all of them."""
    s = s.copy()
    del s["attention_sink_bias"]
    for key in ("use_swa", "causal"):
        check(s.pop(key, None) is True, key, "must be true beside attention_sink_bias")
    for key, wanted in (("dflash_query_causal", True), ("dspark_bonus_anchor", True), ("train_embed_tokens", False), ("dspark_fixup_head_type", "markov")):
        value = s.pop(key, None)
        check(value is None or value == wanted and type(value) is type(wanted), key, f"must be {wanted}")
    kinds, taps = s.get("layer_types"), s.get("target_layer_ids")
    check(isinstance(kinds, list) and kinds and set(kinds) == {"sliding_attention"}, "layer_types", "must give every layer a window beside attention_sink_bias")
    check(isinstance(taps, list) and taps and all(type(i) is int for i in taps), "target_layer_ids", "needs a nonempty list of layer numbers")
    check(s.get("sample_from_anchor") is False, "sample_from_anchor", "must be false beside attention_sink_bias")
    for alias, wanted in (("swa_window_size", s.get("sliding_window")), ("dspark_markov_rank", s.get("markov_rank")), ("pard_token", s.get("mask_token_id")),
                          ("num_aux_layers", len(taps)), ("eagle_aux_hidden_state_layer_ids", [i + 1 for i in taps])):
        value = s.pop(alias, None)
        check(value is None or value == wanted, alias, f"disagrees with the other settings, which give {wanted}")
    q = s.pop("quantization_config", None)
    check(q is None or isinstance(q, dict) and q.get("quant_method") == "modelopt" and q.get("quant_algo") == "W4A16_NVFP4" and q.get("group_size") == 16
          and q.get("kv_cache_quant_algo") is None, "quantization_config", "must be ModelOpt's W4A16_NVFP4 in groups of 16")
    return s | dict(sinks=True)

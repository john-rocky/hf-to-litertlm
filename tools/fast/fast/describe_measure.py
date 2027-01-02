"""Infer each decoder with its registry entry hidden, then compare the result with that entry."""
import argparse
import json
from pathlib import Path

from . import hf_config as hf
from . import read_hf, hf_decoder
from .describe_fit import registry

FULL, NEAR = "full_attention", "sliding_attention"
SCALE = dict(attention_multiplier=0.15, embedding_multiplier=3., residual_multiplier=0.45, logits_scaling=2.)
DELTA = dict(linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128, linear_value_head_dim=32,
             linear_conv_kernel_dim=4, layer_types=["linear_attention", FULL], partial_rotary_factor=0.25)
SHORT = dict(norm_eps=1e-5, conv_bias=False, tie_word_embeddings=True)
EXAMPLES = {
    "mistral": dict(sliding_window=64),
    "ministral": dict(sliding_window=64, layer_types=[FULL, NEAR]),
    "ministral3": dict(rope_parameters=dict(rope_type="yarn", rope_theta=10000., factor=2.,
                                             original_max_position_embeddings=96, llama_4_scaling_beta=0.1)),
    "qwen3": dict(use_sliding_window=True, sliding_window=64, max_window_layers=1, layer_types=[FULL, NEAR]),
    "muse_glimmer_text": dict(hidden_activation="silu", attention_bias=False, post_norm_eps=1e-8,
                              qk_scale_factor=3.87, output_multiplier=.19611613513818404, final_logit_softcapping=20.,
                              sliding_window=64, layer_types=[NEAR, FULL], layer_rope_theta=[500000., 0],
                              rope_parameters=dict(rope_type="default", rope_theta=500000.)),
    "granite": SCALE,
    "granite_docling_text": SCALE,
    "paddleocr_vl_text": dict(use_bias=False, rope_scaling=dict(rope_type="default", mrope_section=[4, 6, 6])),
    "nemotron_h": dict(hybrid_override_pattern="M-*-", num_hidden_layers=4, mamba_num_heads=4,
                       mamba_head_dim=32, ssm_state_size=32, n_groups=2, layer_norm_epsilon=1e-5),
    "granitemoehybrid": dict(**SCALE, layer_types=[FULL, FULL], num_local_experts=0, shared_intermediate_size=192,
                             position_embedding_type="rope", normalization_function="rmsnorm"),
    "olmo3": dict(sliding_window=64, layer_types=[NEAR, FULL]),
    "smollm3": dict(tie_word_embeddings=True, no_rope_layers=[1, 0]),
    "phi3": dict(partial_rotary_factor=0.5),
    "hunyuan_v1_dense": dict(use_qk_norm=True, use_rotary_pos_emb=True, norm_type="rms"),
    "lfm2": dict(**SHORT, conv_L_cache=3, layer_types=["conv", FULL], block_auto_adjust_ff_dim=False),
    "lfm3": dict(**SHORT, conv_L_cache=7, layer_types=["conv", FULL, NEAR], use_sandwich_norm=True,
                 use_attention_gate=True, sliding_window=64, rope_parameters={
                     FULL: dict(rope_type="proportional", rope_theta=1e6, partial_rotary_factor=0.5),
                     NEAR: dict(rope_type="default", rope_theta=10000.)}),
    "qwen3_5_text": DELTA,
    "qwen3_5_moe_text": dict(**DELTA, shared_expert_intermediate_size=192, moe_intermediate_size=64,
                            num_experts=4, num_experts_per_tok=2),
    "minicpm5_moe": dict(n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
                         first_k_dense_replace=1, routed_scaling_factor=2.5, n_group=1, topk_group=1),
}


def example(kind):
    settings = dict(model_type=kind, num_hidden_layers=2, hidden_size=128, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=32, intermediate_size=192, vocab_size=97,
                    max_position_embeddings=192, rms_norm_eps=1e-6, rope_theta=10000.,
                    tie_word_embeddings=False, pad_token_id=0, hidden_act="silu")
    settings.update(EXAMPLES.get(kind, {}))
    if "layer_types" in settings:
        settings["num_hidden_layers"] = len(settings["layer_types"])
    if "norm_eps" in settings:
        del settings["rms_norm_eps"]
    if "rope_parameters" in settings:
        del settings["rope_theta"]
    return settings


def signature(c):
    """Compare the arithmetic and all weight slices on the common supported context."""
    t = hf.TYPES[c["model_type"]]
    decoder = hf.to_config(hf.settled(c), 64)
    factors = hf.factors(c)
    shapes = read_hf.shapes(decoder)
    places = {}
    for role, shape in shapes.items():
        name, offset, whole, run = read_hf.place(role, shapes, t, fused=True, head_dim=decoder.head_dim)
        name = name.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
        part = role.rpartition(".")[2]
        places[role] = (name, shape, offset, whole, run, factors.get(part, 1.), part in t.less_one)
    return decoder, places


def audit(report, entry):
    """Distinguish a changed tensor name from a changed calculation."""
    c, kind = report["reader_settings"], report["model_type"]
    try:
        expected, places = signature(c)
        with registry(kind, entry):
            candidate, found = signature(c)
        report["different_names"] = {k: [v[0], found[k][0]] for k, v in places.items() if k in found and v[0] != found[k][0]}
        if expected != candidate or places.keys() != found.keys() or any(v[1:] != found[k][1:] for k, v in places.items()):
            report.update(status="wrong", reason="The held-out entry gives different arithmetic or slices.")
        elif report["different_names"]:
            report["status"] = "found with a question"
    except Exception as error:
        report.update(status="found with a question", audit_error=str(error))


def cases(folder=None):
    """Use supplied settings for custom decoders and small examples for the library types."""
    inputs = {kind: example(kind) for kind in hf.DECODERS}
    for kind, wrapper in hf.WHOLES.items():
        decoder = hf_decoder.DECODERS[kind][0]
        vision = dict(out_hidden_size=128, depth=3, patch_size=8)
        if kind == "muse_glimmer":
            vision = dict(model_type="muse_glimmer_vision", hidden_size=128, num_hidden_layers=3, patch_size=8)
        inputs[kind] = dict(model_type=kind, text_config=example(decoder), vision_config=vision)
    if folder is None:
        return inputs
    for path in sorted(folder.glob("*/config.json")):
        c = json.loads(path.read_text())
        if c.get("model_type") in inputs:
            inputs[c["model_type"]] = c
    return inputs


def main():
    from .describe import describe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="?", type=Path, help="override built-in examples with */config.json from this folder")
    for kind, settings in cases(parser.parse_args().models).items():
        result = describe(settings, audit if kind in hf.DECODERS else None)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

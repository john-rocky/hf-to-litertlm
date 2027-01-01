"""Small original with two complete blocks in the loop and one on either side."""
import json

import numpy as np

from fast.hf_config import to_config
from fast.inkling_weights import layout
from fast.quantize import to_bfloat16
from test_original import write_original



def settings():
    return dict(model_type="inkling2_loop", architectures=["Inkling2LoopForConditionalGeneration"], eos_token_id=2,
                text_config=dict(model_type="inkling2_loop_text", model_max_length=512, hidden_size=64,
                                 num_hidden_layers=8, vocab_size=128, unpadded_vocab_size=124,
                                 num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                 swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
                                 d_rel=8, rel_extent=6, q_bias=False, o_bias=False, log_scaling_n_floor=3,
                                 log_scaling_alpha=.1, rms_norm_eps=1e-6, use_value_norm_no_gamma=True,
                                 qk_l2_clip_threshold=1.1, rel_l2_clip_threshold=.7,
                                 local_layer_ids=[0, 2, 4, 6], sconv_kernel_size=4, final_logit_softcapping=3.,
                                 sliding_window_size=5, n_layers_per_attn_res_block=2, attn_res_normalize_values=True,
                                 n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=0, intermediate_size=64,
                                 mlp_gate_softcap=1., mlp_up_softcap=1.5, route_scale=2., use_gate_bias=True,
                                 loop_config=dict(core_start=2, core_end=6, num_passes=3, gate_rank=32, is_varloop=False)))


def checkpoint(folder, seed=942, *, separated=False):
    outer = settings()
    c = to_config(outer)
    small, matrices = layout(c)
    rng = np.random.default_rng(seed)
    arrays = {}
    for key, (name, shape) in (small | matrices).items():
        gain = key.endswith(("norm", "_scale"))
        std = .14 if key in small else .06
        arrays[name] = rng.normal(float(gain), std, shape).astype("<f4")
    for i in range(c.layers):
        for name, shape in (("w13", (2*c.ffn, c.hidden)), ("w2", (c.hidden, c.ffn))):
            arrays[f"layers.{i}.mlp.experts.{name}_weight"] = rng.normal(0, .068, (4, *shape)).astype("<f4")
    if separated:
        # A tiny change in a router score can replace a whole expert on a CPU.
        # Separate the choices, keep the shares variable and make a stop unlikely.
        for i in range(c.layers):
            arrays[f"layers.{i}.mlp.gate.bias"][:] = np.roll([.6, .4, -.4, -.6], i)
            # Use the checkpoint's BF16 router values in the CPU fixture.
            name = f"layers.{i}.mlp.gate.weight"
            arrays[name] = to_bfloat16(.5 * arrays[name])
        arrays["unembed.weight"][:3] *= .1
    write_original(folder, "llama", {"model.llm." + k: v for k, v in arrays.items()})
    (folder / "config.json").write_text(json.dumps(outer))
    return arrays


def quantized_checkpoint(folder):
    """Like the published experts. Alternate whole layers of NVFP4 and MXFP8."""
    arrays = checkpoint(folder)
    rng = np.random.default_rng(108)
    header, data = {}, bytearray()

    def store(name, kind, value):
        start = len(data)
        data.extend(value.tobytes())
        header["model.llm." + name] = dict(dtype=kind, shape=value.shape, data_offsets=[start, len(data)])

    for name, value in arrays.items():
        if ".experts." not in name:
            store(name, "F32", value)
            continue
        experts, rows, width = value.shape
        if int(name.split(".")[1]) % 2:
            codes = rng.integers(0, 0x40, value.shape, "u1") | (rng.integers(0, 2, value.shape, "u1") << 7)
            store(name, "F8_E4M3", codes)
            store(name + "_scale", "U8", rng.integers(122, 125, (experts, rows, width//32), "u1"))
        else:
            store(name, "U8", rng.integers(0, 256, (experts, rows, width//2), "u1"))
            store(name + "_scale", "F8_E4M3", rng.integers(0x28, 0x39, (experts, rows, width//16), "u1"))
            store(name + "_amax", "F32", np.arange(2, 2+experts, dtype="<f4"))
            store(name + "_outer_scale_denominator", "F32", np.array([120], "<f4"))
    text = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + data)
    outer = settings() | {"quantization_config": dict(quant_method="modelopt", quant_algo="NVFP4")}
    (folder / "config.json").write_text(json.dumps(outer))

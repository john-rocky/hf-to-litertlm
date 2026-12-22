"""Export the two GPU composites that build.py copies into the graph.

odml.qkv_norm_rope (qkv.tflite) splits the output of one fully connected operator into query, key and value, normalizes
query and key, multiplies them by a weight and applies the rotary position embedding. MiniCPM5 has no such norm, so the norm
is set to cancel. The weight of the key is w = 36,928 and epsilon is w squared: x * w / sqrt(w * w + mean(x * x)) is x to 4e-7
while mean(x * x) stays below 1000. The weight of the query is 3,264, which is w / sqrt(128), because it also carries the
attention scale 1 / sqrt(128). export_qkv prints the largest relative difference from the same step in float64 without a norm,
about 4e-5. That number covers the whole step, not the norm alone.

odml.swiglu (swiglu/model.tflite) comes from a two-layer Llama with the shapes of MiniCPM5-2B. Only this operator is
used, so the model has random weights and a smaller vocabulary. The exporter numbers tensors over the whole model and
all signatures. 48 and 64 are exported only so that the tensor names match the published graph.
"""
import sys
from contextlib import contextmanager
from pathlib import Path

import litert_torch
import torch
from litert_torch.generative.export_hf import model_ext
from litert_torch.generative.export_hf.core import attention, fused_linear
from litert_torch.generative.export_hf.experimental.composites.qkv_norm_rope import apply_qkv_norm_rope
from litert_torch.generative.export_hf.experimental.composites.rope import apply_rope_composite
from litert_torch.generative.export_hf.export import export
from litert_torch.generative.export_hf.model_ext.patches import resolve_cache
from litert_torch.generative.export_hf.model_ext.qwen3.patch import FusedQwen3MLP
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

LENGTHS = [48, 64, 128, 1024]
Q_WEIGHT, K_WEIGHT = 3264., 36928.


class One(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("q_weight", torch.full((128,), Q_WEIGHT))
        self.register_buffer("k_weight", torch.full((128,), K_WEIGHT))

    def forward(self, qkv, position):
        return apply_qkv_norm_rope(qkv, position, self.q_weight, self.k_weight, 16, 2, 128, base=5_000_000.,
                                   eps=K_WEIGHT*K_WEIGHT)


def without_norm(qkv, position):
    """The same step in float64: split, rotate and scale the query."""
    n = qkv.shape[1]
    q, k, v = [x.reshape(1, n, -1, 128).transpose(1, 2).double() for x in qkv.split([2048, 256, 256], -1)]
    angle = position[0, :, None].double() / 5e6**(torch.arange(64).double()/64)
    c, s = angle.cos(), angle.sin()

    def turn(x):
        a, b = x.split(64, -1)
        return torch.cat([a*c-b*s, b*c+a*s], -1)
    return turn(q)*128**-.5, turn(k), v


def export_qkv():
    assert abs(Q_WEIGHT/K_WEIGHT*128**.5 - 1) < 2e-6
    model = One().eval()
    torch.manual_seed(0)
    x, position = torch.randn(1, 1024, 2560)*8, torch.arange(1024, dtype=torch.int32)[None]
    for got, want in zip(model(x, position), without_norm(x, position), strict=True):
        error = float((got.double()-want).abs().max()/want.abs().max())
        print("largest relative difference from the step without a norm", error)
        assert error < 1e-4

    def args(n):
        return torch.zeros(1, n, 2560), torch.zeros(1, n, dtype=torch.int32)
    conv = litert_torch.signature("decode", model, sample_args=args(1))
    for n in LENGTHS:
        conv = conv.signature(f"prefill_{n}", model, sample_args=args(n))
    conv.convert().export("qkv.tflite")


class FusedAttention(torch.nn.Module):
    def __init__(self, src):
        super().__init__()
        self.config, self.layer_idx, self.head_dim = src.config, src.layer_idx, src.head_dim
        self.num_key_value_groups, self.scaling, self.is_causal = src.num_key_value_groups, src.scaling, True
        self.base = float(src.config.rope_parameters["rope_theta"])
        self.qkv_proj = fused_linear.fuse_linear_modules(
            dict(q_proj=src.q_proj, k_proj=src.k_proj, v_proj=src.v_proj),
            fused_name="qkv_proj", disable_flags=fused_linear.FUSE_QKV_FLAGS)
        self.o_proj = src.o_proj

    def forward(self, hidden_states, position_ids, attention_mask, past_key_values=None,
                position_embeddings=None, **kwargs):
        past_key_values = resolve_cache(past_key_values, kwargs)
        nq, nk = self.config.num_attention_heads, self.config.num_key_value_heads
        heads = self.qkv_proj(hidden_states).reshape(*hidden_states.shape[:-1], nq + 2*nk, self.head_dim)
        q, k, v = heads.split([nq, nk, nk], dim=2)
        q = apply_rope_composite(q.transpose(1, 2), position_ids, base=self.base, head_dim=self.head_dim)
        k = apply_rope_composite(k.transpose(1, 2), position_ids, base=self.base, head_dim=self.head_dim)
        k, v = past_key_values.update(k, v.transpose(1, 2), self.layer_idx)
        out, _ = attention.transposed_attention(self, q, k, v, attention_mask, scaling=self.scaling, **kwargs)
        return self.o_proj(out.reshape_as(hidden_states)), None


class FusedLlama(model_ext.ModelExtension):
    model_types = ("llama",)
    is_causal_text_model = True

    @contextmanager
    def patch_model(self, model, export_config):
        originals = [(layer, layer.self_attn, layer.mlp) for layer in model.model.layers]
        try:
            for layer, attn, mlp in originals:
                layer.self_attn, layer.mlp = FusedAttention(attn), FusedQwen3MLP(mlp, use_swiglu_composite=True)
            yield
        finally:
            for layer, attn, mlp in originals:
                layer.self_attn, layer.mlp = attn, mlp


def export_swiglu():
    config = AutoConfig.from_pretrained("model")
    # lm_head must stay above RESOURCE_CONSTANT_NUMEL_THRESHOLD, as it is in the full model.
    config.num_hidden_layers, config.vocab_size = 2, 16384
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    for name, p in model.named_parameters():
        # New norms are all ones, and the exporter turns uniform tensors into splats (inline_consts.py, line 197).
        if "norm" in name:
            torch.nn.init.normal_(p)
    model.save_pretrained("two_layers")
    AutoTokenizer.from_pretrained("model").save_pretrained("two_layers")
    export(model=str(Path("two_layers").resolve()), output_dir=str(Path("swiglu").resolve()),
           target="cpu_gpu", prefill_lengths=LENGTHS, cache_length=4096,
           quantization_recipe="none", model_dtype="float32", use_v2=False,
           externalize_embedder=True, externalize_weights=False,
           prefill_logits=True, apply_gpu_composites=True,
           use_qkv_norm_rope_composite=False, fuse_qkv=True, fuse_gate_up=True,
           use_rope_composite=True, use_swiglu_composite=True,
           model_extension=FusedLlama, trust_remote_code=False,
           experimental_lightweight_conversion=True,
           use_jinja_template=False, bundle_litert_lm=False, keep_temporary_files=True)


if __name__ == "__main__":
    {"qkv": export_qkv, "swiglu": export_swiglu}[sys.argv[1]]()

"""Export the Granite attention and feed-forward layers."""
from contextlib import contextmanager

import torch
import mkl_warm  # noqa: F401  before any other torch call
from litert_torch.generative.export_hf import model_ext
from litert_torch.generative.export_hf.core import attention, fused_linear
from litert_torch.generative.export_hf.experimental.composites.qkv_norm_rope import apply_qkv_norm_rope
from litert_torch.generative.export_hf.experimental.composites.rope import apply_rope_composite
from litert_torch.generative.export_hf.model_ext.qwen3.patch import FusedQwen3MLP


class GraniteProjection(torch.nn.Module):
    def __init__(self, src):
        super().__init__()
        self.config = c = src.config
        self.layer_idx = src.layer_idx
        self.head_dim = src.head_dim
        self.num_key_value_groups = src.num_key_value_groups
        self.is_causal = True
        self.scaling = c.attention_multiplier
        self.base = float(c.rope_parameters["rope_theta"])
        self.o_proj = src.o_proj
        self.qkv_proj = fused_linear.fuse_linear_modules(
            dict(q_proj=src.q_proj, k_proj=src.k_proj, v_proj=src.v_proj),
            fused_name="qkv_proj", disable_flags=fused_linear.FUSE_QKV_FLAGS)

    def forward(self, hidden_states, position_ids, attention_mask, past_key_values,
                position_embeddings=None, **kwargs):
        q, k, v = self.rotate(self.qkv_proj(hidden_states), position_ids)
        k, v = past_key_values.update(k, v, self.layer_idx)
        out, _ = attention.transposed_attention(
            self, q, k, v, attention_mask, scaling=self.scaling, **kwargs)
        return self.o_proj(out.reshape_as(hidden_states)), None


class GraniteRopeAttention(GraniteProjection):
    def rotate(self, qkv, position_ids):
        # The rotary composite transposes the head and token dimensions.
        # It pairs the two halves of each head, just like Granite.
        nq, nk = self.config.num_attention_heads, self.config.num_key_value_heads
        heads = qkv.reshape(*qkv.shape[:-1], nq + 2 * nk, self.head_dim)
        q, k, v = heads.split([nq, nk, nk], dim=2)
        q = apply_rope_composite(q.transpose(1, 2), position_ids, base=self.base, head_dim=self.head_dim)
        k = apply_rope_composite(k.transpose(1, 2), position_ids, base=self.base, head_dim=self.head_dim)
        return q, k, v.transpose(1, 2)


class GraniteFusedAttention(GraniteProjection):
    def __init__(self, src):
        super().__init__(src)
        self.register_buffer("q_gain", src.q_proj.weight.new_ones(self.head_dim))
        self.register_buffer("k_gain", src.k_proj.weight.new_ones(self.head_dim))

    def rotate(self, qkv, position_ids):
        nq, nk = self.config.num_attention_heads, self.config.num_key_value_heads
        eps = self.config.rms_norm_eps
        q, k, v = apply_qkv_norm_rope(
            qkv, position_ids, self.q_gain, self.k_gain, num_heads=nq, num_kv_heads=nk,
            head_dim=self.head_dim, base=self.base, eps=eps)

        # Granite has no Q/K norm. The composite always divides by the head
        # RMS. A scalar per head commutes with RoPE, so undo the division
        # before caching K and before scaling Q. V bypasses normalization.
        qk = qkv[..., :(nq + nk) * self.head_dim].reshape(
            *qkv.shape[:-1], nq + nk, self.head_dim)
        rms = (qk.square().mean(-1, keepdim=True) + eps).sqrt().transpose(1, 2)
        qr, kr = rms.split([nq, nk], dim=1)
        return q * qr, k * kr, v


class GraniteExtension(model_ext.ModelExtension):
    model_types = ("granite",)
    is_causal_text_model = True

    @contextmanager
    def patch_model(self, model, export_config):
        c = model.config
        norm = export_config.use_qkv_norm_rope_composite
        attention_cls = GraniteFusedAttention if norm else GraniteRopeAttention
        for key in ("residual_multiplier", "embedding_multiplier", "logits_scaling"):
            if getattr(c, key, None) != 1.0:
                raise ValueError(f"Granite requires {key}=1")
        if c.hidden_act != "silu" or c.rope_parameters["rope_type"] != "default":
            raise ValueError(f"Granite requires SiLU and default RoPE")
        for key in ("fuse_qkv", "fuse_gate_up", "use_rope_composite", "use_swiglu_composite"):
            if not getattr(export_config, key):
                raise ValueError(f"Granite requires {key}")
        originals = []
        try:
            for layer in model.model.layers:
                originals.append((layer, layer.self_attn, layer.mlp))
                layer.self_attn = attention_cls(layer.self_attn)
                layer.mlp = FusedQwen3MLP(layer.mlp, use_swiglu_composite=True)
            print("Granite", "layers", len(originals), "attention scale", c.attention_multiplier,
                  "RoPE", c.rope_parameters, "restoring Q/K magnitudes" if norm else "standalone Q/K RoPE")
            yield
        finally:
            for layer, attn, mlp in originals:
                layer.self_attn, layer.mlp = attn, mlp

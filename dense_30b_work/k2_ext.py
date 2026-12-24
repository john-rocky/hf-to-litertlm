"""K2-Horizon text extension for litert-torch 0.11.1."""
from contextlib import contextmanager

import torch
import mkl_warm  # noqa: F401  before any other torch call
from litert_torch.generative.export_hf import model_ext
from litert_torch.generative.export_hf.core import attention, fused_linear
from litert_torch.generative.export_hf.experimental.composites import rope
from litert_torch.generative.export_hf.model_ext.qwen3.patch import FusedQwen3MLP
from litert_torch.generative.layers.normalization import rms_norm_with_hlfb
if __package__:
    from .rotary import RopeTable, restore_rope
else:
    from rotary import RopeTable, restore_rope


class GroupNorm(torch.nn.Module):
    def __init__(self, norm, mode):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.variance_epsilon
        self.groups = norm.n_groups
        self.composite = mode == "composite"
        self.register_buffer("unit", torch.ones(norm.hidden_size // self.groups))

    def forward(self, x):
        y = x.float().reshape(*x.shape[:-1], self.groups, -1)
        if self.composite:
            # The delegate expects a constant vector matching just the last axis.
            y = rms_norm_with_hlfb(y, self.unit, self.eps, torch.ones_like(self.unit))
        else:
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y.reshape_as(x) * self.weight).to(x.dtype)


class Attention(torch.nn.Module):
    def __init__(self, src, cfg):
        super().__init__()
        self.config = src.config
        self.layer_idx = src.layer_idx
        self.head_dim = src.head_dim
        self.num_key_value_groups = src.num_key_value_groups
        self.scaling = src.scaling
        self.is_causal = True
        self.base = float(self.config.rope_parameters["rope_theta"])
        self.o_proj = src.o_proj
        self.sizes = [m.out_features for m in (src.q_proj, src.k_proj, src.v_proj)]
        self.fused = cfg.fuse_qkv
        self.use_rope = cfg.use_rope_composite
        if self.fused:
            self.qkv_proj = fused_linear.fuse_linear_modules(
                dict(q_proj=src.q_proj, k_proj=src.k_proj, v_proj=src.v_proj),
                fused_name="qkv_proj", disable_flags=fused_linear.FUSE_QKV_FLAGS)
        else:
            self.q_proj, self.k_proj, self.v_proj = src.q_proj, src.k_proj, src.v_proj

    def forward(self, hidden_states, position_ids, attention_mask, past_key_values,
                position_embeddings, cache_position=None, **kwargs):
        x = hidden_states
        if self.fused:
            parts = self.qkv_proj(x).split(self.sizes, dim=-1)
        else:
            parts = (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        q, k, v = [t.view(*x.shape[:-1], -1, self.head_dim).transpose(1, 2) for t in parts]
        if self.use_rope:
            q, k = [rope.apply_mldrift_compatible_rope(t, position_ids, base=self.base,
                                                       head_dim=self.head_dim) for t in (q, k)]
        else:
            cos, sin = (t.unsqueeze(1) for t in position_embeddings)
            q, k = [t * cos + torch.cat((-t[..., self.head_dim // 2:], t[..., :self.head_dim // 2]), -1) * sin for t in (q, k)]
        k, v = past_key_values.update(k, v, self.layer_idx)
        out, _ = attention.transposed_attention(
            self, q, k, v, attention_mask, scaling=self.scaling, **kwargs)
        # Flatten the heads to the width of the output projection.
        return self.o_proj(out.reshape(*x.shape[:-1], -1)), None


class K2Horizon(model_ext.ModelExtension):
    model_types = ("k2_horizon",)
    is_causal_text_model = True
    extra_kwargs_keys = ("group_norm",)

    @contextmanager
    def patch_model(self, model, export_config):
        cfg = export_config
        c = model.config
        restore_rope(model)
        mode = cfg.extra_kwargs.get("group_norm", "plain")
        if mode not in ("plain", "composite"):
            raise ValueError("Expected plain or composite mode")
        if c.query_key_norm or c.attention_gate_func or cfg.use_qkv_norm_rope_composite:
            raise ValueError("K2 has no attention gate or Q/K normalization")
        changes = []
        try:
            if not cfg.use_rope_composite:  # Include positions for prefill padding.
                rot, positions = model.model.rotary_emb, cfg.cache_length + max(cfg.prefill_lengths)
                changes.append((model.model, "rotary_emb", rot))
                model.model.rotary_emb = RopeTable(rot, positions)
            for parent in list(model.modules()):
                for key, child in list(parent.named_children()):
                    name = type(child).__name__
                    if name == "K2HorizonRMSNorm":
                        new = GroupNorm(child, mode)
                    elif name == "K2HorizonMLP" and (cfg.fuse_gate_up or cfg.use_swiglu_composite):
                        new = FusedQwen3MLP(child, cfg.use_swiglu_composite)
                    elif name == "K2HorizonAttention" and (cfg.use_rope_composite or cfg.fuse_qkv):
                        new = Attention(child, cfg)
                    else:
                        continue
                    changes.append((parent, key, child))
                    setattr(parent, key, new)
            yield
        finally:
            for parent, key, child in reversed(changes):
                setattr(parent, key, child)

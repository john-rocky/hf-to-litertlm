"""Compute rotary frequencies on the CPU and make the YaRN position tables."""
import torch
import mkl_warm  # noqa: F401  before any other torch call
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def restore_rope(model):
    c, r = model.config, model.model.rotary_emb
    p = c.rope_parameters
    if c.rope_head_dim != c.head_dim:
        raise ValueError("Expected RoPE over the whole head")
    if p["rope_type"] == "default":
        if (p["rope_theta"], c.head_dim) != (1e7, 128):
            raise ValueError("Expected theta 1e7 over 128 dimensions")
        freq, r.attention_scaling = r.compute_default_rope_parameters(c, device="cpu")
        expected = torch.tensor([p["rope_theta"] ** (-i / c.head_dim) for i in range(0, c.head_dim, 2)])
        torch.testing.assert_close(freq, expected, rtol=2e-6, atol=0)
    elif p["rope_type"] == "yarn":
        if (p["rope_theta"], p["factor"], p["original_max_position_embeddings"], c.head_dim) != (1e6, 16.0, 8192, 64):
            raise ValueError("Expected 0.9B's YaRN")
        freq, r.attention_scaling = ROPE_INIT_FUNCTIONS["yarn"](c, "cpu")
        if abs(r.attention_scaling - p["attention_factor"]) > 1e-12 or freq.shape != (32,):
            raise ValueError("YaRN scaling differs from the config")
    else:
        raise ValueError(p["rope_type"])
    r.inv_freq = freq
    r.original_inv_freq = freq.clone()


class RopeTable(torch.nn.Module):
    """0.9B's YaRN cos and sin, its attention factor included, read by the whole-number position.

    The rope composite knows a base alone, and the author's module makes the position a float: with the 16-bit activations of
    a GPU, neighbouring positions above 2,048 would become one number (positions.py)."""

    def __init__(self, rot, vectors):
        super().__init__()
        cos, sin = rot(torch.zeros(1), torch.arange(vectors)[None])
        self.register_buffer("cos", cos[0].float().contiguous(), persistent=False)
        self.register_buffer("sin", sin[0].float().contiguous(), persistent=False)

    def forward(self, x, position_ids):
        return tuple(torch.nn.functional.embedding(position_ids, t) for t in (self.cos, self.sin))

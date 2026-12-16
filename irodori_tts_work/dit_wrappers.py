"""Export-only DiT wrappers that stay inside what LiteRT's GPU engine accepts.

Two substitutions relative to the plain DiT wrapper in `wrappers.py`, both value preserving:

* `rotate4` replaces the rotary stack, which was rank 5 on (B, S, H, Dh/2), by folding B = 1
  into S so the stack is rank 4.
* The cos / sin position tables are read with `F.embedding` (EMBEDDING_LOOKUP) instead of
  `table[positions]` (GATHER_ND, which the GPU engine refuses).

The upstream source and `wrappers.py` are not modified; importing this module
rebinds `wrappers.rotate` in this process only.
"""
import torch
from torch.nn import functional as F

import wrappers
from wrappers import DiTVelocity


def rotate4(x, cos, sin):
    """Rotate x (1, S, H, Dh) by cos / sin (1, S, 1, Dh/2) with every tensor at rank <= 4."""
    a, b = x[..., 0::2], x[..., 1::2]
    batch, steps, heads, half = a.shape
    assert batch == 1
    rows = batch * steps
    a, b = a.reshape(rows, heads, half), b.reshape(rows, heads, half)
    cos, sin = cos.reshape(rows, 1, half), sin.reshape(rows, 1, half)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).reshape(x.shape)


# `wrappers.half_rotate` looks `rotate` up in its module at call time.
wrappers.rotate = rotate4


class _DiT(DiTVelocity):
    def rotary_factors(self, positions):
        positions = positions.clamp(0, 1499)
        return (F.embedding(positions, self.cos)[:, :, None],
                F.embedding(positions, self.sin)[:, :, None])

    def body(self, x_t, latent_mask, time, cond):
        rotary = (*self.rotary_factors(cond.target_start[:, None] + self.offsets),
                  *self.rotary_factors(cond.prefix_positions))
        x = self.in_proj(x_t)
        for block in self.blocks:
            x = block(x, time, cond, latent_mask, rotary)
        return self.out_proj(self.out_norm(x)) * latent_mask[:, :, None]


class DiTVelocityGPU(_DiT):
    def forward(self, x_t, t, latent_mask, text, text_mask, speaker, speaker_mask, voice, voice_mask,
                style, style_mask, prefix, prefix_mask, prefix_positions, target_start, delta_t=None):
        from irodori_tts.conditions import Conditions
        from irodori_tts.layers import get_timestep_embedding
        cond = Conditions(text, text_mask, speaker, speaker_mask, voice, voice_mask, style,
                          style_mask, prefix, prefix_mask, prefix_positions, target_start)
        time = self.cond_module(get_timestep_embedding(t, self.cfg.timestep_embed_dim))[:, None]
        if self.delta_cond_module is not None:
            delta = get_timestep_embedding(delta_t, self.cfg.timestep_embed_dim)
            time = time + self.delta_cond_module(delta)[:, None]
        return self.body(x_t, latent_mask, time, cond)

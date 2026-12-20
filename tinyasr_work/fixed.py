"""Full-context fixed-window adaptation of the pinned zipformer_v9a modules."""

import torch
from torch import nn
import torch.nn.functional as F

from .run import WINDOW
from scaling import convert_num_channels


class Position(nn.Module):
    def __init__(self, original, t):
        super().__init__()
        self.register_buffer("pe", original(torch.zeros(t, 1, 1)).contiguous())

    def forward(self, x):
        return self.pe


class Scores(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.m = original

    def forward(self, x, pos_emb, attn_mask, key_padding_mask):
        m = self.m
        t, h, d, r = x.size(0), m.num_heads, m.query_head_dim, m.pos_head_dim
        q, k, p = m.in_proj(x).split([h * d, h * d, h * r], dim=-1)
        q = q.reshape(t, h, d).permute(1, 0, 2)
        k = k.reshape(t, h, d).permute(1, 2, 0)
        p = p.reshape(t, h, r).permute(1, 0, 2)
        pos = m.linear_pos(pos_emb).reshape(2 * t - 1, h, r).permute(1, 2, 0)
        rel = p @ pos
        # as_strided starts at t-1 and walks 2t-2 rather than 2t-1 per row.
        # Slice the flattened head first so no quadratic index table is needed.
        shift = rel.reshape(h, -1)[:, t - 1 : -1].reshape(h, t, 2 * t - 2)[:, :, :t]
        scores = (q @ k) + shift
        return scores.masked_fill(key_padding_mask.unsqueeze(1), -1000.0).softmax(-1).unsqueeze(1)


class Convolution(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.m = original

    def forward(self, x, src_key_padding_mask, chunk_size):
        m = self.m
        a, b = m.in_proj(x).chunk(2, dim=2)
        u = (a * torch.sigmoid(b)).permute(1, 2, 0)
        mask = src_key_padding_mask
        u = u.masked_fill(mask.unsqueeze(1), 0.0)
        d = m.depthwise_conv
        k, t = d.kernel_size, u.size(2)
        left, right = d.chunkwise_conv_scale[0], d.chunkwise_conv_scale[1]
        # Align the right correction with the last real row, including short clips.
        n = (~mask).sum(dim=1, dtype=torch.int32)
        idx = (torch.arange(t, dtype=torch.int32) + k - n + 1).clamp(0, k + 1)
        right = torch.index_select(F.pad(right, (1, 1)), 1, idx)
        scale = 1.0 + (F.pad(left, (0, t - k)) + right)
        y = d.chunkwise_conv(u) * scale + d.causal_conv(F.pad(u, (k // 2, 0)))
        return m.out_proj(y.permute(2, 0, 1))


class Fixed(nn.Module):
    """Input fbank [1,2151,80], real frame count [1], language index [1]."""

    def __init__(self, model):
        super().__init__()
        self.front = model.encoder_embed
        self.lang = model.lang_embed
        self.enc = model.encoder
        self.register_buffer("time", torch.arange((WINDOW - 7) // 2, dtype=torch.int32))
        for stack, ds in zip(self.enc.encoders, self.enc.downsampling_factor):
            core = stack.encoder if ds > 1 else stack
            core.encoder_pos = Position(core.encoder_pos, len(self.time) // ds)
            for layer in core.layers:
                layer.self_attn_weights = Scores(layer.self_attn_weights)
                layer.conv_module1 = Convolution(layer.conv_module1)
                layer.conv_module2 = Convolution(layer.conv_module2)

    def forward(self, x, n, lang):
        m = self.front
        n = (n - 7) // 2
        mask = self.time[None] >= n[:, None]
        # The 7x7 ConvNeXt expects zeros outside the *subsampled* signal.
        x = m.conv(x.unsqueeze(1))
        x = m.convnext(x.masked_fill(mask[:, None, :, None], 0.0))
        x = m.out_norm(m.out(x.transpose(1, 2).flatten(2)))
        x = (x + self.lang(lang).unsqueeze(1)).transpose(0, 1)
        outputs = []
        repeat = torch.minimum(self.time, n - 1)
        for stack, ds, width in zip(self.enc.encoders, self.enc.downsampling_factor, self.enc.encoder_dim):
            x = convert_num_channels(x, width)
            # Every SimpleDownsample repeats its input's last real frame
            # to complete a partially filled final group.
            if ds > 1:
                x = torch.index_select(x, 0, repeat)
            x = stack(x, chunk_size=-1, src_key_padding_mask=mask[:, ::ds])
            outputs.append(x)
        x = self.enc._get_full_dim_output(outputs)
        y = self.enc.downsample_output(torch.index_select(x, 0, repeat))
        return y.transpose(0, 1), (n + 1) // 2

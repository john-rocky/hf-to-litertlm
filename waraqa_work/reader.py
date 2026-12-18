"""Inference port of Waraqa train/reader.py (Apache-2.0, see NOTICE).

Omit training augmentations and use a finite mask and explicit log-softmax.
"""
import torch
from torch import nn

MASK = -10000.0


class Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.a(x))


class Reader(nn.Module):
    """CNN over the line image (8x vertical, 4x horizontal) -> Transformer over columns -> CTC log-probs."""

    def __init__(
        self,
        n_classes: int,
        d: int = 256,
        layers: int = 6,
        heads: int = 4,
        dropout: float = 0.1,
        line_height: int = 48,
    ):
        super().__init__()
        if line_height % 8 != 0:
            raise ValueError(f"line_height must be a multiple of 8, got {line_height}")
        self.line_height = line_height
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, 2, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            Res(96),
            nn.Conv2d(96, 128, 3, (2, 1), 1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            Res(128),
        )
        self.proj = nn.Linear(128 * (line_height // 8), d)
        self.pos = nn.Conv1d(d, d, 9, padding=4, groups=d)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, image, width):
        # Same eval path as upstream train/reader.py. A boolean key padding
        # mask would be rewritten to {0, -inf} by TransformerEncoder.
        f = self.stem(image)
        b, c, h, t = f.shape
        z = self.proj(f.permute(0, 3, 1, 2).reshape(b, t, c * h))
        z = z + self.pos(z.transpose(1, 2)).transpose(1, 2)
        lengths = ((width + 3) // 4).clamp(max=t)
        pad = torch.arange(t, device=image.device)[None] >= lengths[:, None]
        mask = torch.where(pad, MASK, 0.0)
        z = self.enc(z, src_key_padding_mask=mask)
        logits = self.head(self.norm(z))
        # Spell out stable log_softmax to avoid an exporter-inserted
        # maximum(row_max, -inf) in the log_softmax lowering.
        shifted = logits - logits.amax(dim=-1, keepdim=True).clamp_min(MASK)
        return shifted - shifted.exp().sum(dim=-1, keepdim=True).log()

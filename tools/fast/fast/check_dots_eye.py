"""Compare the packed picture graph of dots.ocr with a plain calculation from the original checkpoint, in the order of the author's program."""
import math

import numpy as np

from . import check_qwen_eye
from .check_pictures import attend, filtered, normalize, rounded, times
from .graph import erf

EYE = "vision_tower."


def cell_order(rows, height, width):
    """Raster rows of patches, sorted by cells of two by two."""
    return rows.reshape(height, 2, width, 2, -1).transpose(0, 2, 1, 3, 4).reshape(4*height*width, -1)


def reference(c, weights, rgb, stored, pool=None, *, single=False, lowest=None):
    """The whole picture in, the vectors of its cells in reading order out."""
    height, width = (size // (2*c.patch) for size in rgb.shape[:2])
    d = c.hidden

    def product(x, matrix, name=None):
        y = times(x, (rounded(matrix, c.bits) if stored else matrix.astype(x.dtype, copy=False)).T, pool)
        return y if name is None else y + weights[EYE + name + ".bias"]

    def norm(x, name):
        return normalize(x, weights[EYE + name + ".weight"], c.epsilon)

    patches = filtered(c, weights[EYE + "patch_embed.patchifier.proj.weight"], rgb, stored) + weights[EYE + "patch_embed.patchifier.proj.bias"]
    x = norm(cell_order(patches, height, width), "patch_embed.patchifier.norm")
    phases = cell_order(check_qwen_eye.turns(c, height, width), height, width)
    if single:
        x, phases = x.astype("f4"), phases.astype("c8")
    for i in range(c.layers):
        layer = f"blocks.{i}."
        joined, a = weights[EYE + layer + "attn.qkv.weight"], norm(x, layer + "norm1")
        # The rows of q are stored with the factor of the scores.
        q, k, v = (product(a, joined[j*d:(j+1)*d] * np.float32(1 if j else 1 / math.sqrt(c.head))) for j in range(3))
        x = x + product(attend(q, k, v, phases, c, pool, lowest), weights[EYE + layer + "attn.proj.weight"])
        a = norm(x, layer + "norm2")
        gate, other = (product(a, weights[EYE + layer + "mlp." + name + ".weight"]) for name in ("fc1", "fc3"))
        x = x + product(gate / (1 + np.exp(-gate)) * other, weights[EYE + layer + "mlp.fc2.weight"])
    x = check_qwen_eye.norm(norm(x, "post_trunk_norm"), weights, EYE + "merger.ln_q", 1e-6)
    y = product(x.reshape(height*width, 4*d), weights[EYE + "merger.mlp.0.weight"], "merger.mlp.0")
    for start in range(0, len(y), 256):
        part = y[start:start+256]
        part *= .5 * (1 + erf(part / math.sqrt(2)))
    return product(y, weights[EYE + "merger.mlp.2.weight"], "merger.mlp.2")


def verify(c, weights, paths, threads):
    return check_qwen_eye.verify(c, weights, paths, threads, reference)

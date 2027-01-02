"""The overview samples the padded sheet in float, and the projector sees the separators too."""
import numpy as np

from .ocr_graph import lines, raster
from .qwen_graph import gelu, projected


def overview(g, c, images):
    """PyTorch bicubic with half-pixel centers and no antialiasing.

    At integral reductions a center either lands on a pixel or halfway
    between two. The four cubic taps at a half step use alpha = -0.75.
    """
    x = images
    for axis, scale in enumerate(c.grid, 1):
        if scale == 1:
            continue
        center = np.arange(c.size)*scale + scale//2
        if scale % 2:
            x = g.gather(x, g.integers(center), axis)
        else:
            samples = [g.gather(x, g.integers((center+i).clip(0, c.size*scale-1)), axis) for i in (-2, -1, 0, 1)]
            inner = g.multiply(g.add(*samples[1:3]), g.number(19/32, [1]*4))
            outer = g.multiply(g.add(samples[0], samples[3]), g.number(3/32, [1]*4))
            x = g.subtract(inner, outer)
    return x


def project(g, c, weights, vectors):
    side, d = c.side//2, 4*c.hidden
    count = c.views-1
    tiles = g.reshape(vectors, [c.views, side, side, d])
    detail = g.slice(tiles, [0]*4, [count, side, side, d])
    sheet = raster(g, detail, 1, c.grid[0]*side, c.grid[1]*side)
    whole = g.slice(tiles, [count, 0, 0, 0], [1, side, side, d])
    separator = g.constant(weights["glb_GN"], [1, 1, d])
    x = g.concat([lines(g, weights, sheet, "sub_GN"), separator, lines(g, weights, whole, "sub_GN")], 1)
    x = projected(g, c, weights, x, "img_projection.0", c.text)
    return projected(g, c, weights, gelu(g, x, True), "img_projection.2", c.text)

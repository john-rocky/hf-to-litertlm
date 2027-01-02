"""Write MoonViT in raster order and group the patches only at the projector."""
import math

import numpy as np

from . import operators, picture_graph as pg
from .graph import Model
from .moon_eye import ENCODER, PATCH, PROJECT, TABLE
from .ocr_graph import blocks
from .qwen_graph import gelu, layer_norm, projected, three_heads


def stretch(table, height, width):
    """PyTorch bicubic without antialiasing. Clamp each of the four taps at the edge."""
    def axis(source, count):
        center = (np.arange(count) + .5) * (source / count) - .5
        taps = np.floor(center).astype(int)[:, None] + np.arange(-1, 3)
        x = abs(center[:, None] - taps)
        weight = np.where(x < 1, 1 + x*x*(1.25*x-2.25), -.75*(x-1)*(x-2)**2)
        matrix = np.zeros((count, source))
        np.add.at(matrix, (np.arange(count)[:, None], taps.clip(0, source-1)), weight)
        return matrix

    if table.shape[:2] == (height, width):
        return table
    rows, cols = axis(len(table), height), axis(table.shape[1], width)
    return np.einsum("ih,hwc,jw->ijc", rows, table, cols, optimize=True).astype("f4")


def ordered(c, rows):
    """Move even and odd coordinates of each Q and K head into two halves for rotate."""
    a, v = np.split(rows, [2*c.hidden])
    pairs = a.reshape(2*c.heads, c.head//2, 2, -1)
    return np.concatenate([pairs.swapaxes(1, 2).reshape(a.shape), v])


def matrix(c, weights, name):
    value = weights[name]
    if name == PATCH + ".weight":
        return value.transpose(0, 2, 3, 1).reshape(c.hidden, -1)
    return ordered(c, value) if name.endswith("wqkv.weight") else value


def phases(g, c, h, w):
    # The first complex pair turns with the column, the next with the row, at the same rate.
    y, x = np.indices((h, w))
    rates = 10000. ** (-np.arange(0, c.head, 4) / c.head)
    angles = np.stack((x.ravel(), y.ravel()), -1)[:, None, :] * rates[None, :, None]
    angle = np.tile(angles.reshape(h*w, -1), 2)
    return pg.waves(g, c, *(g.constant(f(angle), [1, 1, h*w, c.head]) for f in (np.cos, np.sin)))


def build(c, weights):
    g = Model().graph("serving_default")
    images = g.tensor([1, *c.image, 3], name="images")
    pixels = g.subtract(g.multiply(images, g.number(2, [1]*4)), g.number(1, [1]*4))
    h, w = (2*n for n in c.grid)
    patches = g.reshape(blocks(g, pixels, c.patch), [1, h*w, 3*c.patch**2])
    state = projected(g, c, weights, patches, PATCH, c.hidden)
    state = g.add(state, g.constant(stretch(weights[TABLE], h, w), [1, h*w, c.hidden]))
    wave = phases(g, c, h, w)
    heads = pg.textures.heads_per_group(c.heads, h*w, c.head)
    for i in range(c.layers):
        layer = ENCODER + f"blocks.{i}."
        x = layer_norm(g, c, weights, state, layer + "norm0")
        qkv = pg.linear(g, x, layer + "wqkv.weight", 3*c.hidden)
        bias = ordered(c, weights[layer + "wqkv.bias"])
        q, k, v = three_heads(g, c, g.add(qkv, g.constant(bias, [1, 1, 3*c.hidden])))
        q = g.multiply(pg.rotate(g, q, *wave), g.number(c.head**-.5, [1]*4))
        out = pg.attend(g, c, q, pg.rotate(g, k, *wave), v, None, heads)
        x = g.reshape(operators.time_first(g, out), [1, h*w, c.hidden])
        state = g.add(state, projected(g, c, weights, x, layer + "wo", c.hidden))
        x = layer_norm(g, c, weights, state, layer + "norm1")
        y = projected(g, c, weights, x, layer + "mlp.fc0", c.inner)
        state = g.add(state, projected(g, c, weights, gelu(g, y, False), layer + "mlp.fc1", c.hidden))
    x = layer_norm(g, c, weights, state, ENCODER + "final_layernorm")
    x = layer_norm(g, c, weights, x, PROJECT + "pre_norm")
    cells = blocks(g, g.reshape(x, [1, h, w, c.hidden]), 2)
    inner = projected(g, c, weights, g.reshape(cells, [1, c.cells, 4*c.hidden]), PROJECT + "linear_1", 4*c.hidden)
    rows = projected(g, c, weights, gelu(g, inner, True), PROJECT + "linear_2", c.text)
    return pg.signed(g, {"images": images}, {"features": rows})


def encoder(c, weights):
    return pg.bound([build(c, weights)], c, weights, c.bits, matrix)


def memory(c):
    n = 4*c.cells
    count = rows = 0
    constants = n*(c.hidden + 2*c.head)
    for name, shape in c.shapes():
        if len(shape) == 1:
            constants += shape[0]
        elif name != TABLE:
            count += math.prod(shape)
            rows += shape[0]
    stored = count*c.bits//8 + 4*constants + (12*rows if c.bits == 8 else 0)
    heads = pg.textures.heads_per_group(c.heads, n, c.head)
    scores = heads*n*pg.map_rows(heads, n, c.forms)
    work = max(2*scores + 8*n*c.hidden, 2*n*(c.inner+c.hidden))
    live = 4*(work + 9*math.prod(c.image) + c.cells*c.text)
    return dict(matrix_values=count, stored_bytes=stored, attention_bytes=4*scores,
                live_bytes=live, expanded_bytes=4*count, estimated_bytes=stored+live+4*count)

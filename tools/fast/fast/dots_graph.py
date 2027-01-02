"""The picture encoder of dots.ocr as one graph: the cells of a picture go in, one vector per cell comes out, in reading order.

The four patches of a cell lie one behind the other, as in the author's program. The rotation, the norm in front of the cell merger and its
two matrices are written by qwen_graph.py."""
from dataclasses import replace

import numpy as np

from . import operators
from .dots_eye import FIRST, LAST, MERGER, MERGER_EPSILON, PATCH, TOWER
from .graph import INT32, Model
from .picture_graph import TILED, attended_rows, bound, in_parts, linear, padding, patch_filter, patches, pieces, rotate, signed, state_norm
from .qwen_eye import cell_rows
from .qwen_graph import angles, first_cells, gelu, join, layer_norm, projected, share, size, three_heads


def matrix(c, weights, name):
    """A weight as the graph stores it. With a divisor, the state between the first norm and the merger is that much smaller."""
    x = weights[name]
    if name.endswith("attn.qkv.weight"):
        return x * share(c)[:, None]
    if c.divisor != 1 and (name.startswith(PATCH) or name.endswith(("attn.proj.weight", "mlp.fc2.weight"))):
        x = x / c.divisor
    return patch_filter(c, x)[0] if name.startswith(PATCH) else x


def normalized(g, c, weights, x, name, divisor=1):
    gain = weights[name + ".weight"]
    return state_norm(g, x, gain if divisor == 1 else gain / divisor, c.epsilon, c.divisor)


def first_state(g, c, weights, images):
    """Each patch goes through the filter, its bias and a norm of its own."""
    shift = patch_filter(c, weights[PATCH + "weight"])[1]
    bias = shift + np.tile(weights[PATCH + "bias"], len(shift) // c.hidden)
    rows = patches(g, c, images, PATCH + "weight", bias if c.divisor == 1 else bias / c.divisor)
    return normalized(g, c, weights, rows, FIRST, c.divisor)


def attention(g, c, x, layer, phases, mask):
    step = c.cells if TILED.intersection(c.forms) else 4*c.cells
    q, k, v = join(g, [three_heads(g, c, linear(g, part, layer + "attn.qkv.weight", 3*c.hidden)) for part in pieces(g, x, step)])
    q, k = rotate(g, q, *phases), rotate(g, k, *phases)
    return linear(g, attended_rows(g, c, q, k, v, mask), layer + "attn.proj.weight", c.hidden)


def feed_forward(g, c, x, layer):
    def rows(part):
        gate, up = (linear(g, part, layer + name, c.inner) for name in ("mlp.fc1.weight", "mlp.fc3.weight"))
        return linear(g, g.multiply(operators.activated(g, gate, "silu"), up), layer + "mlp.fc2.weight", c.hidden)

    return in_parts(g, x, c.cells, rows, 1) if TILED.intersection(c.forms) else rows(x)


def merge(g, c, weights, state):
    """The four patches of a cell become one vector of the language model."""
    norm = replace(c, epsilon=MERGER_EPSILON)

    def rows(part):
        patch = layer_norm(g, norm, weights, part, MERGER + "ln_q")
        cells = g.reshape(patch, [1, g.shapes[patch][1] // 4, 4*c.hidden])
        inner = gelu(g, projected(g, c, weights, cells, MERGER + "mlp.0", 4*c.hidden), True)
        return projected(g, c, weights, inner, MERGER + "mlp.2", c.text)

    return in_parts(g, state, 4*cell_rows(c), rows, 1)


def encoder(c, weights):
    model = Model()
    return bound([one_size(model.graph(name), size, weights) for name, size in c.graphs()], c, weights, c.bits, matrix)


def one_size(g, c, weights):
    images = g.tensor([1, c.cells, c.pixels], name="images")
    xy = g.tensor([1, c.cells, 2], INT32, "positions_xy")
    x, y = (g.reshape(g.slice(xy, [0, 0, i], [1, c.cells, 1]), [1, c.cells]) for i in range(2))
    phases, mask = angles(g, c, x, y), padding(g, c, x)
    state = first_state(g, c, weights, images)
    for i in range(c.layers):
        layer = TOWER + f"blocks.{i}."
        state = g.add(state, attention(g, c, normalized(g, c, weights, state, layer + "norm1"), layer, phases, mask))
        state = g.add(state, feed_forward(g, c, normalized(g, c, weights, state, layer + "norm2"), layer))
    vectors = merge(g, c, weights, normalized(g, c, weights, state, LAST, c.divisor))
    used, _ = first_cells(g, c.cells, g.multiply(size(g, x), size(g, y)))
    return signed(g, {"images": images, "positions_xy": xy}, {"features": vectors, "mask": used})

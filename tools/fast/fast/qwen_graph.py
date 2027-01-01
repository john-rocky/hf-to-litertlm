"""The picture tower of Qwen 3.5 and Qwen3-VL as one graph: the cells of a picture go in, vectors for the language model come out, and behind every vector the four
numbers that say where its token stands (places.py).

A cosine is picked out of a table instead of being computed from a position times a rate, and
the share of a learned position is made from whole numbers."""
import numpy as np

from . import operators
from .graph import BOOL, INT32, OP, Model, filled, tfl
from .picture_graph import TILED, attended_rows, bound, in_parts, integer, linear, padding, patch_filter, patches, pieces, rotate, signed, state_norm, waves
from .qwen_eye import MERGER, PATCH, TABLE, TOWER, cell_rows, merger

DOWN, RIGHT = (0, 0, 1, 1), (0, 1, 0, 1)  # the four patches of a cell, in the order of the author's program


def still(kernel):
    """The author's filter looks at two frames. In a still picture they are the same."""
    return kernel.sum(2)


def share(c):
    """The rows of q carry the factor of the scores."""
    return np.repeat(np.array([c.head**-.5, 1, 1], "f4"), c.hidden)


def matrix(c, weights, name):
    x = weights[name]
    if c.divisor != 1 and (name in (PATCH, TABLE) or name.endswith(("attn.proj.weight", "mlp.linear_fc2.weight"))):
        x = x / c.divisor
    if name == PATCH:
        return patch_filter(c, still(x))[0]
    if name == TABLE:
        return x.T
    if name.endswith("attn.qkv.weight"):
        return x * share(c)[:, None]
    return x


def shifted(g, x, bias):
    # An addition of its own: inside the product some GPUs refuse the constant, and others read it wrongly.
    return g.add(x, g.constant(bias, [1] * (len(g.shapes[x]) - 1) + [len(bias)]))


def projected(g, c, weights, x, name, width, gain=None):
    bias = weights[name + ".bias"]
    if c.divisor != 1 and name.endswith(("attn.proj", "mlp.linear_fc2")):
        bias = bias / c.divisor
    return shifted(g, linear(g, x, name + ".weight", width), bias if gain is None else bias * gain)


def layer_norm(g, c, weights, x, name):
    """Center each row before computing its mean square."""
    _, n, d = g.shapes[x]
    if "picture_norm.mean_first" in c.forms:
        gain = g.constant(weights[name + ".weight"], [1, 1, d])
        result = operators.layer_norm(g, x, gain, c.epsilon / c.divisor**2, [1, 1, 1])
        return shifted(g, result, weights[name + ".bias"])
    wide = g.reshape(x, [1, 1, n, d])
    mean = g.op(OP.MEAN, [wide, g.integers([3])], [1, 1, n, 1], options=filled(tfl.ReducerOptionsT(), keepDims=True))
    rest = g.reshape(g.subtract(wide, mean), [1, n, d])
    return shifted(g, state_norm(g, rest, weights[name + ".weight"], c.epsilon, c.divisor), weights[name + ".bias"])


def gelu(g, x, exact):
    return g.each(OP.GELU, x, filled(tfl.GeluOptionsT(), approximate=not exact))


def chosen(g, c, cell):
    """One 1 in a row, at the number of the cell. The negative number of an unused cell chooses nothing."""
    return g.op(OP.ONE_HOT, [cell, g.constant(c.cells, [], INT32), g.number(1), g.number(0)], [1, g.shapes[cell][1], c.cells],
                options=filled(tfl.OneHotOptionsT(), axis=-1))


def coordinates(g, c, x, y):
    rows = cell_rows(c)
    return zip(pieces(g, x, rows), pieces(g, y, rows), strict=True)


def angle_rows(g, c, x, y):
    quarter = c.head // 4
    rates = c.theta ** (-np.arange(quarter) / quarter)
    rows = (chosen(g, c, y), DOWN), (chosen(g, c, x), RIGHT)

    def lookup(wave):
        parts = []
        for one, offsets in rows:
            table = wave((2*np.arange(c.cells)[:, None] + np.array(offsets))[..., None] * rates).reshape(c.cells, -1)
            parts.append(g.reshape(g.linear(one, g.constant(table.T, [4*quarter, c.cells])), [1, 1, 4*g.shapes[x][1], quarter]))
        return g.concat(parts * 2, 3)

    return lookup(np.cos), lookup(np.sin)


def angles(g, c, x, y):
    parts = [angle_rows(g, c, a, b) for a, b in coordinates(g, c, x, y)]
    return waves(g, c, *join(g, parts))


def join(g, parts):
    """Reassemble each head tensor along its patch axis."""
    if len(parts) == 1:
        return parts[0]
    return tuple(g.concat(rows, 2) for rows in zip(*parts, strict=True))


def size(g, axis):
    top = g.op(OP.REDUCE_MAX, [axis, g.integers([1])], [1, 1], INT32, filled(tfl.ReducerOptionsT(), keepDims=True))
    return g.add(top, integer(g, 1))


def nearness(g, c, cell, offsets, count):
    """How much of each row, or column, of the learned table a patch gets. The first patch of a picture lies on the table's first row and the last one
    on its last. With whole numbers: patch * (side - 1) - row * (patches - 1), over patches - 1."""
    cells, side = g.shapes[cell][1], c.side
    n = 4*cells
    first = g.reshape(g.multiply(cell, integer(g, 2)), [1, 1, cells, 1])
    patch = g.op(OP.ADD, [first, g.constant(offsets, [1, 1, 1, 4], INT32)], [1, 1, cells, 4], INT32)
    patch = g.multiply(g.reshape(patch, [1, 1, n, 1]), g.constant([side - 1], [1, 1, 1, 1], INT32))
    last = g.reshape(g.subtract(g.multiply(count, integer(g, 2)), integer(g, 1)), [1, 1, 1, 1])
    rows = g.op(OP.MUL, [last, g.constant(np.arange(side), [1, 1, 1, side], INT32)], [1, 1, 1, side], INT32)
    away = g.each(OP.ABS, g.cast(g.op(OP.SUB, [patch, rows], [1, 1, n, side], INT32)))
    away = g.op(OP.DIV, [away, g.cast(last)], [1, 1, n, side])
    near = g.each(OP.RELU, g.op(OP.SUB, [g.number(1, [1, 1, 1, 1]), away], [1, 1, n, side]))
    return g.reshape(near, [1, n, side])


def learned(g, c, x, y, width, height):
    side = c.side
    each = np.eye(side, dtype="f4")
    by_row = g.linear(nearness(g, c, y, DOWN, height), g.constant(np.repeat(each, side, axis=0), [side**2, side]))
    by_column = g.linear(nearness(g, c, x, RIGHT, width), g.constant(np.tile(each, (side, 1)), [side**2, side]))
    return linear(g, g.multiply(by_row, by_column), TABLE, c.hidden)


def qkv(g, c, weights, x, layer):
    n, d = g.shapes[x][1], c.hidden
    joined = projected(g, c, weights, x, layer + "attn.qkv", 3*d, share(c))
    if "picture_rotation.shared" in c.forms:
        heads = operators.heads_first(g, joined, c.head)
        q, k, v = (g.slice(heads, [0, i*c.heads, 0, 0], [1, c.heads, n, c.head]) for i in range(3))
    else:
        q, k, v = (operators.heads_first(g, g.slice(joined, [0, 0, i*d], [1, n, d]), c.head) for i in range(3))
    return q, k, v


def attention(g, c, weights, x, layer, phases, mask):
    step = c.cells if TILED.intersection(c.forms) else 4*c.cells
    q, k, v = join(g, [qkv(g, c, weights, part, layer) for part in pieces(g, x, step)])
    rows = attended_rows(g, c, rotate(g, q, *phases), rotate(g, k, *phases), v, mask)
    return projected(g, c, weights, rows, layer + "attn.proj", c.hidden)


def feed_forward(g, c, weights, state, layer):
    x = layer_norm(g, c, weights, state, layer + "norm2")

    def rows(part):
        inner = projected(g, c, weights, part, layer + "mlp.linear_fc1", c.inner)
        return projected(g, c, weights, gelu(g, inner, False), layer + "mlp.linear_fc2", c.hidden)

    return in_parts(g, x, c.cells, rows, 1) if TILED.intersection(c.forms) else rows(x)


def standing(g, c, x, y, width, height):
    """Which cells are used, and the four numbers of places.py for each."""
    n = c.cells
    count, number = g.multiply(width, height), g.add(g.multiply(y, width), x)
    indices = g.constant(np.arange(n), [1, n], INT32)
    before = g.op(OP.SIGN, [g.subtract(indices, count)], [1, n], INT32, tfl.SignOptionsT())
    mask = g.op(OP.EQUAL, [before, integer(g, -1)], [1, n], BOOL)
    last = g.cast(g.op(OP.EQUAL, [g.add(indices, integer(g, 1)), count], [1, n], BOOL))
    longer = g.op(OP.MAXIMUM, [g.cast(width), g.cast(height)], [1, 1])
    fewer = g.multiply(last, g.subtract(g.cast(count), longer))
    return mask, [g.reshape(row, [1, n, 1]) for row in (g.cast(number), g.cast(y), g.cast(x), fewer)]


def encoder(c, weights):
    model = Model()
    return bound([one_size(model.graph(name), size, weights) for name, size in c.graphs()], c, weights, c.bits, matrix)


def merge_rows(g, c, weights, state, name):
    """DeepStack normalizes all four patches of a cell together."""
    shape = [1, g.shapes[state][1] // 4, 4*c.hidden]
    if name == MERGER:
        cells = g.reshape(layer_norm(g, c, weights, state, name + "norm"), shape)
    else:
        cells = layer_norm(g, c, weights, g.reshape(state, shape), name + "norm")
    inner = gelu(g, projected(g, c, weights, cells, name + "linear_fc1", 4*c.hidden), True)
    return projected(g, c, weights, inner, name + "linear_fc2", c.text)


def merge(g, c, weights, state, name):
    return in_parts(g, state, 4*cell_rows(c), lambda part: merge_rows(g, c, weights, part, name), 1)


def one_size(g, c, weights):
    images = g.tensor([1, c.cells, c.pixels], name="images")
    xy = g.tensor([1, c.cells, 2], INT32, "positions_xy")
    x, y = (g.reshape(g.slice(xy, [0, 0, i], [1, c.cells, 1]), [1, c.cells]) for i in range(2))
    width, height = size(g, x), size(g, y)
    phases, mask = angles(g, c, x, y), padding(g, c, x)
    bias = patch_filter(c, still(weights[PATCH]))[1]
    bias = bias + np.tile(weights[PATCH.replace("weight", "bias")], len(bias) // c.hidden)
    first = patches(g, c, images, PATCH, bias if c.divisor == 1 else bias / c.divisor)
    # Every piece uses the full grid dimensions and the same learned table.
    positions = [learned(g, c, a, b, width, height) for a, b in coordinates(g, c, x, y)]
    state = g.add(first, g.concat(positions, 1) if len(positions) > 1 else positions[0])
    extra = []
    for i in range(c.layers):
        layer = TOWER + f"blocks.{i}."
        state = g.add(state, attention(g, c, weights, layer_norm(g, c, weights, state, layer + "norm1"), layer, phases, mask))
        state = g.add(state, feed_forward(g, c, weights, state, layer))
        if i in c.deepstack:
            extra.append(merge(g, c, weights, state, merger(c.deepstack.index(i))))
    vectors = merge(g, c, weights, state, MERGER)
    used, numbers = standing(g, c, x, y, width, height)
    return signed(g, {"images": images, "positions_xy": xy}, {"features": g.concat([vectors, *extra, *numbers], 2), "mask": used})

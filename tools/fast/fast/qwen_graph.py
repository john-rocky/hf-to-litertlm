"""The Qwen picture tower as one graph: the cells of a picture go in, vectors for the language model come out, and behind every vector the four
numbers that say where its token stands (places.py).

A cosine is picked out of a table instead of being computed from a position times a rate, and
the share of a learned position is made from whole numbers."""
import numpy as np

from . import operators
from .graph import BOOL, INT32, OP, Model, filled, tfl
from .picture_graph import TILED, attend, attended_rows, bound, in_parts, integer, linear, padding, patch_filter, patches, pieces, rotate, signed, state_norm, waves
from .qwen_eye import MERGER, PATCH, TABLE, TOWER, cell_rows, merger

DOWN, RIGHT = (0, 0, 1, 1), (0, 1, 0, 1)  # the four patches of a cell, in the order of the author's program


def still(kernel):
    """The author's filter looks at two frames. In a still picture they are the same."""
    return kernel.sum(2)


def share(c):
    """The rows of q carry the factor of the scores."""
    return np.repeat(np.array([c.head**-.5, 1, 1], "f4"), c.hidden)


def residual(name):
    return name.startswith(TOWER) and name.endswith(("attn.proj", "mlp.linear_fc2", "mlp.fc2", "mlp.down_proj"))


def matrix(c, weights, name):
    x = weights[name]
    if c.divisor != 1 and (name in (PATCH, TABLE) or residual(name.removesuffix(".weight"))):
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
    if c.divisor != 1 and residual(name):
        bias = bias / c.divisor
    return shifted(g, linear(g, x, name + ".weight", width), bias if gain is None else bias * gain)


def normalized(g, c, weights, x, name):
    if c.window:
        return state_norm(g, x, weights[name + ".weight"], c.epsilon, c.divisor)
    return layer_norm(g, c, weights, x, name)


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
    return three_heads(g, c, projected(g, c, weights, x, layer + "attn.qkv", 3*c.hidden, share(c)))


def three_heads(g, c, joined):
    """Queries, keys and values out of their joined rows, heads first."""
    n, d = g.shapes[joined][1], c.hidden
    if "picture_rotation.shared" in c.forms:
        heads = operators.heads_first(g, joined, c.head)
        q, k, v = (g.slice(heads, [0, i*c.heads, 0, 0], [1, c.heads, n, c.head]) for i in range(3))
    else:
        q, k, v = (operators.heads_first(g, g.slice(joined, [0, 0, i*d], [1, n, d]), c.head) for i in range(3))
    return q, k, v


def window_order(g, c, x, y, width, height):
    """Gather complete 4 by 4 windows, hiding missing keys at the right and bottom edges."""
    side, count = c.window, c.windows
    step = integer(g, side)

    def divide(a, b):
        return g.op(OP.FLOOR_DIV, [a, b], g.shapes[a], INT32)

    across = divide(g.add(width, integer(g, side - 1)), step)
    window = g.constant(np.arange(count), [count, 1], INT32)
    top = divide(window, across)
    # A GPU exchanges the sides of `constant - computed` in whole numbers, so the constant is added to the negative product.
    left = g.add(g.multiply(top, g.multiply(across, integer(g, -1))), window)
    shape = [count, 4*side**2]

    def coordinate(start, offsets):
        delta = g.constant(np.repeat(offsets, 4), [1, shape[1]], INT32)
        return g.op(OP.ADD, [g.multiply(start, step), delta], shape, INT32)

    dy, dx = np.indices((side, side)).reshape(2, -1)
    row, col = coordinate(top, dy), coordinate(left, dx)
    valid = g.op(OP.LOGICAL_AND, [g.op(OP.LESS, [row, height], shape, BOOL), g.op(OP.LESS, [col, width], shape, BOOL)], shape, BOOL)
    cell = g.add(g.multiply(row, width), col)
    patches = g.add(g.multiply(cell, integer(g, 4)), g.constant(np.tile(np.arange(4), side**2), [1, shape[1]], INT32))
    take = g.select(valid, patches, integer(g, 0))
    bias = g.multiply(g.subtract(g.cast(valid), g.number(1, [1, 1])), g.number(10000, [1, 1]))

    # Map each raster cell to its window and offset. Unused output cells take the first result.
    x, y = (g.op(OP.MAXIMUM, [a, integer(g, 0)], [1, c.cells], INT32) for a in (x, y))
    wx, wy = divide(x, step), divide(y, step)
    block = g.add(g.multiply(wy, across), wx)
    offset = g.add(g.multiply(g.subtract(y, g.multiply(wy, step)), step), g.subtract(x, g.multiply(wx, step)))
    back = g.add(g.multiply(block, integer(g, side**2)), offset)
    return g.reshape(take, [count*shape[1]]), g.reshape(back, [c.cells]), g.reshape(bias, [count, 1, 1, shape[1]])


def window_attention(g, c, q, k, v, order):
    """Whole attention, pointwise layers and the cell merger commute with the window permutation.
    Keep raster order between layers and undo the permutation immediately after each local attention."""
    take, back, mask = order
    count, _, _, size = g.shapes[mask]

    def windows(tensor):
        rows = g.gather(tensor, take, 2)
        return g.transpose(g.reshape(rows, [c.heads, count, size, c.head]), [1, 0, 2, 3])

    result = attend(g, c, windows(q), windows(k), windows(v), mask, c.heads)
    cells = g.reshape(g.transpose(result, [0, 2, 1, 3]), [count*size//4, 4*c.hidden])
    return g.reshape(g.gather(cells, back), [1, 4*c.cells, c.hidden])


def attention(g, c, weights, x, layer, phases, mask, order=None):
    step = c.cells if TILED.intersection(c.forms) else 4*c.cells
    q, k, v = join(g, [qkv(g, c, weights, part, layer) for part in pieces(g, x, step)])
    q, k = rotate(g, q, *phases), rotate(g, k, *phases)
    rows = window_attention(g, c, q, k, v, order) if order else attended_rows(g, c, q, k, v, mask)
    return projected(g, c, weights, rows, layer + "attn.proj", c.hidden)


def feed_forward(g, c, weights, state, layer):
    x = normalized(g, c, weights, state, layer + "norm2")

    def rows(part):
        if c.window:
            gate, up = (projected(g, c, weights, part, layer + "mlp." + key + "_proj", c.inner) for key in ("gate", "up"))
            product = g.multiply(operators.activated(g, gate, "silu"), up)
            return projected(g, c, weights, product, layer + "mlp.down_proj", c.hidden)
        if c.sections:
            inner = projected(g, c, weights, part, layer + "mlp.fc1", c.inner)
            quick = g.multiply(inner, g.each(OP.LOGISTIC, g.multiply(inner, g.number(1.702, [1, 1, 1]))))
            return projected(g, c, weights, quick, layer + "mlp.fc2", c.hidden)
        inner = projected(g, c, weights, part, layer + "mlp.linear_fc1", c.inner)
        return projected(g, c, weights, gelu(g, inner, False), layer + "mlp.linear_fc2", c.hidden)

    return in_parts(g, x, c.cells, rows, 1) if TILED.intersection(c.forms) else rows(x)


def first_cells(g, n, count):
    """True for as many cells as the picture has, and the numbers of all cells."""
    indices = g.constant(np.arange(n), [1, n], INT32)
    before = g.op(OP.SIGN, [g.subtract(indices, count)], [1, n], INT32, tfl.SignOptionsT())
    return g.op(OP.EQUAL, [before, integer(g, -1)], [1, n], BOOL), indices


def standing(g, c, x, y, width, height):
    """Which cells are used, and the four numbers of places.py for each."""
    n = c.cells
    count, number = g.multiply(width, height), g.add(g.multiply(y, width), x)
    mask, indices = first_cells(g, n, count)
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
    norm, first, last = c.merger_names
    if name == MERGER:
        cells = g.reshape(normalized(g, c, weights, state, name + norm), shape)
    else:
        cells = layer_norm(g, c, weights, g.reshape(state, shape), name + "norm")
    inner = gelu(g, projected(g, c, weights, cells, name + first, 4*c.hidden), True)
    return projected(g, c, weights, inner, name + last, c.text)


def merge(g, c, weights, state, name):
    return in_parts(g, state, 4*cell_rows(c), lambda part: merge_rows(g, c, weights, part, name), 1)


def one_size(g, c, weights):
    images = g.tensor([1, c.cells, c.pixels], name="images")
    xy = g.tensor([1, c.cells, 2], INT32, "positions_xy")
    x, y = (g.reshape(g.slice(xy, [0, 0, i], [1, c.cells, 1]), [1, c.cells]) for i in range(2))
    width, height = size(g, x), size(g, y)
    phases = angles(g, c, x, y)
    mask = padding(g, c, x) if not c.window or c.full else None
    order = window_order(g, c, x, y, width, height) if c.window and len(c.full) < c.layers else None
    bias = patch_filter(c, still(weights[PATCH]))[1]
    if c.side:
        bias = bias + np.tile(weights[PATCH.replace("weight", "bias")], len(bias) // c.hidden)
    state = patches(g, c, images, PATCH, bias if c.divisor == 1 else bias / c.divisor)
    if c.side:
        # Every piece uses the full grid dimensions and the same learned table.
        positions = [learned(g, c, a, b, width, height) for a, b in coordinates(g, c, x, y)]
        state = g.add(state, g.concat(positions, 1) if len(positions) > 1 else positions[0])
    extra = []
    for i in range(c.layers):
        layer = TOWER + f"blocks.{i}."
        value = normalized(g, c, weights, state, layer + "norm1")
        state = g.add(state, attention(g, c, weights, value, layer, phases, mask, None if i in c.full else order))
        state = g.add(state, feed_forward(g, c, weights, state, layer))
        if i in c.deepstack:
            extra.append(merge(g, c, weights, state, merger(c.deepstack.index(i))))
    vectors = merge(g, c, weights, state, MERGER)
    used, numbers = standing(g, c, x, y, width, height)
    return signed(g, {"images": images, "positions_xy": xy}, {"features": g.concat([vectors, *extra, *numbers], 2), "mask": used})

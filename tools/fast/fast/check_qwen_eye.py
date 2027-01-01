"""Compare the packed picture graph of a Qwen model with a decoder of the original checkpoint that goes through the picture line by line."""
import math

import numpy as np

from .check_pictures import attend, check, compare, filtered, grids, inputs, measured, opened, pixels, rounded, times
from .container import Source
from .graph import erf
from .old_graph import Model
from .picture_graph import TILED

EYE = "visual."


def norm(x, weights, name, epsilon):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt(np.square(x).mean(-1, keepdims=True) + epsilon) * weights[name + ".weight"] + weights[name + ".bias"]


def learned(c, table, height, width):
    """The table stretched over the picture, corner on corner: between four rows of it, each by its share."""
    table = table.reshape(c.side, c.side, -1)

    def axis(count):
        at = np.arange(count) * (c.side - 1) / (count - 1)
        low = np.minimum(np.floor(at).astype(int), c.side - 2)
        return low, at - low

    (top, down), (left, right) = axis(2*height), axis(2*width)
    down, right = down[:, None, None], right[None, :, None]
    upper = table[top][:, left] * (1 - right) + table[top][:, left + 1] * right
    lower = table[top + 1][:, left] * (1 - right) + table[top + 1][:, left + 1] * right
    return (upper * (1 - down) + lower * down).reshape(4*height*width, -1)


def turns(c, height, width):
    """One complex phase per pair: the first half of the pairs turns by the row, the second by the column, both at the same rates."""
    row, col = np.indices((2*height, 2*width)).reshape(2, -1)
    rates = np.array([c.theta ** (-4*i / c.head) for i in range(c.head // 4)])
    return np.exp(1j * np.concatenate((np.outer(row, rates), np.outer(col, rates)), axis=1))


def product(c, weights, x, name, stored, pool):
    matrix = weights[name + ".weight"]
    return times(x, (rounded(matrix, c.bits) if stored else matrix.astype(x.dtype, copy=False)).T, pool) + weights[name + ".bias"]


def queries(c, weights, x, name, stored, pool):
    """q, k and v from their one matrix. The rows of q are stored with the factor of the scores."""
    matrix, bias, d = weights[name + ".weight"], weights[name + ".bias"].astype(x.dtype, copy=False), c.hidden
    if not stored:
        q, k, v = (times(x, matrix[i*d:(i+1)*d].astype(x.dtype, copy=False).T, pool) + bias[i*d:(i+1)*d] for i in range(3))
        return q / math.sqrt(c.head), k, v
    small = matrix.copy()
    small[:d] *= np.float32(1 / math.sqrt(c.head))
    q, k, v = (times(x, rounded(small[i*d:(i+1)*d], c.bits).T, pool) for i in range(3))
    return q + bias[:d] / math.sqrt(c.head), k + bias[d:2*d], v + bias[2*d:]


def reference(c, weights, rgb, stored, pool=None, *, single=False, lowest=None):
    """The whole picture in, the vectors of its cells in reading order out."""
    height, width = (size // (2*c.patch) for size in rgb.shape[:2])
    kernel = weights[EYE + "patch_embed.proj.weight"].sum(axis=2, dtype="f4" if stored else "f8")
    table = weights[EYE + "pos_embed.weight"]
    x = filtered(c, kernel, rgb, stored) + weights[EYE + "patch_embed.proj.bias"]
    x = x + learned(c, rounded(table.T, c.bits).T if stored else table.astype("f8"), height, width)
    phases = turns(c, height, width)
    if single:
        x, phases = x.astype("f4"), phases.astype("c8")
    def merge(rows, name, post):
        if not post:
            rows = norm(rows, weights, name + "norm", c.epsilon)
        cells = rows.reshape(height, 2, width, 2, c.hidden).transpose(0, 2, 1, 3, 4).reshape(height*width, -1)
        if post:
            cells = norm(cells, weights, name + "norm", c.epsilon)
        y = product(c, weights, cells, name + "linear_fc1", stored, pool)
        y *= .5 * (1 + erf(y / math.sqrt(2)))
        return product(c, weights, y, name + "linear_fc2", stored, pool)

    extra = []
    for i in range(c.layers):
        layer = EYE + f"blocks.{i}."
        seen = attend(*queries(c, weights, norm(x, weights, layer + "norm1", c.epsilon), layer + "attn.qkv", stored, pool), phases, c, pool, lowest)
        x = x + product(c, weights, seen, layer + "attn.proj", stored, pool)
        inner = product(c, weights, norm(x, weights, layer + "norm2", c.epsilon), layer + "mlp.linear_fc1", stored, pool)
        cube = inner * inner * inner if single else inner**3
        inner *= .5 * (1 + np.tanh(math.sqrt(2/math.pi) * (inner + .044715 * cube)))
        del cube
        x = x + product(c, weights, inner, layer + "mlp.linear_fc2", stored, pool)
        if i in c.deepstack:
            extra.append(merge(x, EYE + f"deepstack_merger_list.{c.deepstack.index(i)}.", True))
    final = merge(x, EYE + "merger.", False)
    return np.hstack([final, *extra]) if extra else final


def run(c, weights, pool, encoder, shared=None):
    results = []
    shapes = grids(c.cells)
    edge = (1, c.cells - 1)
    if TILED.intersection(c.forms) and c.cells > 1 and edge not in shapes:
        shapes.append(edge)
    for height, width in shapes:
        label, length = f"{width} by {height} cells", height * width
        rgb = pixels(c, height, width)
        images, xy = inputs(c, rgb, height, width)
        got = encoder(images=images, positions_xy=xy)
        mask, features = got["mask"], got["features"]
        check(mask.dtype == np.bool_ and np.array_equal(mask.view("u1"), np.arange(c.cells)[None] < length), "mask", label)
        check(features.dtype == np.float32 and features.shape == (1, c.cells, c.width) and np.isfinite(features).all(), "features", label)
        rows = features[0, :length]
        if length < c.cells and (not results or TILED.intersection(c.forms) and (height, width) == edge):
            images[0, length:] = np.random.default_rng(42).uniform(-1, 1, images[0, length:].shape)
            again = encoder(images=images, positions_xy=xy)
            check(np.array_equal(again["features"][0, :length], rows) and np.array_equal(again["mask"], mask), "unused cells", label)
        # places.py: the number of the token, its row, its column, and on the last one how many positions fewer the picture takes.
        places = np.stack([np.arange(length), *np.indices((height, width)).reshape(2, -1), np.zeros(length)], axis=1)
        places[-1, 3] = length - max(height, width)
        check(np.array_equal(rows[:, -4:], places), "places of the tokens", label)
        # Only the independent raster calculation is common to the signatures.
        key = height, width
        if shared is not None and key in shared:
            original, predicted, lowest = shared[key]
        else:
            original = measured(c, weights, rgb, pool, reference)
            lowest = []
            predicted = reference(c, weights, rgb, True, pool, lowest=lowest)
            if shared is not None and length <= 22:
                shared[key] = original, predicted, lowest
        errors = []
        for i in range(1 + len(c.deepstack)):
            part = slice(i*c.text, (i+1)*c.text)
            name = f"encoder DeepStack {i-1}" if i else "encoder"
            errors.append(compare(rows[:, part], original[:, part], predicted[:, part], label, name, c.bits))
        change, gap = map(max, zip(*errors))
        del original, predicted
        results.append(dict(cells=c.cells, width=width, height=height, tokens=length, encoder=change, unexplained=gap, lowest_score=min(lowest)))
    return results


def check_tiles(c, graph):
    """Check all cuts and joins, even for rows hidden by a mask or erased by a later product."""
    label = f"{c.cells} cells"
    made = {t: op for op in graph.operators for t in op.outputs}
    products = {op.inputs[0]: op for op in graph.operators if op.kind == "BATCH_MATMUL" and not op.option(1, "?")}
    joins = {tuple(op.inputs) for op in graph.operators if op.kind == "CONCATENATION" and op.option(0) == 2}
    offsets = {}
    pieces = set()
    masks = set()
    n = 4*c.cells
    queries = layers = 0
    inside = "picture_mask.in_scores" in c.forms
    for op in graph.operators:
        result = op.outputs[0]
        rank = len(result.shape)
        axis = 2 if rank == 4 else 1
        if op.kind == "SLICE" and result.shape[axis] < op.inputs[0].shape[axis]:
            pieces.add(result)
            source, start, size = op.inputs
            offset = offsets.get(source, 0)
            begin = [0]*rank
            begin[axis] = offset
            end = offset + result.shape[axis]
            check(start.values().tolist() == begin and tuple(size.values()) == result.shape
                  and end <= source.shape[axis], "encoder slice order", label)
            offsets[source] = 0 if end == source.shape[axis] else end
        if op.kind == "CONCATENATION" and op.option(0) == axis:
            order = [made[t].at if t in made else -1 for t in op.inputs]
            check(order[0] >= 0 and order == sorted(set(order)), "encoder join order", label)
        if op.kind != "SOFTMAX":
            continue
        score = made.get(op.inputs[0])
        if not inside:
            check(score and score.kind == "ADD", "encoder attention mask", label)
            masks.add(score.inputs[1])
            score = made.get(score.inputs[0])
        check(score and score.kind == "BATCH_MATMUL" and score.option(1, "?"), "encoder score product", label)
        part, keys = score.inputs
        cut = made.get(part)
        check(cut and cut.kind == "SLICE" and result.shape == (1, c.heads, part.shape[2], n), "encoder query rows", label)
        product = products.get(result)
        check(product and product.inputs[1].shape == (1, c.heads, n, c.head), "encoder attention values", label)
        if not queries:
            shared = cut.inputs[0], keys, product.inputs[1]
            collected = []
        check((cut.inputs[0], keys, product.inputs[1]) == shared, "encoder attention keys and values", label)
        collected.append(product.outputs[0])
        queries += part.shape[2]
        if queries == n:
            check(tuple(collected) in joins, "encoder join order for attention rows", label)
            queries = 0
            layers += 1
    check(not any(offsets.values()) and not queries and layers == c.layers, "encoder missing rows", label)
    check(inside or len(masks) == 1, "encoder attention mask", label)
    # A product can reuse its neighbour's rows even when every slice starts in the right place.
    used = set(graph.outputs)
    for op in reversed(graph.operators):
        if used.intersection(op.outputs):
            used.update(op.inputs)
    check(pieces <= used, "unused encoder slice", label)


def verify(c, weights, paths, threads):
    names, sizes = zip(*c.graphs())
    if TILED.intersection(c.forms):
        paths = tuple(paths)
        model = Model(Source(paths[0]))
        for name, size in zip(names, sizes, strict=True):
            check_tiles(size, model.signature(name).graph)

    def check_all(pool, *encoders):
        shared = {} if len(sizes) > 1 else None
        return [row for size, encoder in zip(sizes, encoders, strict=True) for row in run(size, weights, pool, encoder, shared)]

    return opened(paths, threads, check_all, names)

"""Compare the packed picture graph of a Qwen model with a decoder of the original checkpoint that goes through the picture line by line."""
import math

import numpy as np

from .check_pictures import attend, check, compare, filtered, grids, inputs, measured, normalize, opened, pixels, rounded, times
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


def window_patches(height, width, side):
    """List cells by window and the four raster patches of each cell, omitting empty positions."""
    cells = np.arange(height*width).reshape(height, width)
    blocks = [cells[y:y+side, x:x+side].ravel() for y in range(0, height, side) for x in range(0, width, side)]
    order = np.concatenate(blocks)
    raster = np.arange(4*height*width).reshape(height, 2, width, 2)
    patches = raster.transpose(0, 2, 1, 3).reshape(-1, 4)[order]
    return patches.ravel(), np.argsort(order), np.cumsum([0] + [4*len(b) for b in blocks])


def reference(c, weights, rgb, stored, pool=None, *, single=False, lowest=None):
    """The whole picture in, the vectors of its cells in reading order out."""
    height, width = (size // (2*c.patch) for size in rgb.shape[:2])
    kernel = weights[EYE + "patch_embed.proj.weight"]
    if c.sections and not stored:
        # The temporal convolution sees the same RGB image in each of its two frames.
        x = sum(filtered(c, kernel[:, :, frame], rgb, False) for frame in range(2))
    else:
        x = filtered(c, kernel.sum(axis=2, dtype="f4" if stored else "f8"), rgb, stored)
    if not c.sections:
        table = weights[EYE + "pos_embed.weight"]
        x = x + weights[EYE + "patch_embed.proj.bias"]
        x = x + learned(c, rounded(table.T, c.bits).T if stored else table.astype("f8"), height, width)
    phases = turns(c, height, width)
    if single:
        x, phases = x.astype("f4"), phases.astype("c8")
    if c.window:
        order, reverse, ends = window_patches(height, width, c.window)
        x, phases = x[order], phases[order]

    def normalized(rows, name):
        if c.window:
            return normalize(rows, weights[name + ".weight"], 1e-6)
        return norm(rows, weights, name, c.epsilon)

    def merge(rows, name, post):
        norm_name, first, last = ("ln_q", "mlp.0", "mlp.2") if c.sections else ("norm", "linear_fc1", "linear_fc2")
        if not post:
            rows = normalized(rows, name + norm_name)
        if not c.window:
            rows = rows.reshape(height, 2, width, 2, c.hidden).transpose(0, 2, 1, 3, 4)
        cells = rows.reshape(height*width, -1)
        if post:
            cells = norm(cells, weights, name + "norm", c.epsilon)
        y = product(c, weights, cells, name + first, stored, pool)
        y *= .5 * (1 + erf(y / math.sqrt(2)))
        return product(c, weights, y, name + last, stored, pool)

    extra = []
    for i in range(c.layers):
        layer = EYE + f"blocks.{i}."
        q, k, v = queries(c, weights, normalized(x, layer + "norm1"), layer + "attn.qkv", stored, pool)
        if c.window and i not in c.full:
            seen = np.vstack([attend(q[a:b], k[a:b], v[a:b], phases[a:b], c, None, lowest) for a, b in zip(ends, ends[1:])])
        else:
            seen = attend(q, k, v, phases, c, pool, lowest)
        x = x + product(c, weights, seen, layer + "attn.proj", stored, pool)
        value = normalized(x, layer + "norm2")
        if c.window:
            gate, up = (product(c, weights, value, layer + "mlp." + part + "_proj", stored, pool) for part in ("gate", "up"))
            x = x + product(c, weights, gate / (1 + np.exp(-gate)) * up, layer + "mlp.down_proj", stored, pool)
            continue
        prefix = layer + ("mlp.fc" if c.sections else "mlp.linear_fc")
        inner = product(c, weights, value, prefix + "1", stored, pool)
        if c.sections:
            inner /= 1 + np.exp(-1.702 * inner)
        else:
            cube = inner * inner * inner if single else inner**3
            inner *= .5 * (1 + np.tanh(math.sqrt(2/math.pi) * (inner + .044715 * cube)))
            del cube
        x = x + product(c, weights, inner, prefix + "2", stored, pool)
        if i in c.deepstack:
            extra.append(merge(x, EYE + f"deepstack_merger_list.{c.deepstack.index(i)}.", True))
    final = merge(x, EYE + "merger.", False)
    if c.window:
        return final[reverse]
    return np.hstack([final, *extra]) if extra else final


def run(c, weights, pool, encoder, shared=None, compute=None):
    compute = compute or reference
    results = []
    shapes = grids(c.cells)
    if c.window and c.cells >= 25 and (5, 5) not in shapes:
        shapes.append((5, 5))  # Partial windows on both axes at once.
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
        check(not c.tail or np.array_equal(rows[:, -c.tail:], places), "places of the tokens", label)
        # Only the independent raster calculation is common to the signatures.
        key = height, width
        if shared is not None and key in shared:
            original, predicted, lowest = shared[key]
        else:
            original = measured(c, weights, rgb, pool, compute)
            lowest = []
            predicted = compute(c, weights, rgb, True, pool, lowest=lowest)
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
    products = {op.inputs[0]: op for op in graph.operators if op.kind == "BATCH_MATMUL" and not op.option(1, "?") and not op.option(0, "?")}
    sums = {tuple(op.inputs): op.outputs[0] for op in graph.operators if op.kind == "ADD" and not op.option(0, "b")}
    slices = {}
    for op in graph.operators:
        if op.kind == "SLICE":
            slices.setdefault(op.inputs[0], []).append(op.outputs[0])
    used = set(graph.outputs)
    for op in reversed(graph.operators):
        if used.intersection(op.outputs):
            used.update(op.inputs)
    joins = {tuple(op.inputs) for op in graph.operators if op.kind == "CONCATENATION" and op.option(0) == 2 and op.outputs[0] in used}

    def whole(tensor, axis, start, count, length):
        if count == length:
            return tensor
        cut = made.get(tensor)
        begin = [0]*4
        begin[axis] = start
        check(cut and cut.kind == "SLICE" and cut.inputs[0].shape[axis] == length
              and cut.inputs[1].values().tolist() == begin and tuple(cut.inputs[2].values()) == tensor.shape,
              "encoder attention slice", label)
        return cut.inputs[0]

    offsets = {}
    pieces = set()
    masks = set()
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
        local = c.window and layers not in c.full
        n = 4*c.window**2 if local else 4*c.cells
        batch = c.windows if local else 1
        score = made.get(op.inputs[0])
        if not inside or local:
            check(score and score.kind == "ADD" and not score.option(0, "b")
                  and score.inputs[1].shape == (batch, 1, 1, n), "encoder attention mask", label)
            masks.add(score.inputs[1])
            score = made.get(score.inputs[0])
        width = c.head + (4 if inside and not local else 0)
        split = score and score.kind == "CONCATENATION"
        if split:
            check(score.option(0) == 3 and not score.option(1, "b"), "encoder score join", label)
        scores = [made.get(t) for t in score.inputs] if split else [score]
        shares = slices.get(result, []) if split else [result]
        check(len(shares) == len(scores) > 0, "encoder probability slices", label)
        # Each column of the joined scores must weight the value at the same position.
        start, total = 0, None
        for product, share in zip(scores, shares):
            check(product and product.kind == "BATCH_MATMUL" and product.option(1, "?") and not product.option(0, "?"),
                  "encoder score product", label)
            part, key = product.inputs
            check(len(part.shape) == len(key.shape) == 4, "encoder score product", label)
            rows, count = part.shape[2], key.shape[2]
            check(rows > 0 and count > 0 and part.shape == (batch, c.heads, rows, width) and key.shape == (batch, c.heads, count, width)
                  and result.shape == (batch, c.heads, rows, n)
                  and product.outputs[0].shape == share.shape == (*result.shape[:3], count)
                  and whole(share, 3, start, count, n) is result, "encoder attention columns", label)
            value = products.get(share)
            check(value and value.inputs[1].shape == (batch, c.heads, count, c.head), "encoder attention values", label)
            sources = (whole(part, 2, queries, rows, n), whole(key, 2, start, count, n), whole(value.inputs[1], 2, start, count, n))
            if not start:
                query = part
                if not queries:
                    shared, collected = sources, []
            check(part is query and sources == shared and len(set(sources)) == 3, "encoder attention keys and values", label)
            term = value.outputs[0]
            total = term if total is None else sums.get((total, term))
            check(total and total.shape == (*result.shape[:3], c.head), "encoder attention sum", label)
            start += count
        check(start == n, "encoder attention columns", label)
        collected.append(total)
        queries += rows
        if queries == n:
            check(tuple(collected) in joins, "encoder join order for attention rows", label)
            queries = 0
            layers += 1
    check(not any(offsets.values()) and not queries and layers == c.layers, "encoder missing rows", label)
    expected = int(not inside and (not c.window or bool(c.full))) + int(bool(c.window) and len(c.full) < c.layers)
    check(len(masks) == expected, "encoder attention mask", label)
    # A product can reuse its neighbour's rows even when every slice starts in the right place.
    check(pieces <= used, "unused encoder slice", label)


def verify(c, weights, paths, threads, compute=None):
    """`compute` is the plain calculation of an encoder of another kind."""
    names, sizes = zip(*c.graphs())
    if TILED.intersection(c.forms):
        paths = tuple(paths)
        model = Model(Source(paths[0]))
        for name, size in zip(names, sizes, strict=True):
            check_tiles(size, model.signature(name).graph)

    def check_all(pool, *encoders):
        shared = {} if len(sizes) > 1 else None
        return [row for size, encoder in zip(sizes, encoders, strict=True) for row in run(size, weights, pool, encoder, shared, compute)]

    return opened(paths, threads, check_all, names)

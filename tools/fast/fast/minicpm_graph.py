"""SigLIP in window order. Global attention is equivariant to this permutation."""
from dataclasses import replace
import math

import numpy as np

from . import picture_graph as pg
from .graph import BOOL, INT32, OP, Model, tfl
from .minicpm_eye import EYE, LAST, PATCH, TABLE, WINDOW
from .qwen_graph import gelu, layer_norm, projected, share, shifted, size


def matrix(c, weights, name):
    if name.endswith("qkv.weight"):
        if getattr(c, "joined", False):
            return weights[name] * share(c)[:, None]
        prefix = name.removesuffix("qkv.weight")
        return np.vstack([weights[prefix + k + "_proj.weight"] for k in "qkv"]) * share(c)[:, None]
    if name in ("resampler.attn.k", "resampler.attn.v"):
        return np.split(weights["resampler.attn.in_proj_weight"], 3)["qkv".index(name[-1])]
    if name == "resampler.proj":
        # The checkpoint multiplies on the right, whereas FULLY_CONNECTED takes rows.
        return weights[name].T
    x = weights[name]
    if name == PATCH + ".weight":
        return x.transpose(0, 2, 3, 1).reshape(c.hidden, -1)
    return x


def attention(g, c, weights, state, layer, batch, mask=None, scale=None):
    """The leading head axis includes all views or all local windows."""
    x = layer_norm(g, c, weights, state, layer + "layer_norm1")
    prefix = layer + "self_attn."
    if getattr(c, "joined", False):
        bias = weights[prefix + "qkv.bias"]
    else:
        bias = np.concatenate([weights[prefix + k + "_proj.bias"] for k in "qkv"])
    joined = shifted(g, pg.linear(g, x, prefix + "qkv.weight", 3*c.hidden), bias * share(c))
    n, h, d = g.shapes[x][1] // batch, c.heads, c.head
    heads = g.transpose(g.reshape(joined, [batch, n, 3*h, d]), [0, 2, 1, 3])
    q, k, v = (g.reshape(g.slice(heads, [0, i*h, 0, 0], [batch, h, n, d]), [1, batch*h, n, d]) for i in range(3))
    step = pg.textures.heads_per_group(batch*h, n, d + 4*isinstance(mask, tuple))
    out = pg.attend(g, c, q, k, v, mask, step)
    rows = g.transpose(g.reshape(out, [batch, h, n, d]), [0, 2, 1, 3])
    y = projected(g, c, weights, g.reshape(rows, g.shapes[x]), prefix + "out_proj", c.hidden)
    return residual(g, state, y, scale)


def residual(g, state, y, scale):
    if scale is not None:
        y = g.multiply(y, g.constant(scale, [1, 1, len(scale)]))
    return g.add(state, y)


def merge(g, c, weights, x, last):
    d, count = c.hidden, g.shapes[x][1] // 4
    prefix = LAST if last else WINDOW
    if not last:
        x = attention(g, c, weights, x, WINDOW, count)
        patches = g.reshape(x, [1, count, 4, d])
        skip = g.op(OP.MEAN, [patches, g.integers([2])], [1, count, d], options=tfl.ReducerOptionsT())
    cells = g.reshape(x, [1, count, 4*d])
    y = layer_norm(g, replace(c, epsilon=1e-6) if last else c, weights, cells, prefix + "pre_norm")
    y = projected(g, c, weights, y, prefix + "linear_1", 4*(d if last else c.inner))
    y = projected(g, c, weights, gelu(g, y, last), prefix + "linear_2", c.text if last else d)
    return y if last else g.add(y, skip)


def quadrants(g, images, count, side):
    """Split each RGB square into four contiguous smaller squares."""
    p = side // 2
    x = g.reshape(images, [2*count, p, 2, 3*p])
    return g.reshape(g.transpose(x, [0, 2, 1, 3]), [1, 4*count, 3*p*p])


def offsets(factor):
    # Outer window first, then the four patches of each inner window.
    y, x = np.indices((factor, factor))
    order = np.argsort(((y//2)*2 + x//2)*4 + 2*(y%2) + x%2, axis=None)
    return y.ravel()[order], x.ravel()[order]


def fractions(n, first=0):
    """CPU torch.arange with step 1/n rounds the start of each eight-float block."""
    i = np.arange(n-first)
    start = ((i//8*8 + first)/n).astype("f4")
    return (start + (i % 8)/n).astype("f4")


def buckets(side, length, resampler, tensor=False):
    # The window encoders divide indices, while the resampler uses a stepped range.
    if tensor:
        # 1/tgt_sizes is already float32 when torch.arange gets its step.
        step = float(np.float32(1/length))
        block, offset = np.divmod(np.arange(length), 8)
        coords = ((8*block*step).astype("f4") + offset*step).astype("f4")
    else:
        coords = fractions(length) if resampler else np.arange(length, dtype="f4") / length
    return np.searchsorted(fractions(side, 1), coords, side="right")


def axis(g, cell, count, offset, c, n):
    s = c.factor
    start = g.reshape(g.multiply(cell, pg.integer(g, s)), [1, 1, n, 1])
    pos = g.op(OP.ADD, [start, g.constant(offset, [1, 1, 1, s*s], INT32)], [1, 1, n, s*s], INT32)
    pos = g.reshape(pos, [1, n*s*s])
    pos = g.op(OP.MAXIMUM, [pos, pg.integer(g, 0)], g.shapes[pos], INT32)
    numerator = g.multiply(pos, pg.integer(g, c.side))
    length = g.multiply(count, pg.integer(g, s))
    ids = g.op(OP.FLOOR_DIV, [numerator, length], g.shapes[pos], INT32)
    # A boundary rounded above i/side sends an exact tie to the preceding bucket.
    # Subtracting one before integer division only changes exact multiples.
    if c.audio:
        return ids
    raised = fractions(c.side, 1) > np.arange(1, c.side, dtype="f4") / c.side
    if raised.any():
        fixes = g.constant(np.r_[False, raised], [c.side])
        correction = g.cast(g.gather(fixes, ids), INT32)
        ids = g.op(OP.FLOOR_DIV, [g.subtract(numerator, correction), length], g.shapes[pos], INT32)
    return ids


def learned(g, c, weights, n, axes):
    down, right = offsets(c.factor)
    if len(axes) == 2:
        h, w = axes
        y, x = np.indices((h, w)).reshape(2, -1, 1)
        def positions(index, length):
            if c.audio:
                return index*c.side // length
            return buckets(c.side, length, False)[index]

        row = positions(y*c.factor + down, h*c.factor)
        col = positions(x*c.factor + right, w*c.factor)
        return g.constant(weights[TABLE][row*c.side + col], [1, 1, h*w*c.factor**2, c.hidden])
    x, y, w, h = axes
    row, col = axis(g, y, h, down, c, n), axis(g, x, w, right, c, n)
    length = n*c.factor**2
    ids = g.reshape(g.add(g.multiply(row, pg.integer(g, c.side)), col), [length])
    table = g.constant(weights[TABLE], [c.side**2, c.hidden])
    # Keep the position table distinct from the decoder's token lookups.
    return g.reshape(g.gather(table, ids), [1, length, c.hidden])


def position_waves(height, width, dim):
    # The still-image temporal ID is -1, whose vector is zero even in the 3D resampler.
    y, x = np.indices((height, width), dtype="f4")
    rate = 1 / 10000**(np.arange(dim//4, dtype="f4") / (dim//4))
    return np.concatenate([f(axis[..., None]*rate) for axis in (x, y) for f in (np.sin, np.cos)], -1)


def learned_queries(c, weights, bias):
    """The projected queries are independent of the picture."""
    q = weights["resampler.query"].astype("f8")
    q -= q.mean(1, keepdims=True)
    q /= np.sqrt((q*q).mean(1, keepdims=True) + 1e-6)
    q = q*weights["resampler.ln_q.weight"] + weights["resampler.ln_q.bias"]
    q = (q @ weights["resampler.attn.in_proj_weight"][:c.text].T + bias) / math.sqrt(128)
    return q.reshape(c.queries, c.text//128, 128).transpose(1, 0, 2)


def cross_attention(g, c, weights, keys, values, n, batch):
    d, count, heads = c.text, c.queries, c.text//128
    biases = np.split(weights["resampler.attn.in_proj_bias"], 3)
    q = learned_queries(c, weights, biases[0])

    def project(x, part, bias):
        y = shifted(g, pg.linear(g, x, "resampler.attn." + part, d), bias)
        y = g.transpose(g.reshape(y, [batch, n, heads, 128]), [0, 2, 1, 3])
        return g.reshape(y, [1, batch*heads, n, 128])

    k, v = project(keys, "k", biases[1]), project(values, "v", biases[2])
    step = pg.textures.heads_per_group(batch*heads, max(n, count), 128)
    parts = []
    for i, (key, value) in enumerate(zip(pg.pieces(g, k, step), pg.pieces(g, v, step), strict=True)):
        size = g.shapes[key][1]
        rows = q[(i*step + np.arange(size)) % heads]
        # A GPU takes the constant on the right. Turn scores back before softmax.
        scores = g.product(key, g.constant(rows, [1, size, count, 128]))
        probs = g.softmax(g.transpose(scores, [0, 1, 3, 2]))
        parts.append(g.op(OP.BATCH_MATMUL, [probs, value], [1, size, count, 128], options=tfl.BatchMatMulOptionsT()))
    out = g.concat(parts, 1) if len(parts) > 1 else parts[0]
    out = g.transpose(g.reshape(out, [batch, heads, count, 128]), [0, 2, 1, 3])
    return projected(g, c, weights, g.reshape(out, [1, batch*count, d]), "resampler.attn.out_proj", d)


def resampler(g, c, weights, state, axes, batch):
    d, n = c.text, math.prod(axes)
    spec = replace(c, epsilon=1e-6)
    if c.hidden != d:
        state = pg.linear(g, state, "resampler.kv_proj.weight", d)
    values = layer_norm(g, spec, weights, state, "resampler.ln_kv")
    waves = g.constant(position_waves(*axes, d), [1, 1, n, d])
    keys = g.reshape(g.add(g.reshape(values, [1, batch, n, d]), waves), [1, batch*n, d])
    out = cross_attention(g, c, weights, keys, values, n, batch)
    return pg.linear(g, layer_norm(g, spec, weights, out, "resampler.ln_post"), "resampler.proj", d)


def tower(g, c, weights, images, axes, batch=1):
    if c.queries:
        # The resampler receives individual patches in raster order.
        h, w = axes
        ids = buckets(c.side, h, True, c.v26)[:, None]*c.side + buckets(c.side, w, True, c.v26)
        table = g.constant(weights[TABLE][ids], [1, 1, h*w, c.hidden])
        x = projected(g, c, weights, images, PATCH, c.hidden)
        x = g.reshape(g.add(g.reshape(x, [1, batch, h*w, c.hidden]), table), g.shapes[x])
        return resampler(g, c, weights, layers(g, c, weights, x, batch), axes, batch)

    count = g.shapes[images][1]
    if c.factor == 4:
        images = quadrants(g, images, count, 4*c.unit)
    patches = quadrants(g, images, count*c.factor**2//4, 2*c.unit)
    state = projected(g, c, weights, patches, PATCH, c.hidden)
    table = learned(g, c, weights, count, axes)
    by_view = g.reshape(state, [1, batch, g.shapes[table][-2], c.hidden])
    state = g.reshape(g.add(by_view, g.reshape(table, [1, 1, g.shapes[table][-2], c.hidden])), g.shapes[state])
    mask = None
    if len(axes) == 4:
        cell = axes[0]
        if c.factor == 4:
            cell = g.reshape(g.concat([g.reshape(cell, [1, count, 1])]*4, 2), [1, 4*count])
        mask = pg.padding(g, replace(c, cells=g.shapes[cell][1]), cell)
    return merge(g, c, weights, layers(g, c, weights, state, batch, mask, axes), True)


def layers(g, c, weights, state, batch, mask=None, axes=None):
    for i in range(c.layers):
        name = EYE + f"encoder.layers.{i}."
        state = attention(g, c, weights, state, name, batch, mask)
        norm = layer_norm(g, c, weights, state, name + "layer_norm2")
        inner = projected(g, c, weights, norm, name + "mlp.fc1", c.inner)
        state = g.add(state, projected(g, c, weights, gelu(g, inner, False), name + "mlp.fc2", c.hidden))
        if i == c.insert:
            state = merge(g, c, weights, state, False)
            if mask is not None:
                mask = pg.padding(g, c, axes[0])
    return layer_norm(g, c, weights, state, EYE + "post_layernorm")


def one_view(g, c, weights, marks, images, axes):
    x, y, w, h = axes
    n = c.cells
    count = g.multiply(w, h)
    rows = tower(g, c, weights, images, axes)
    marker = lambda i: g.constant(marks[i], [1, 1, c.text])
    features = g.concat([marker(0), rows, marker(1)], 1)
    index = g.constant(np.arange(n+2), [1, n+2], INT32)
    end = g.add(count, pg.integer(g, 1))
    last = g.op(OP.EQUAL, [index, end], [1, n+2], BOOL)
    # SELECT_V2 can broadcast the mask but needs both rows in full. Form
    # the closing row only where it is used, without storing n copies.
    mask = g.reshape(last, [1, n+2, 1])
    final = g.cast(mask)
    closing = g.op(OP.MUL, [final, marker(1)], g.shapes[features])
    features = g.select(mask, closing, features)
    if c.canvas:
        def column(values):
            return g.reshape(g.cast(values), [1, n+2, 1])

        def spatial(pos, extent):
            inside = g.concat([pg.integer(g, -1), pos, pg.integer(g, -1)], 1)
            return column(g.select(last, g.multiply(at_end, extent), inside))

        at_end = g.cast(last, INT32)
        longer = g.op(OP.MAXIMUM, [w, h], [1, 1], INT32)
        fewer = g.subtract(end, longer)
        hold = g.multiply(final, g.reshape(g.cast(fewer), [1, 1, 1]))
        offset = np.arange(n+2)
        if n == 2048:
            # Put one saved position on the opening mark to keep every index exact in half precision.
            offset[1:] -= 1
            hold = g.subtract(hold, final)
            hold = g.add(hold, g.constant(np.r_[1, np.zeros(n+1)], [1, n+2, 1]))
        features = g.concat([features, g.constant(offset, [1, n+2, 1]), spatial(y, h), spatial(x, w), hold], 2)
    return features, g.add(end, pg.integer(g, 1))


def encoder(c, weights, marks):
    model = Model()
    graphs = [one_size(model.graph(name), size, weights, marks) for name, size in c.graphs()]
    return pg.bound(graphs, c, weights, c.bits, matrix)


def one_size(g, c, weights, marks):
    from .minicpm_slices import sliced

    images = g.tensor([1, c.slots, c.pixels], name="images")
    xy = g.tensor([1, c.slots, 2], INT32, "positions_xy")
    x, y = (g.reshape(g.slice(xy, [0, 0, i], [1, c.cells, 1]), [1, c.cells]) for i in range(2))
    axes = x, y, size(g, x), size(g, y)
    pixels = g.slice(images, [0, 0, 0], [1, c.cells, c.pixels])
    features, length = (sliced if c.grid else one_view)(g, c, weights, marks, pixels, axes)
    if c.tokens < c.slots:
        shape = [1, c.slots-c.tokens, c.width]
        features = g.concat([features, g.constant(np.zeros(shape, "f4"), shape)], 1)
    indices = g.constant(np.arange(c.slots), [1, c.slots], INT32)
    mask = g.op(OP.LESS, [indices, length], [1, c.slots], BOOL)
    if g.sub.name != "serving_default":
        features = g.reshape(features, [1, c.groups, c.cells, c.width])
    return pg.signed(g, {"images": images, "positions_xy": xy}, {"features": features, "mask": mask})


def adapter(c):
    if c.groups == 2:
        return pg.output_rows(c.cells, c.width, c.graphs()[-1][0])
    model = Model()
    g = model.graph(c.graphs()[-1][0])
    x = g.tensor([1, c.groups, c.cells, c.width], name="args_0")
    pg.signed(g, {"args_0": x}, {"output_0": g.reshape(x, [1, c.slots, c.width])})
    return model.serialize()


def statistics(model):
    result = []
    for signature in model.signatureDefs:
        sub = model.subgraphs[signature.subgraphIndex]
        sizes = [math.prod(map(int, sub.tensors[i].shape)) for op in sub.operators
                 if model.operatorCodes[op.opcodeIndex].builtinCode != OP.DEQUANTIZE for i in op.outputs]
        result.append(dict(operators=len(sub.operators), largest_bytes=4*max(sizes)))
    return result

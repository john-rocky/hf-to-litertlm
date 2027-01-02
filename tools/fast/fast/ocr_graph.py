"""A fixed RGB page goes in. The rows for the decoder come out."""
from dataclasses import replace
from math import prod

import numpy as np

from . import operators, picture_graph as pg
from .graph import INT32, OP, Model, filled, frequencies, tfl
from .ocr_eye import SAM, CLIP, PATCH, POSITIONS, CLASS, LINE, END, PROJECT, absolute, relative, fit, cubic
from .ocr_eye import OVERVIEW, QKV, QUERY_LAYERS, QUERY_NORM, TILE, QueryVision
from .qwen_graph import gelu, layer_norm, projected, shifted


class Filters(pg.Bound):
    """Store each convolution like a matrix, with one scale per output channel."""

    def bind(self, graph, tensor, name):
        shape = tensor.shape
        if len(shape) != 4:
            return super().bind(graph, tensor, name)
        tensor.shape = np.array([shape[0], prod(shape[1:])], "<i4")
        super().bind(graph, tensor, name)
        # Restore both sides of the DEQUANTIZE added by the binder.
        tensor.shape = graph.tensors[-1].shape = shape


def matrix(c, weights, name):
    if name.endswith(JOINT):
        return joint(c, weights, name.removesuffix(JOINT), ".weight")
    x = weights[name]
    return x.transpose(0, 2, 3, 1).reshape(len(x), -1) if x.ndim == 4 else x


def pad(g, x, top, bottom, left, right):
    b, h, w, d = g.shapes[x]
    if not any((top, bottom, left, right)):
        return x
    pads = g.constant([[0, 0], [top, bottom], [left, right], [0, 0]], [4, 2], INT32)
    return g.op(OP.PAD, [x, pads], [b, h+top+bottom, w+left+right, d])


def blocks(g, x, side):
    """Exchange the two middle axes, with each strip of a block as one channel group."""
    b, h, w, d = g.shapes[x]
    rows = g.reshape(x, [b*h//side, side, w//side, side*d])
    return g.reshape(g.transpose(rows, [0, 2, 1, 3]), [b*h*w//side**2, side, side, d])


def raster(g, x, b, h, w):
    _, side, _, d = g.shapes[x]
    tiles = g.reshape(x, [b*h//side, w//side, side, side*d])
    return g.reshape(g.transpose(tiles, [0, 2, 1, 3]), [b, h, w, d])


def conv(g, weights, x, name, width, kernel, stride):
    b, h, w, d = g.shapes[x]
    if kernel == 3:
        # PyTorch starts the stride at -1. SAME starts at zero on even inputs.
        x = pad(g, x, 1, int(stride == 1), 1, int(stride == 1))
    weight = g.weight(name + ".weight", [width, kernel, kernel, d])
    bias = g.constant(weights[PATCH + ".bias"] if name == PATCH else np.zeros(width), [width])
    options = filled(tfl.Conv2DOptionsT(), padding=tfl.Padding.VALID, strideH=stride, strideW=stride,
                     dilationHFactor=1, dilationWFactor=1)
    return g.op(OP.CONV_2D, [x, weight, bias], [b, h//stride, w//stride, width], options=options)


def axis_scores(g, q, table, side, horizontal):
    """One matrix per query coordinate. All heads and the other coordinate share it."""
    _, heads, n, d = g.shapes[q]
    index = np.arange(side)
    rows = relative(table, side)[index[:, None]-index+side-1]
    bank = g.constant(rows, [1, side, side, d])
    values = g.reshape(q, [heads, side, side, d])
    order = [2, 0, 1, 3] if horizontal else [1, 0, 2, 3]
    x = g.reshape(g.transpose(values, order), [1, side, heads*side, d])
    scores = g.reshape(g.product(x, bank), [side, heads, side, side])
    scores = g.transpose(scores, [1, 2, 0, 3] if horizontal else order)
    return g.reshape(scores, [1, heads, n, side])


def query_rows(count, n, forms):
    """Align the slices to four queries without crossing the map budget."""
    if pg.map_rows(count, n, forms) >= n:
        return n
    limit = next((v for k, v in pg.MAP_LIMITS.items() if k in forms), pg.LARGEST_MAP)
    capacity = max(4, limit//(count*n*4)*4)
    slices = -(-n//capacity)
    return -(-n//(4*slices))*4


def attention(g, c, weights, x, name, heads, side=0):
    b, n, width = g.shapes[x]
    d, count = width//heads, b*heads
    qkv = projected(g, c, weights, x, name + (".qkv" if side else ".qkv_proj"), 3*width)
    joined = g.transpose(g.reshape(qkv, [b, n, 3*heads, d]), [0, 2, 1, 3])
    q, k, v = (g.reshape(g.slice(joined, [0, i*heads, 0, 0], [b, heads, n, d]), [1, count, n, d]) for i in range(3))
    # Compute the relative terms once on unscaled queries and cut them
    # alongside q, k and v. Only heads and query rows are independent.
    along = [axis_scores(g, q, weights[name+".rel_pos_"+a], side, a == "w") for a in "hw"] if side else []
    k = g.multiply(k, g.number(d**-.5, [1]*4))
    group = pg.textures.heads_per_group(count, n, d)
    step = query_rows(group, n, c.forms)
    out = pg.grouped(g, group, lambda *args: attended(g, side, step, *args), q, k, v, *along)
    result = g.reshape(out, [b, heads, n, d])
    joined = g.reshape(g.transpose(result, [0, 2, 1, 3]), [1, b*n, width])
    return projected(g, c, weights, joined, name + (".proj" if side else ".out_proj"), width)


def attended(g, side, step, q, k, v, *along):
    _, count, n, d = g.shapes[q]

    def cut(t, start, rows):
        return t if rows == n else g.slice(t, [0, 0, start, 0], [1, count, rows, g.shapes[t][-1]])

    parts = []
    for start in range(0, n, step):
        rows = min(step, n-start)
        scores = g.product(cut(q, start, rows), k)
        if side:
            height, width_scores = (cut(t, start, rows) for t in along)
            grid = g.reshape(scores, [count, rows, side, side])
            grid = g.add(grid, g.reshape(height, [count, rows, side, 1]))
            grid = g.add(grid, g.reshape(width_scores, [count, rows, 1, side]))
            scores = g.reshape(grid, [1, count, rows, n])
        parts.append(g.op(OP.BATCH_MATMUL, [g.softmax(scores), v], [1, count, rows, d], options=tfl.BatchMatMulOptionsT()))
    return parts[0] if len(parts) == 1 else g.concat(parts, 2)


def sam(g, c, weights, pixels):
    d = c.hidden
    image = conv(g, weights, pixels, PATCH, d, 16, 16)
    b, n, _, _ = g.shapes[image]
    pos = absolute(weights[SAM+"pos_embed"][0], n)
    x = g.reshape(g.add(image, g.constant(pos, [1, n, n, d])), [1, b*n*n, d])
    for i in range(c.layers):
        p = SAM + f"blocks.{i}."
        y = layer_norm(g, c, weights, x, p+"norm1")
        local = i not in c.global_layers
        side = c.window if local else n
        extra = -n % side
        if local:
            y = pad(g, g.reshape(y, [b, n, n, d]), 0, extra, 0, extra)
            y = blocks(g, y, side)
        batch = b*((n+extra)//side)**2
        y = attention(g, c, weights, g.reshape(y, [batch, side**2, d]), p+"attn", c.heads, side)
        if local:
            y = raster(g, g.reshape(y, [batch, side, side, d]), b, n+extra, n+extra)
            if extra:
                y = g.slice(y, [0]*4, [b, n, n, d])
        x = g.add(x, g.reshape(y, [1, b*n*n, d]))
        y = layer_norm(g, c, weights, x, p+"norm2")
        y = projected(g, c, weights, y, p+"mlp.lin1", 4*d)
        x = g.add(x, projected(g, c, weights, gelu(g, y, True), p+"mlp.lin2", d))
    x = g.reshape(x, [b, n, n, d])
    for i in (0, 2):
        x = conv(g, weights, x, SAM+f"neck.{i}", c.neck, i+1, 1)
        y = layer_norm(g, c, weights, g.reshape(x, [1, b*n*n, c.neck]), SAM+f"neck.{i+1}")
        x = g.reshape(y, g.shapes[x])
    x = conv(g, weights, x, SAM+"net_2", c.middle, 3, 2)
    return conv(g, weights, x, SAM+"net_3", c.clip, 3, 2)


def view(g, c, weights, pixels):
    cells = sam(g, c, weights, pixels)
    c = replace(c, epsilon=1e-5)
    b, side, _, d = g.shapes[cells]
    n = side**2+1
    table = weights[POSITIONS]
    body = absolute(table[1:].reshape(c.size//64, c.size//64, d), side)
    pos = np.vstack([table[:1], body.reshape(-1, d)])
    first = g.constant(np.tile(weights[CLASS], (b, 1)), [b, 1, d])
    x = g.concat([first, g.reshape(cells, [b, n-1, d])], 1)
    x = g.add(x, g.constant(pos, [1, n, d]))
    x = layer_norm(g, c, weights, g.reshape(x, [1, b*n, d]), CLIP+"pre_layrnorm")
    for i in range(c.clip_layers):
        p = CLIP + f"transformer.layers.{i}."
        y = layer_norm(g, c, weights, x, p+"layer_norm1")
        x = g.add(x, attention(g, c, weights, g.reshape(y, [b, n, d]), p+"self_attn", c.clip_heads))
        y = layer_norm(g, c, weights, x, p+"layer_norm2")
        y = projected(g, c, weights, y, p+"mlp.fc1", 4*d)
        y = g.multiply(y, g.each(OP.LOGISTIC, g.multiply(y, g.number(1.702, [1]*3))))
        x = g.add(x, projected(g, c, weights, y, p+"mlp.fc2", d))
    x = g.slice(g.reshape(x, [b, n, d]), [0, 1, 0], [b, n-1, d])
    both = g.concat([x, g.reshape(cells, [b, n-1, d])], 2)
    result = projected(g, c, weights, both, PROJECT+"layers", c.text)
    return g.reshape(result, [b, side, side, c.text])


def lines(g, weights, x, key=LINE):
    _, h, w, d = g.shapes[x]
    newline = g.constant(np.tile(weights[key], (h, 1)), [1, h, 1, d])
    return g.reshape(g.concat([x, newline], 2), [1, h*(w+1), d])


def small(g, c, x):
    h, w, top, left = fit(c)
    # Two fixed banks of antialiased filters. Keep fractional pixels between passes.
    def resize(y, rows, source, target):
        table = g.constant(cubic(source, target), [target, source])
        z = g.linear(g.reshape(y, [1, rows*3, source]), table)
        z = g.op(OP.MINIMUM, [g.each(OP.RELU, z), g.number(1, [1]*3)], g.shapes[z])
        return g.reshape(z, [1, rows, 3, target])

    height, width = c.image
    y = resize(g.transpose(x, [0, 1, 3, 2]), height, width, w)
    y = resize(g.transpose(y, [0, 3, 2, 1]), w, height, h)
    y = g.transpose(y, [0, 3, 1, 2])
    if top or left:
        grey = g.number(127/255, [1]*4)
        y = g.add(pad(g, g.subtract(y, grey), top, c.size-h-top, left, c.size-w-left), grey)
    return y


def build(c, weights):
    g = Model().graph("serving_default")
    images = g.tensor([1, *c.image, 3], name="images")
    if isinstance(c, QueryVision):
        return build_queries(g, c, weights, images)
    if not c.clip_layers:
        x = g.subtract(images, g.constant(c.mean, [1, 1, 1, 3]))
        x = g.multiply(x, g.constant(1/np.array(c.std), [1, 1, 1, 3]))
        cells = g.reshape(sam(g, c, weights, x), [1, c.slots, c.text])
        features = projected(g, c, weights, cells, PROJECT+"layers", c.text)
        return pg.signed(g, {"images": images}, {"features": features})
    rows = []

    def normalized(x):
        return g.subtract(g.multiply(x, g.number(2, [1]*4)), g.number(1, [1]*4))

    page = images
    h, w = c.grid
    if h:
        grid = g.slice(images, [0]*4, [1, h*c.tile, w*c.tile, 3]) if c.prepared else images
        tiles = view(g, c, weights, normalized(blocks(g, grid, c.tile)))
        side = c.tile//64
        rows.append(lines(g, weights, raster(g, tiles, 1, h*side, w*side)))
        page = g.slice(images, [0, h*c.tile, 0, 0], [1, c.size, c.size, 3]) if c.prepared else small(g, c, images)
    rows.append(lines(g, weights, view(g, c, weights, normalized(page))))
    rows.append(g.constant(weights[END], [1, 1, c.text]))
    return pg.signed(g, {"images": images}, {"features": g.concat(rows, 1)})


def encoder(c, weights):
    g = build(c, weights)
    matrices = {}
    for name, i in g.weights.items():
        rows, *rest = g.shapes[i]
        matrices[name] = pg.Projection(c, name, (rows, prod(rest)), weights, c.bits, matrix)
    return Filters(g.model.serialize(), matrices, inline=True)


def costs(c):
    """Count the main graph, including casts. Assume distinct live buffers and no backend copies."""
    class Empty:
        def __init__(self):
            self.shapes = dict(c.shapes())

        def __getitem__(self, name):
            return np.zeros(self.shapes[name], "f4")

    g = build(c, Empty())
    last = {i: k for k, op in enumerate(g.sub.operators) for i in op.inputs}
    ports = set(g.sub.inputs) | set(g.sub.outputs)
    live = peak = sum(prod(g.shapes[i])*4 for i in ports)
    largest = max(prod(g.shapes[i])*4 for i in ports)
    scores = 0
    for k, op in enumerate(g.sub.operators):
        out = op.outputs[0]
        size = prod(g.shapes[out])*4
        largest = max(largest, size)
        if g.model.schema.operatorCodes[op.opcodeIndex].builtinCode == OP.SOFTMAX:
            scores = max(scores, size)
        if out not in ports:
            live += size
        peak = max(peak, live)
        for i in set(op.inputs):
            if i >= 0 and last[i] == k and i not in ports and not g.sub.tensors[i].buffer and i not in g.weights.values():
                live -= prod(g.shapes[i])*4
    values = sum(prod(g.shapes[i]) for i in g.weights.values())
    scales = sum(g.shapes[i][0]*12 for i in g.weights.values()) if c.bits == 8 else 0
    # Zero constants may coincide here. Count learned rows and tables separately.
    stored = values*c.bits//8 + scales + sum(prod(shape)*4 for name, shape in c.shapes()
                                            if name not in g.weights and "patch_embedding" not in name and not name.endswith(PARTS))
    if isinstance(c, QueryVision):
        stored += 4*sum(table_sizes(c, n, c.views.count(n)) for n in set(c.views))
    for n in ([c.size//16, c.tile//16] if c.grid[0] else [c.size//16]):
        for i in range(c.layers):
            side = n if i in c.global_layers else c.window
            stored += 8*side**2*(c.hidden//c.heads)
    if c.grid[0] and not c.prepared:
        stored += sum(4*a*b for a, b in set(zip(c.image, fit(c)[:2])))
    return dict(operators=len(g.sub.operators)+len(g.weights), largest_bytes=largest, attention_bytes=scores,
                live_bytes=peak, matrix_values=values, stored_bytes=stored, expanded_bytes=4*values,
                estimated_bytes=stored+peak+4*values)


# DeepSeek-OCR-2: behind SAM, a decoder of the Qwen2 kind reads the cells of a view and one learned query for each of them.
JOINT = "self_attn.qkv"
PARTS = tuple(f".{name}.weight" for name in QKV)


def joint(c, weights, prefix, kind):
    """The rows for q, k and v as one matrix, or one bias. Those of q carry the factor of the scores."""
    q, *others = (weights[prefix + "self_attn." + name + kind] for name in QKV)
    return np.concatenate([q*np.float32(c.head**-.5), *others])


def visible(n):
    """Which keys a row reads, for n cells and the n queries behind them. A cell reads every cell and no query.
    A query reads every cell, itself and the queries before it."""
    row, key = np.indices((2*n, 2*n))
    return (key < n) | (row >= n) & (key <= row)


def query_tables(g, c, n):
    """The turns of 2 n places, and the mask for the query heads that share a key head, one below the other."""
    angle = np.tile(np.arange(2*n)[:, None]*frequencies(c.theta, c.head).astype("f8"), 2)
    sign = np.repeat([-1, 1], c.head//2)  # pg.rotate then needs no negation
    cos, sin = (g.constant(x, [1, 1, 2*n, c.head]) for x in (np.cos(angle), np.sin(angle)*sign))
    each = c.query_heads // c.key_heads
    mask = np.where(visible(n), 0, -10000)
    return cos, sin, g.constant(np.tile(mask, (each, 1)), [1, 1, each*2*n, 2*n])


def table_sizes(c, n, views):
    """The numbers in the constants of query_tables, and the copies of the queries for every view but the first."""
    return 2*2*n*c.head + c.query_heads//c.key_heads*(2*n)**2 + (views-1)*n*c.clip


def query_attention(g, c, weights, x, layer, tables):
    cos, sin, mask = tables
    n, d, h, k = g.shapes[cos][2], c.head, c.query_heads, c.key_heads
    views = g.shapes[x][1] // n
    rows = shifted(g, pg.linear(g, x, layer + JOINT, (h+2*k)*d), joint(c, weights, layer, ".bias"))
    rows = g.transpose(g.reshape(rows, [views, n, h+2*k, d]), [0, 2, 1, 3])

    def heads(start, count):
        return g.reshape(g.slice(rows, [0, start, 0, 0], [views, count, n, d]), [1, views*count, n, d])

    q, key, value = heads(0, h), heads(h, k), heads(h+k, k)
    q, key = (pg.rotate(g, t, cos, sin, True) for t in (q, key))
    # A key head stands for h / k query heads in a row. Their rows make one product with it, so k and v are not copied.
    q = g.reshape(q, [1, views*k, h//k*n, d])

    def attended(q, key, value):
        scores = g.add(g.product(q, key), mask)
        return g.op(OP.BATCH_MATMUL, [g.softmax(scores), value], g.shapes[q], options=tfl.BatchMatMulOptionsT())

    out = pg.grouped(g, pg.textures.heads_per_group(views*k, n, d), attended, q, key, value)
    out = g.transpose(g.reshape(out, [views, h, n, d]), [0, 2, 1, 3])
    return pg.linear(g, g.reshape(out, [1, views*n, h*d]), layer + "self_attn.o_proj.weight", c.clip)


def queried(g, c, weights, cells):
    """Each view by itself. Its rows are numbered from the first cell to the last query."""
    views, side, _, d = g.shapes[cells]
    n = side**2
    table = weights[OVERVIEW if side == c.size//64 else TILE]
    x = g.concat([g.reshape(cells, [views, n, d]), g.constant(np.tile(table, (views, 1)), [views, n, d])], 1)
    x = g.reshape(x, [1, 2*views*n, d])
    tables = query_tables(g, c, n)
    for i in range(c.query_layers):
        p = QUERY_LAYERS + f"{i}."
        y = pg.norm(g, x, weights[p+"input_layernorm.weight"], c.epsilon)
        x = g.add(x, query_attention(g, c, weights, y, p, tables))
        y = pg.norm(g, x, weights[p+"post_attention_layernorm.weight"], c.epsilon)
        gate, up = (pg.linear(g, y, p+f"mlp.{name}_proj.weight", c.query_inner) for name in ("gate", "up"))
        y = g.multiply(operators.activated(g, gate, "silu"), up)
        x = g.add(x, pg.linear(g, y, p+"mlp.down_proj.weight", d))
    x = g.slice(g.reshape(x, [views, 2*n, d]), [0, n, 0], [views, n, d])
    x = pg.norm(g, g.reshape(x, [1, views*n, d]), weights[QUERY_NORM], c.epsilon)
    return projected(g, c, weights, x, PROJECT+"layers", c.text)


def build_queries(g, c, weights, images):
    """The rows of the tiles from left to right and from top to bottom, those of the overview, and the separator."""
    def view(pixels):
        x = g.subtract(g.multiply(pixels, g.number(2, [1]*4)), g.number(1, [1]*4))
        return queried(g, c, weights, sam(g, c, weights, x))

    rows, page = [], images
    h, w = c.grid
    if h:
        grid = g.slice(images, [0]*4, [1, h*c.tile, w*c.tile, 3]) if c.prepared else images
        rows.append(view(blocks(g, grid, c.tile)))
        page = g.slice(images, [0, h*c.tile, 0, 0], [1, c.size, c.size, 3]) if c.prepared else small(g, c, images)
    rows += [view(page), g.constant(weights[END], [1, 1, c.text])]
    return pg.signed(g, {"images": images}, {"features": g.concat(rows, 1)})

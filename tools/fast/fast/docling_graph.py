"""Encode one fixed RGB page as a run of embeddings with optional layer additions."""
from dataclasses import replace
from math import prod

import numpy as np

from . import minicpm_graph, phi3_eye, phi3_graph, picture_graph as pg
from .docling_eye import COARSE, CONNECT, EYE, PATCH, PROJECTION, TABLE
from .graph import Model, OP, filled, tfl
from .llava_eye import LINE, PROJECT
from .ocr_eye import cubic
from .ocr_graph import blocks, lines, raster
from .qwen_graph import gelu, layer_norm, projected

# Twelve 1024-patch tiles fit the larger tower's feed-forward output in 256 MiB.
BATCH = 12


def matrix(c, weights, name):
    if name == PATCH + ".weight":
        return weights[name].transpose(0, 2, 3, 1).reshape(c.hidden, -1)
    return minicpm_graph.matrix(c, weights, name)


def lanczos(source, target):
    """Pillow resample 1 uses a three-lobe Lanczos filter."""
    scale = source / target
    x = (np.arange(source)+.5 - (np.arange(target)[:, None]+.5)*scale) / scale
    taps = np.where(abs(x) < 3, np.sinc(x)*np.sinc(x/3), 0.)
    return taps / taps.sum(1, keepdims=True)


def resize(g, x, size, kernel):
    """Reduce the last axis like PIL, writing bytes between the two passes."""
    source = g.shapes[x][-1]
    if source == size:
        return x
    # Split the 22 fractional bits of a filter. A single float dot product
    # loses low bits near half a byte and can round to the wrong neighbour.
    taps = np.rint(kernel(source, size)*2**22)/2**22
    high = np.rint(taps*4096)/4096
    table = g.constant(np.vstack((high, taps-high)), [2*size, source])
    shape = g.shapes[x][:-1] + [size]
    both = g.linear(x, table)
    a, b = (g.slice(both, [0, 0, 0, i], shape) for i in (0, size))
    base = g.each(OP.FLOOR, a)
    fraction = g.add(g.subtract(a, base), b)
    nearest = g.each(OP.FLOOR, g.add(fraction, g.number(.5, [1]*4)))
    byte = g.each(OP.RELU, g.add(base, nearest))
    return g.op(OP.MINIMUM, [byte, g.number(255, [1]*4)], shape)


def tiles(g, c, images):
    if c.views == 1:
        return images
    if c.grid == (1, 1) and not isinstance(c, phi3_eye.Vision):
        # The input already has the overview's size.
        return g.concat([images, images], 0)
    if c.prepared:
        h, w = (n*c.size for n in c.grid)
        grid = g.slice(images, [0]*4, [1, h, w, 3])
        thumb = g.slice(images, [0, h, 0, 0], [1, c.size, c.size, 3])
        return g.concat([blocks(g, grid, c.size), thumb], 0)
    detail = blocks(g, images, c.size)
    if c.views == prod(c.grid):
        return detail
    if isinstance(c, phi3_eye.Vision):
        return g.concat([detail, phi3_graph.overview(g, c, images)], 0)
    x = g.multiply(images, g.number(255, [1]*4))
    # Pillow reduces height first when the canvas is at least twice as tall as wide.
    kernel = lanczos if c.idefics else cubic
    tall = c.grid[0] >= 2*c.grid[1]
    x = resize(g, g.transpose(x, [0, 2, 3, 1] if tall else [0, 1, 3, 2]), c.size, kernel)
    x = resize(g, g.transpose(x, [0, 3, 2, 1]), c.size, kernel)
    x = g.transpose(x, [0, 1, 3, 2] if tall else [0, 3, 1, 2])
    thumb = g.multiply(x, g.number(1/255, [1]*4))
    return g.concat([detail, thumb], 0)


def patches(g, c, weights, tiles):
    count = g.shapes[tiles][0]
    # A valid convolution drops the last six rows and columns at 384/14.
    used = c.patch*c.side
    if used != c.size:
        tiles = g.slice(tiles, [0]*4, [count, used, used, 3])
    x = g.subtract(tiles, g.constant(c.mean, [1, 1, 1, 3]))
    x = g.multiply(x, g.constant(1/np.array(c.std), [1, 1, 1, 3]))
    x = g.reshape(blocks(g, x, c.patch), [1, count*c.side**2, 3*c.patch**2])
    x = pg.linear(g, x, PATCH + ".weight", c.hidden)
    views = g.reshape(x, [1, count, c.side**2, c.hidden])
    if c.has_class:
        table = weights[TABLE].reshape(-1, c.hidden)
        first = weights[EYE+"embeddings.class_embedding"].reshape(1, c.hidden) + table[:1]
        cls = g.constant(np.tile(first, (count, 1)), [1, count, 1, c.hidden])
        table = table[1:] if c.llava else table[1:] + weights[PATCH+".bias"]
        views = g.add(views, g.constant(table, [1, 1, *table.shape]))
        return g.reshape(g.concat([cls, views], 2), [1, count*(c.side**2+1), c.hidden])
    table = weights[TABLE] + weights[PATCH + ".bias"]
    return g.reshape(g.add(views, g.constant(table, [1, 1, *table.shape])), g.shapes[x])


def shuffle(g, c, x):
    count = g.shapes[x][1] // c.side**2
    grid = g.reshape(x, [count, c.side, c.side, c.hidden])
    return g.reshape(blocks(g, grid, c.factor), [1, count*c.cells, c.hidden*c.factor**2])


def positions(c):
    """The checkpoint rolls the two halves, so columns come first."""
    side = c.side//c.factor
    quarter = c.text//4
    angles = np.outer(np.arange(side), 10000.**(-np.arange(quarter)/quarter))
    axis = np.hstack((np.sin(angles), np.cos(angles)))
    return np.hstack((np.tile(axis, (side, 1)), np.repeat(axis, side, axis=0)))


def merge(g, c, weights, x, index):
    name = COARSE + f"deepstack_mergers.{index}."
    x = layer_norm(g, c, weights, shuffle(g, c, x), name+"layer_norm")
    x = projected(g, c, weights, x, name+"linear_1", c.text)
    return projected(g, c, weights, gelu(g, x, True), name+"linear_2", c.text)


def main(g, c, weights, x, count):
    x = layer_norm(g, c, weights, x, CONNECT+"ln_in")
    x = pg.linear(g, shuffle(g, c, x), COARSE+"projection.weight", c.text)
    table = g.constant(positions(c), [1, 1, c.cells, c.text])
    x = g.reshape(g.add(g.reshape(x, [1, count, c.cells, c.text]), table), g.shapes[x])
    x = layer_norm(g, c, weights, x, CONNECT+"ln_mid")
    x = pg.linear(g, gelu(g, x, True), CONNECT+"mlp_fc2.weight", c.text)
    x = layer_norm(g, c, weights, x, CONNECT+"ln_out")
    # read_hf already applies this factor to the words, including tile marks.
    return g.multiply(x, g.number(c.multiplier, [1]*3))


def tower(g, c, weights, tiles):
    count = g.shapes[tiles][0]
    # The connector uses LayerNorm's default epsilon, unlike the encoder.
    connector = replace(c, epsilon=1e-5)
    x = patches(g, c, weights, tiles)
    clip = c.llava and c.has_class
    scaled = c.has_class and not c.llava
    if clip:
        x = layer_norm(g, c, weights, x, EYE+"pre_layrnorm")
    extra = []
    for i in range(c.layers):
        name = EYE + f"encoder.layers.{i}."
        scale = weights[name+"ls1"] if scaled else None
        x = minicpm_graph.attention(g, c, weights, x, name, count, scale=scale)
        y = layer_norm(g, c, weights, x, name+"layer_norm2")
        y = projected(g, c, weights, y, name+"mlp.fc1", c.inner)
        if clip:
            y = g.multiply(y, g.each(OP.LOGISTIC, g.multiply(y, g.number(1.702, [1]*3))))
        else:
            y = gelu(g, y, c.has_class)
        y = projected(g, c, weights, y, name+"mlp.fc2", c.hidden)
        x = minicpm_graph.residual(g, x, y, weights[name+"ls2"] if scaled else None)
        if i in c.deepstack:
            extra.append(merge(g, connector, weights, x, len(extra)))
    if c.has_class:
        # Keep the class token through every attention, then drop one per view.
        n = c.side**2
        x = g.reshape(x, [1, count, n+1, c.hidden])
        x = g.slice(x, [0, 0, 1, 0], [1, count, n, c.hidden])
        x = g.reshape(x, [1, count*n, c.hidden])
    if isinstance(c, phi3_eye.Vision):
        return shuffle(g, c, x)
    if c.llava:
        # The selected hidden state precedes the vision model's final norm.
        x = projected(g, c, weights, x, PROJECT+"linear_1", c.text)
        return projected(g, c, weights, gelu(g, x, True), PROJECT+"linear_2", c.text)
    if c.has_class:
        x = shuffle(g, c, x)
        x = layer_norm(g, connector, weights, x, "mlp1.0")
        x = projected(g, c, weights, x, "mlp1.1", c.text)
        return projected(g, c, weights, gelu(g, x, True), "mlp1.3", c.text)
    x = layer_norm(g, c, weights, x, EYE+"post_layernorm")
    if c.idefics:
        return pg.linear(g, shuffle(g, c, x), PROJECTION, c.text)
    vectors = main(g, connector, weights, x, count)
    zeros = g.constant(np.zeros((count*c.cells, 4)), [1, count*c.cells, 4])
    return g.concat([vectors, *extra, zeros], 2)


def llava_rows(g, c, weights, vectors):
    """Move the last tile (the overview) in front of the joined detail rows."""
    if c.kind == "llava":
        return vectors
    count = c.views-1
    overview = g.slice(vectors, [0, count*c.cells, 0], [1, c.cells, c.text])
    detail = g.slice(vectors, [0, 0, 0], [1, count*c.cells, c.text])
    tiles = g.reshape(detail, [count, c.side, c.side, c.text])
    h, w = (n*c.side for n in c.grid)
    x = raster(g, tiles, 1, h, w)
    if c.detail != (h, w):
        # PyTorch interpolate(mode="bilinear") uses half-pixel centers.
        x = g.op(OP.RESIZE_BILINEAR, [x, g.integers(c.detail)], [1, *c.detail, c.text],
                 options=filled(tfl.ResizeBilinearOptionsT(), halfPixelCenters=True), version=3)
    return g.concat([overview, lines(g, weights, x, LINE)], 1)


def marked(g, c, vectors, marks):
    """Gather the rows in prompt order, with zeros behind the text of every mark."""
    if c.has_class:
        ends = [g.constant(marks[token], [1, 1, c.text]) for token in (c.page[0], c.page[-1])]
        return g.concat([ends[0], vectors, ends[1]], 1)
    bank = np.zeros((len(marks), c.width), "f4")
    bank[:, :c.text] = list(marks.values())
    start = c.cells*c.views
    ids = {token: start+i for i, token in enumerate(marks)}
    cells = iter(range(start))
    order = [next(cells) if token == c.image_id else ids[token] for token in c.page]
    all_rows = g.concat([vectors, g.constant(bank, [1, len(bank), c.width])], 1)
    return g.gather(all_rows, g.integers(order), 1)


def build(c, weights, marks):
    g = Model().graph("serving_default")
    images = g.tensor([1, *c.image, 3], name="images")
    views = tiles(g, c, images)
    parts = [tower(g, c, weights, part) for part in pg.pieces(g, views, BATCH, 0)]
    vectors = parts[0] if len(parts) == 1 else g.concat(parts, 1)
    if isinstance(c, phi3_eye.Vision):
        output = phi3_graph.project(g, c, weights, vectors)
    else:
        output = llava_rows(g, c, weights, vectors) if c.llava else marked(g, c, vectors, marks)
    return pg.signed(g, {"images": images}, {"features": output})


def encoder(c, weights, marks):
    return pg.bound([build(c, weights, marks)], c, weights, c.bits, matrix)


def memory(c):
    """Allow for two live maps and one batch of intermediate projections."""
    matrices = rows = constants = 0
    shapes = c.shapes(used=True) if c.llava else c.shapes()
    for name, shape in shapes:
        if len(shape) in (1, 3) or name in (TABLE, "sub_GN"):
            constants += prod(shape)
        else:
            matrices += prod(shape)
            rows += shape[0]
    if c.deepstack:
        constants += c.cells*c.text + 4*c.cells*c.views
    if isinstance(c, phi3_eye.Vision):
        constants += ((c.grid[0]+1)*(c.side//2)-1)*4*c.hidden
    elif c.llava:
        if c.views > 1:
            constants += (c.detail[0]-1)*c.width
    else:
        constants += (c.slots-c.cells*c.views)*c.width
    if not isinstance(c, phi3_eye.Vision):
        constants += sum(2*n*c.size for n in set(c.image) if n != c.size)
    stored = matrices*c.bits//8 + 4*constants + (12*rows if c.bits == 8 else 0)
    batch, n = min(BATCH, c.views), c.side**2 + int(c.has_class)
    heads = pg.textures.heads_per_group(batch*c.heads, n, c.head)
    scores = heads*n*pg.map_rows(heads, n, c.forms)
    work = max(2*scores + 7*n*batch*c.hidden, 2*n*batch*(c.inner+c.hidden))
    # OneVision holds the full detail until the last resize.
    slots = max(c.slots, c.cells*c.views) if c.llava else c.slots
    live = 4*(work + 3*slots*c.width + 6*c.views*c.size**2)
    return dict(matrix_values=matrices, stored_bytes=stored, attention_bytes=4*scores,
                live_bytes=live, expanded_bytes=4*matrices, estimated_bytes=stored+live+4*matrices)

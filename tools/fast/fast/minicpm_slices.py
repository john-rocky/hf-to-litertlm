"""Fixed detail grids and a bicubic overview of the same pixels."""
import numpy as np

from . import contract, minicpm_graph as graph
from .graph import INT32, OP
from .picture_graph import integer

LONGEST = contract.WIDEST // 2  # places side by side in one result: half of the limit, in case a GPU works in smaller groups


def resample(g, pixels, source, target):
    """One separable antialiased Keys filter along the last axis."""
    if source == target:
        return pixels
    scale = source / target
    x = np.abs((np.arange(source) + .5)/scale - (np.arange(target) + .5)[:, None])
    w = np.where(x < 1, (1.5*x - 2.5)*x*x + 1, np.where(x < 2, -.5*(x - 1)*(x - 2)**2, 0))
    return g.linear(pixels, g.constant(w / w.sum(1, keepdims=True), [target, source]))


def source_pixels(g, extent, target, side, shape):
    """Cancel the cell side before multiplying so long strips fit in int32."""
    center = g.constant(2*np.arange(target)+1, shape, INT32)
    return g.op(OP.FLOOR_DIV, [g.multiply(center, extent), integer(g, 2*(target//side))], shape, INT32)


def raster(g, c, images, axes, height, width):
    """The fixed raster by the nearest pixel, whatever grid the runtime sent. One lookup of all pixels is more than WebGPU starts at once.
    So the first takes whole lines of cells for every row of the raster, and the second a pixel of each row for every column."""
    side = 2*c.patch
    _, _, w, h = axes
    # Room for a grid with four times the columns of the raster. Of a wider one, every second cell of a row is read, or every third.
    columns = min(c.cells, max(1, min(4*width//side, LONGEST//height)))
    step = g.op(OP.FLOOR_DIV, [g.add(w, integer(g, columns - 1)), integer(g, columns)], [1, 1], INT32)

    def places(extent, target, shape):
        pos = source_pixels(g, extent, target, side, shape)
        return [g.op(kind, [pos, integer(g, side)], shape, INT32) for kind in (OP.FLOOR_DIV, OP.FLOOR_MOD)]

    row, line = places(h, height, [height, 1])
    column, dot = places(w, width, [1, width])
    across = g.multiply(g.constant(np.arange(columns), [1, columns], INT32), step)
    cell = g.op(OP.ADD, [g.multiply(row, w), across], [height, columns], INT32)
    cell = g.op(OP.FLOOR_MOD, [cell, integer(g, c.cells)], [height, columns], INT32)  # past the last column lies nothing that is read
    lines = g.op(OP.ADD, [g.multiply(cell, integer(g, side)), line], [height, columns], INT32)
    strips = g.gather(g.reshape(images, [c.cells*side, 3*side]), g.reshape(lines, [height*columns]))
    place = g.op(OP.FLOOR_DIV, [column, step], [1, width], INT32)
    place = g.add(g.multiply(place, integer(g, side)), dot)
    return g.gather(g.reshape(strips, [1, height, columns*side, 3]), g.reshape(place, [width]), 2)


def tiles(g, pixels, rows, cols, size):
    h, w = g.shapes[pixels][1:3]
    blocks = g.reshape(pixels, [rows, h//rows, cols, 3*w//cols])
    blocks = g.transpose(blocks, [0, 2, 1, 3])
    cells = g.reshape(blocks, [h*w//(size*w//cols), size, w//(cols*size), 3*size])
    return g.reshape(g.transpose(cells, [0, 2, 1, 3]), [1, h*w//size**2, 3*size**2])


def layout(c):
    """Pairs of canvas offsets in prompt order."""
    rows, cols = c.grid
    (th, tw), (h, w) = c.views[:2]
    height, width = rows*h, cols*w

    def axis(count, extent):
        # Divide last so half-way points round to the even coordinate.
        return (np.arange(count)*(extent-1) / max(1, count-1)).round()

    coords = [(-1, -1)]
    coords.extend((y, x) for y in axis(th, height) for x in axis(tw, width))
    coords.append((height, width))
    for i, j in np.ndindex(rows, cols):
        if i and not j:
            coords.append((i*h-1, width))
        coords.append((i*h, j*w))
        coords.extend((i*h+y, j*w+x) for y, x in np.ndindex(h, w))
        coords.append(((i+1)*h-1, (j+1)*w-1))
    # Pay down long pictures in exact multiples of 1024 before half precision loses a unit.
    index = np.arange(len(coords))
    savings = len(coords) - 1 - max(height, width)
    paid = np.minimum(index//1024, savings//1024)*1024
    fewer = np.diff(paid, append=savings)
    return np.column_stack((index-paid, coords, fewer))


def sliced(g, c, weights, marks, images, axes):
    rows, cols = c.grid
    (th, tw), (h, w) = c.views[:2]
    side = 2*c.patch
    height, width = rows*h*side, cols*w*side
    pixels = raster(g, c, images, axes, height, width)
    scaled = resample(g, g.transpose(pixels, [0, 3, 1, 2]), width, tw*side)
    scaled = resample(g, g.transpose(scaled, [0, 1, 3, 2]), height, th*side)
    small = tiles(g, g.transpose(scaled, [0, 3, 2, 1]), 1, 1, side)
    detail = tiles(g, pixels, rows, cols, side)
    count = rows*cols
    if (th, tw) == (h, w):
        all_rows = graph.tower(g, c, weights, g.concat([small, detail], 1), (h, w), count+1)
        thumb = g.slice(all_rows, [0, 0, 0], [1, h*w, c.text])
        slices = g.slice(all_rows, [0, h*w, 0], [1, count*h*w, c.text])
    else:
        thumb = graph.tower(g, c, weights, small, (th, tw))
        slices = graph.tower(g, c, weights, detail, (h, w), count)
    mark = lambda i: g.constant(marks[i], [1, 1, c.text])
    parts = [mark(0), thumb, mark(1)]
    for i in range(count):
        if i and i % cols == 0:
            parts.append(mark(4))
        parts.extend([mark(2), g.slice(slices, [0, i*h*w, 0], [1, h*w, c.text]), mark(3)])
    features = g.concat(parts, 1)
    if c.canvas:
        features = g.concat([features, g.constant(layout(c), [1, c.tokens, 4])], 2)
    return features, g.add(g.multiply(axes[2], integer(g, 0)), integer(g, c.tokens))

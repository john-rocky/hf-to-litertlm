"""Recognize a relative position shift by the indices it reads."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod

import numpy as np

from .model import OP, TYPE, Error, append_buffer, op_name, operation, schema


@dataclass(frozen=True)
class Window:
    """The distance axis may be folded with heads or features inside a stored table."""
    width: int
    start: int
    size: int
    reverse: bool
    stride: int = 1

    def through_view(self, before, after, axis):
        inside = self.stride * prod(after[axis+1:])
        for i, d in enumerate(before):
            stride, left = divmod(inside, prod(before[i+1:]))
            if not left and stride and d % (stride * self.width) == 0:
                return i, d // self.width * self.size, replace(self, stride=stride)
        return None

    def crop(self, data, axis):
        blocks = data.reshape(*data.shape[:axis], -1, self.width, self.stride, *data.shape[axis+1:])
        kept = blocks[(slice(None),) * (axis + 1) + (slice(self.start, self.start + self.size),)]
        return np.ascontiguousarray(np.flip(kept, axis + 1) if self.reverse else kept)


def _strided(before, options, begin, _, strides):
    """An ellipsis covers the input axes with no explicit slice."""
    axes, axis = [], 0
    for i, step in enumerate(strides):
        if options.ellipsisMask >> i & 1:
            remaining = sum(not (options.newAxisMask >> j & 1) for j in range(i + 1, len(strides)))
            while len(axes) < len(before) - remaining:
                axes.append((axis, 0, 1))
                axis += 1
        elif options.newAxisMask >> i & 1:
            axis += 1
        else:
            start = None if options.beginMask >> i & 1 else begin[i]
            first = slice(start, None, step).indices(before[len(axes)])[0]
            if options.shrinkAxisMask >> i & 1:
                axes.append((None, first, 0))
            else:
                axes.append((axis, first, step))
                axis += 1
    while len(axes) < len(before):
        axes.append((axis, 0, 1))
        axis += 1
    return axes


def _step(work, op, kind):
    """For each input axis, return the output axis, origin and stride that index it."""
    before, after = work.old[op.inputs[0]], work.old[op.outputs[0]]
    args = [work.integers(i) for i in op.inputs[1:] if i >= 0]
    if kind == "RESHAPE":
        return ()
    if kind == "TRANSPOSE":
        axes = [(args[0].index(i), 0, 1) for i in range(len(before))]
    elif kind == "PAD":
        axes = [(i, -v, 1) for i, v in enumerate(args[0][::2])]
    elif kind == "SLICE":
        axes = [(i, v, 1) for i, v in enumerate(args[0])]
    else:
        axes = _strided(before, op.builtinOptions, *args)
    return before, after, tuple(axes)


@lru_cache(maxsize=128)
def _shift(shape, steps):
    """Check all heads in bounded chunks. Layers often repeat exactly the same index map."""
    length, width = shape[-2:]
    count = prod(shape[:-2]) * length * length
    chunk = 65536
    for start in range(0, count, chunk):
        output = np.arange(start, min(start + chunk, count))
        source = output
        for before, after, axes in reversed(steps):
            coords = np.unravel_index(source, after)
            indices = tuple(base if axis is None else base + coords[axis] * stride for axis, base, stride in axes)
            try:
                source = np.ravel_multi_index(indices, before)
            except ValueError:  # A negative or out-of-range coordinate reads padding.
                return None
        row, column = np.divmod(source, width)
        query, key = np.divmod(output, length)
        if start == 0:
            center, sign = int(column[0]), int(column[1] - column[0])
            if abs(sign) != 1:
                return None
        if not np.array_equal(row, query) or not np.array_equal(column, center + sign * (key - query % length)):
            return None
    return center, sign


def block(work, index):
    """Find the first square after a fold, leaving shared intermediate results alone."""
    shape = work.old[index]
    length, width = shape[-2:]
    if width < 2 * length - 1 or length < 2 or min(shape) < 1:
        return
    path, folded, square = [], False, False
    while index in work.reader:
        op = work.reader[index]
        if op is None or op.inputs[0] != index:
            break
        kind = op_name(work.model, op)
        if kind not in {"PAD", "RESHAPE", "SLICE", "STRIDED_SLICE", "TRANSPOSE"}:
            break
        path.append((op, kind))
        index = op.outputs[0]
        out = work.old[index]
        if kind == "RESHAPE" and out[-2:] != work.old[op.inputs[0]][-2:]:
            folded = True
        if folded and out[-2:] == (length, length) and prod(out[:-2]) == prod(shape[:-2]):
            steps = tuple(step for node, tag in path if (step := _step(work, node, tag)))
            shift = _shift(shape, steps)
            if shift is not None:
                return [node for node, _ in path], shift
            square = True  # A final transpose may still put the queries in rows.
    if square:
        raise Error(f"{work.where} folds the length into another axis without a relative position shift")


def rewrite(work, path, size, width, center):
    """A row stride of 2M-1 in a matrix of width 2M moves the start left once per query."""
    source = work.op.outputs[0]
    target = path[-1].outputs[0]
    tensor = work.graph.tensors[source]
    batch = work.old[target][:-2]
    work.new[source] = (*work.old[source][:-2], size, width)
    work.new[target] = (*batch, size, size)
    work.ops.append(work.op)
    work.replaced.update(map(id, path))

    def add(kind, index, dims, *args, output=None):
        if output is None:
            output = work.tensor(f"relative_{len(work.new)}", tensor.type, dims)
            work.graph.tensors[output].quantization = tensor.quantization
        inputs = [index]
        for values in args:
            data = np.asarray(values, "<i4")
            inputs.append(work.tensor(f"shape_{len(work.new)}", TYPE.INT32, data.shape, append_buffer(work.model, data)))
            work.operands += 1
        options = schema.ReshapeOptionsT(newShape=list(dims)) if kind == OP.RESHAPE else None
        node = operation(work.model, kind, inputs, [output], options)
        work.ops.append(node)
        work.made[output] = node
        return output

    if width == 2 * size - 1:
        pads = [[0, 0]] * (len(work.new[source]) - 1) + [[0, 1]]
        source = add(OP.PAD, source, (*work.new[source][:-1], width + 1), pads)
    flat = (*batch, size * 2 * size)
    kept = (*batch, size * (2 * size - 1))
    rows = (*batch, size, 2 * size - 1)
    source = add(OP.RESHAPE, source, flat, flat)
    source = add(OP.SLICE, source, kept, [0] * len(batch) + [center], kept)
    source = add(OP.RESHAPE, source, rows, rows)
    add(OP.SLICE, source, work.new[target], [0] * len(rows), work.new[target], output=target)

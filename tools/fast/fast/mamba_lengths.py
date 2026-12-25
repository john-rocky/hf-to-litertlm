"""Make the chunks of a Mamba prompt short for the numerical proof.

A single outer product in a chunk can take gigabytes. Keep the number of chunks,
including the final partial one, and give each fewer places. Track axes through
the operators since the chunk width often equals a head width. Check lengths,
triangles, indices and zero extensions at their original sizes first.
"""
from math import prod

import numpy as np

from .errors import Refused
from .lengths import SHORT, holds_numbers
from .old_graph import Added


def require(condition):
    if not condition:
        raise Refused("Check the shapes, padding and triangular masks of the Mamba chunks.")


def constant(o, index, values):
    x = o.inputs[index]
    values = np.asarray(values, dtype=x.values().dtype)
    # One shape constant can serve several quite different reshapes.
    o.inputs[index] = Added(x.model, x.type, values.shape, values)


def reshaped(shape, full, short, lengths):
    """The short form of `shape`, a new shape of a tensor that was `full` and is now `short`. `lengths`: pairs of a length and its short one."""
    count = prod(short)
    if prod(shape) == count:
        return shape
    # Inserting singletons keeps all other axes in order. This distinguishes
    # [heads, time, width] from its transpose even when time equals width.
    if [n for n in shape if n != 1] == [n for n in full if n != 1]:
        dims = iter(n for m, n in zip(full, short) if m != 1)
        return tuple(next(dims) if n != 1 else 1 for n in shape)
    fits = [(i, new) for i, n in enumerate(shape) for length, new in lengths if n == length and prod(shape) // n * new == count]
    # Two places in time lie as far apart behind a reshape as in front of it. This tells
    # the time from another axis of its length: 4 chunks of 32 heads are 128 rows of 128 places.
    changed = [i for i, (m, n) in enumerate(zip(full, short)) if m != n]
    if len(changed) == 1:
        step = prod(full[changed[0]+1:])
        fits.sort(key=lambda fit: prod(shape[fit[0]+1:]) != step)
    if fits:
        i, new = fits[0]
        return shape[:i] + (new,) + shape[i+1:]
    return None


def shorten(call, c):
    graph = call.graph
    first = next((o for o in graph.operators if o.kind == "CUMSUM"), None)
    if first is None:
        return
    block = first.inputs[0].shape[int(first.inputs[1].values().item())]
    tokens = call.inputs["input_pos"].shape[0]
    if block <= SHORT:
        return
    chunks, rest = divmod(tokens, block)
    require(not chunks or not rest)
    few = min(tokens, 11) if tokens > SHORT else tokens
    width = max(3, 12 // chunks) if chunks else few + 2
    if chunks:
        few = width * chunks
    group = c.heads // c.kv_heads
    lengths = {block: width, tokens: few, group * tokens: group * few}
    lengths.update({tokens + i: few + i for i in (-1, 1, 4, 7, 8, 10)})  # -1: two positions beside each other are compared
    old = {x: x.shape for x in graph.tensors}
    for name, axis in (("tokens", 1), ("embeddings", 1), ("input_pos", 0), ("mask", 2)):
        if name in call.inputs:  # tokens, or the rows of a table that stands outside of the graph
            x = call.inputs[name]
            x.shape = x.shape[:axis] + (few,) + x.shape[axis+1:]

    def reshape(shape, source):
        target = reshaped(shape, old[source], source.shape, ((block, width), (tokens, few), *lengths.items()))
        if target is None:
            target = tuple(width if n == block else n for n in shape)
            require(prod(target) == prod(source.shape))
        return target

    bodies = set()
    for o in graph.operators:
        if o.body is not None and o.body not in bodies:
            bodies.add(o.body)
            require(o.kind == "odml.rms_norm")
            inner = graph.model.graph(o.body)
            for x in inner.tensors:
                if x.shape[:2] == (1, tokens) and not holds_numbers(x):
                    x.shape = (1, few, *x.shape[2:])
            for op in inner.operators:
                if op.kind == "RESHAPE" and op.inputs[1].values().tolist()[:2] == [1, tokens]:
                    dims = op.inputs[1].values().copy()
                    dims[1] = few
                    constant(op, 1, dims)
        kind, ins = o.kind, o.inputs
        a, y = ins[0], o.outputs[0]
        shape = y.shape
        if kind in ("SUB", "EQUAL"):
            for x in ins:
                if holds_numbers(x) and old[x] in ((tokens+8, 1), (1, tokens+8, 1)):
                    values = x.values()
                    require(np.array_equal(values.ravel(), np.arange(tokens+8)))
                    x.shape = (*old[x][:-2], few+8, 1)
                    x.values = lambda v=values: v[..., :few+8, :]
        if kind == "SELECT_V2" and holds_numbers(a) and a.shape == (block, block):
            values = a.values()
            require(any(np.array_equal(values, np.tri(block, k=k) == v) for k in (-1, 0) for v in (0, 1)))
            a.shape = (width, width)
            a.values = lambda v=values: v[:width, :width]
        if kind == "CONCATENATION" and o.option(0) == 1 and len(ins) == 2 and shape[1] == block and old[a][1] == tokens and rest:
            x = ins[1]
            require(holds_numbers(x) and old[x][1] == block-tokens and not np.any(x.values()))
            x.shape = (1, width-few, *old[x][2:])
            x.values = lambda x=x: np.zeros(x.shape, "f4")
        if kind == "PAD" and rest and shape[1] == block and old[a][1] == tokens:
            pads = ins[1].values().copy()
            require(pads[1, 1] == block-tokens)
            pads[1, 1] = width-few
            constant(o, 1, pads)
        if kind == "RESHAPE":
            require(prod(old[a]) == prod(shape))
            target = reshape(shape, a)
            dims = ins[1].values()
            require(all(m == n or m == -1 for m, n in zip(dims, shape, strict=True)))
            constant(o, 1, np.where(dims == -1, -1, target))
        elif kind == "BROADCAST_TO":
            require(tuple(ins[1].values()) == shape)
            # Broadcasting aligns trailing axes. A new leading group axis
            # must not displace the time axis beside a head of the same width.
            require(len(a.shape) <= len(shape))
            leading = (1,) * (len(shape) - len(a.shape))
            target = list(leading + a.shape)
            for i, (before, n) in enumerate(zip(leading + old[a], shape)):
                if before != n:
                    require(before == 1)
                    target[i] = width if n == block else n
            constant(o, 1, target)
        elif kind == "SLICE":
            starts, sizes = (x.values().copy() for x in ins[1:])
            target = list(shape)
            for i, (full, short) in enumerate(zip(old[a], a.shape)):
                if full == short:
                    continue
                if shape[i] == 1:
                    # An interior row can land in the padding of the short chunk,
                    # where all cumulative decays equal the final one.
                    if starts[i] == full - 1:
                        starts[i] = short - 1
                    elif full == block and rest and starts[i] == tokens - 1:
                        starts[i] = few - 1
                    else:
                        require(starts[i] == 0)
                elif shape[i] == full:
                    target[i] = short
                elif shape[i] in lengths:
                    target[i] = lengths[shape[i]]
                if sizes[i] != -1:
                    require(sizes[i] == shape[i])
                    sizes[i] = target[i]
            constant(o, 1, starts)
            constant(o, 2, sizes)
        elif kind == "TRANSPOSE":
            target = tuple(a.shape[i] for i in ins[1].values())
        elif kind == "PAD":
            target = np.array(a.shape) + ins[1].values().sum(axis=1)
        elif kind == "DEPTHWISE_CONV_2D":
            target = (1, a.shape[1] - 3, *shape[2:])
        elif kind == "BATCH_MATMUL":
            b = ins[1]
            target = (*np.broadcast_shapes(a.shape[:-2], b.shape[:-2]), a.shape[-1 if o.option(0, "?") else -2], b.shape[-2 if o.option(1, "?") else -1])
        elif kind == "CONCATENATION":
            target = list(a.shape)
            target[o.option(0)] = sum(x.shape[o.option(0)] for x in ins)
        elif kind in ("SUM", "MEAN"):
            axes = {int(i) % len(a.shape) for i in ins[1].values().ravel()}
            target = [1 if i in axes else n for i, n in enumerate(a.shape) if i not in axes or o.option(0, "?")]
        elif kind == "FULLY_CONNECTED":
            target = (*a.shape[:-1], shape[-1])
        elif kind == "EMBEDDING_LOOKUP":
            target = (few, shape[-1])
        elif kind in ("ADD", "MUL", "SUB", "DIV", "SELECT", "SELECT_V2", "MINIMUM", "GREATER", "EQUAL", "NOT_EQUAL"):
            target = np.broadcast_shapes(*(x.shape for x in ins))
        elif old[a] == shape:
            target = a.shape
        else:
            target = shape
        require(len(target) == len(shape))
        for m, n in zip(shape, target):
            require(m == n or lengths.get(m) == n or (m, n) == (block, width))
        y.shape = tuple(map(int, target))

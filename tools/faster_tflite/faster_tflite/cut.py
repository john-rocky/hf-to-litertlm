"""A shorter form of a fixed-length model, made from its file alone.

Many exports hold one length, so a short input is padded and costs as much as the longest one. `cut` follows that
length from the inputs through the graph and rewrites shape operands and tables for a shorter prefix.
"""

from collections import Counter
from copy import copy, deepcopy
from math import prod
from pathlib import Path

import numpy as np
from flatbuffers import flexbuffers

from .model import (
    OP, TYPE, Error, Model, append_buffer, append_tensor, fixed, items, name, op_name, operation, schema,
    shape, staging, storage, write_verified,
)
from .probe import index_ranges, mask_inputs, random_cases
from .runtime import NUMPY_TYPES, Case, CpuRunner, input_values, load_cases, output_metrics
from .transforms import _check_sidecars, _retain_subgraphs, constant, sum_means

UNARY = {
    "ABS", "CAST", "CEIL", "COS", "DEQUANTIZE", "ELU", "EXP", "FLOOR", "GELU", "HARD_SWISH",
    "LEAKY_RELU", "LOG", "LOGICAL_NOT", "LOGISTIC", "NEG", "QUANTIZE", "RELU", "RELU6", "RELU_0_TO_1",
    "RELU_N1_TO_1", "ROUND", "RSQRT", "SIGN", "SIN", "SQRT", "SQUARE", "TANH", "ZEROS_LIKE",
}
BROADCAST = {
    "ADD", "ADD_N", "ATAN2", "DIV", "EQUAL", "FLOOR_DIV", "FLOOR_MOD", "GREATER", "GREATER_EQUAL", "LESS", "LESS_EQUAL",
    "LOGICAL_AND", "LOGICAL_OR", "MAXIMUM", "MINIMUM", "MUL", "NOT_EQUAL", "POW", "PRELU", "SELECT", "SELECT_V2",
    "SQUARED_DIFFERENCE", "SUB",
}
NORMALIZE = {"SOFTMAX", "LOG_SOFTMAX", "L2_NORMALIZATION"}  # along the last axis
REDUCE = {"MEAN", "SUM", "REDUCE_MAX", "REDUCE_MIN", "REDUCE_PROD", "REDUCE_ANY", "REDUCE_ALL"}
RESHAPE = {"RESHAPE", "SQUEEZE", "EXPAND_DIMS"}
def whole_numbers(value):
    """Every integer inside a composite's attributes, whatever they are nested in."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [n for v in value for n in whole_numbers(v)]
    return [value] if type(value) is int else []


def regroup(before, after, now):
    """Follow a reshape `before -> after` whose source is now `now`.

    `before` and `now` may list the factors of an axis that an earlier reshape folded together. Returns the new
    target shape and the (old, new) factors of each of its axes, or None when the length does not land on whole axes.
    """
    result, parts = list(after), [((d, d),) for d in after]
    if any(d < 1 for d in (*before, *after, *now)) or prod(before) != prod(after):
        return None
    left, right = [i for i, d in enumerate(before) if d != 1], [i for i, d in enumerate(after) if d != 1]
    while left and right:
        a, b = [left.pop(0)], [right.pop(0)]
        while prod(before[k] for k in a) != prod(after[k] for k in b):  # the smallest group of axes on both sides
            if prod(before[k] for k in a) < prod(after[k] for k in b):
                a.append(left.pop(0))
            else:
                b.append(right.pop(0))
        if all(before[k] == now[k] for k in a):
            continue
        # Cut the group into pieces at every axis boundary of either side: {entries inside the piece: (old, new)}
        inside = lambda dims, axes, k: prod(dims[m] for m in axes if m > k)
        marks = sorted({1, *(inside(before, a, k) * before[k] for k in a), *(inside(after, b, k) * after[k] for k in b)})
        if any(high % low for low, high in zip(marks, marks[1:])):
            return None
        pieces = {low: (high // low, high // low) for low, high in zip(marks, marks[1:])}
        for k in (k for k in a if before[k] != now[k]):
            low = inside(before, a, k)
            own = [m for m in pieces if low <= m < low * before[k]]
            rest = prod(pieces[m][0] for m in own[:-1])
            if now[k] % rest:
                return None
            pieces[own[-1]] = pieces[own[-1]][0], now[k] // rest  # the outermost piece of the axis shrinks
        for k in b:
            low = inside(after, b, k)
            parts[k] = tuple(pieces[m] for m in reversed(pieces) if low <= m < low * after[k])
            result[k] = prod(new for _, new in parts[k])
    return tuple(result), parts


def subgraph_references(op):
    return {value for opts in (op.builtinOptions, op.builtinOptions2) if opts is not None
            for key, value in vars(opts).items() if key.endswith("SubgraphIndex") or key == "subgraph"}


def subgraph_users(model, number):
    return [op for graph in model.subgraphs for op in graph.operators if number in subgraph_references(op)]


def has_gaps(pieces):
    """Whether shortening one axis removes entries between the ones we keep."""
    for at, (old, new) in enumerate(pieces):
        if old != new and any(n > 1 for _, n in pieces[:at]):
            return True
    return False


class CallerTable(Exception):
    """A decomposition reads a table that its caller holds at full length: (input position, axis, size)."""


class Cutter:
    def __init__(self, model, number, nested=False, preview=False):
        self.preview = preview
        if preview:
            # Copy only the graphs we enter. Cutter appends to these lists but never edits a stored weight.
            if not nested:
                model = copy(model)
                model.buffers = model.buffers.copy()
                model.operatorCodes = model.operatorCodes.copy()
                model.subgraphs = model.subgraphs.copy()
            model.subgraphs[number] = deepcopy(model.subgraphs[number])
        self.model, self.number, self.graph, self.nested = model, number, model.subgraphs[number], nested
        self.parts = {}
        self.scaled_sums = {id(self.graph.operators[i]) for i, _ in sum_means(model, self.graph)}
        self.old = [shape(t) for t in self.graph.tensors]
        self.new = list(self.old)
        self.made = {int(i): op for op in self.graph.operators for i in items(op.outputs)}
        self.tables, self.ops, self.copied, self.notes, self.operands = {}, [], set(), [], 0
        self.warnings = {}
        self.op = self.where = None

    def warn(self, message):
        self.warnings.setdefault(message, f"{self.where} {message}.")

    def trained_weights(self):
        return Error(f"{self.where} has trained weights along the length you chose, which may be a width "
                     "(use look to find sizes to shorten)")

    # constants
    def values(self, position):
        return self.integers(self.op.inputs[position])

    def integers(self, index):
        tensor = self.graph.tensors[index]
        kind = {TYPE.INT32: "<i4", TYPE.INT64: "<i8"}.get(tensor.type)
        if kind is None or not constant(self.model, tensor):
            raise Error(f"Export a fixed-shape model before cutting ({self.where} takes its shape at run time)")
        return [int(v) for v in np.frombuffer(bytes(self.model.buffers[tensor.buffer].data), kind)]

    def replace(self, position, values):
        if values == self.values(position):
            return
        tensor = self.graph.tensors[self.op.inputs[position]]
        buffer = append_buffer(self.model, np.array(values, "<i4" if tensor.type == TYPE.INT32 else "<i8"))
        self.op.inputs[position] = self.tensor(f"{name(tensor.name)}/cut_{len(self.new)}", tensor.type, shape(tensor), buffer)
        self.operands += 1

    def tensor(self, tag, kind, dims, buffer=0):
        index = append_tensor(self.graph, tag, kind, dims, buffer)
        self.old.append(tuple(dims))
        self.new.append(tuple(dims))
        return index

    def keep_first(self, index, axis, size):
        """Copy the part of a table that this reader uses."""
        if self.new[index][axis] == size:
            return index
        dims = list(self.new[index])
        dims[axis] = size
        key = (index, tuple(dims))
        if key in self.tables:
            return self.tables[key]
        tensor = self.graph.tensors[index]
        tag = f"{name(tensor.name)}/first_{size}"
        if index in self.graph.inputs:
            if self.nested:
                raise CallerTable(list(self.graph.inputs).index(index), axis, size)
            raise Error(f"{self.where} needs another axis of input {name(tensor.name)!r} shortened with --axis")
        q = tensor.quantization
        if q is not None and len(items(q.scale)) > 1 and q.quantizedDimension == axis:
            raise Error(f"{self.where} reads a table quantized along its length")
        if constant(self.model, tensor):
            data = np.frombuffer(self.model.buffers[tensor.buffer].data, np.uint8)
            if tensor.sparsity is not None or not prod(self.new[index]) or data.size % prod(self.new[index]):
                raise Error(f"{self.where} reads a table with packed entries")
            data = data.reshape(*self.new[index], -1)
            part = np.ascontiguousarray(data[(slice(None),) * axis + (slice(size),)])
            result = self.tensor(tag, tensor.type, dims, append_buffer(self.model, part))
            self.notes.append(f"kept the first {size} of {self.new[index][axis]} entries of {name(tensor.name)[-60:]} {self.new[index]}")
        else:
            result = self.copy_table(index, axis, size, dims, tag)
        self.graph.tensors[result].quantization = q
        self.old[result] = self.old[index]
        self.tables[key] = result
        return result

    def copy_table(self, index, axis, size, dims, tag):
        """Copy only through operators that keep the same entries when cropped."""
        first = f"{self.where} cannot trace the length through {name(self.graph.tensors[index].name)[-60:]} {self.old[index]}"
        op = self.made.get(index)
        if op is None:
            raise Error(first)
        kind, options = op_name(self.model, op), op.builtinOptions
        ins = list(map(int, op.inputs))
        version = self.model.operatorCodes[op.opcodeIndex].version
        if kind in UNARY:
            ins[0] = self.keep_first(ins[0], axis, size)
        elif kind in BROADCAST - {"SELECT"}:
            for p, i in enumerate(ins):
                own = axis - len(dims) + len(self.new[i])
                if own >= 0 and self.new[i][own] != 1:
                    ins[p] = self.keep_first(i, own, size)
        elif kind == "TRANSPOSE":
            ins[0] = self.keep_first(ins[0], self.integers(ins[1])[axis], size)
        elif kind in RESHAPE:
            if len(ins) > 1 and ins[1] >= 0:
                self.integers(ins[1])
            before = self.new[ins[0]]
            target = regroup(self.new[index], before, dims)
            if target is None or any(has_gaps(a) for a in target[1]):
                raise Error(first)
            for a, (old, new) in enumerate(zip(before, target[0])):
                if old != new:
                    ins[0] = self.keep_first(ins[0], a, new)
            kind, ins, options, version = "RESHAPE", ins[:1], schema.ReshapeOptionsT(newShape=dims), 1
        elif kind == "GATHER" and not options.batchDims:
            gather_axis = options.axis % len(self.new[ins[0]])
            rank = len(self.new[ins[1]])
            if gather_axis <= axis < gather_axis + rank:
                ins[1] = self.keep_first(ins[1], axis - gather_axis, size)
            else:
                ins[0] = self.keep_first(ins[0], axis if axis < gather_axis else axis - rank + 1, size)
        elif kind == "FULLY_CONNECTED" and axis < len(dims) - 1 and len(self.new[ins[0]]) == len(dims):
            ins[0] = self.keep_first(ins[0], axis, size)
        else:
            raise Error(first)
        result = self.tensor(tag, self.graph.tensors[index].type, dims)
        copy = operation(self.model, getattr(OP, kind), ins, [result], options, version)
        self.ops.append(copy)
        self.made[result] = copy
        self.copied.add(id(op))
        return result

    # shapes
    def merge(self, positions, skip=()):
        """Broadcast the inputs at `positions`; a constant that still has the old length is cut to match."""
        rank = max(len(self.new[self.op.inputs[p]]) for p in positions)
        result = [1] * rank
        for axis in range(rank):
            sizes = {}
            for p in positions:
                index = self.op.inputs[p]
                own = axis - rank + len(self.new[index])
                if own >= 0 and self.old[index][own] != 1:
                    sizes[p] = (own, self.new[index][own], self.new[index][own] != self.old[index][own])
            if not sizes or axis in skip:
                continue
            moved = {size for _, size, changed in sizes.values() if changed}
            if len(moved) > 1:
                raise Error(f"{self.where} joins two different lengths {sorted(moved)}")
            size = moved.pop() if moved else max(size for _, size, _ in sizes.values())
            layouts = {self.factors(self.op.inputs[p])[own] for p, (own, _, changed) in sizes.items() if changed}
            if len(layouts) > 1 and any(has_gaps(pieces) for pieces in layouts):
                raise Error(f"{self.where} joins folded axes that keep different entries")
            for p, (own, have, _) in sizes.items():
                if have != size:
                    if any(has_gaps(pieces) for pieces in layouts):
                        raise Error(f"{self.where} would cut the wrong entries of a folded table")
                    self.op.inputs[p] = self.keep_first(int(self.op.inputs[p]), own, size)
            result[axis] = size
        return tuple(result)

    def shape_after(self, kind):
        op, options = self.op, self.op.builtinOptions
        x = [self.new[i] if i >= 0 else () for i in op.inputs]
        was = [self.old[i] if i >= 0 else () for i in op.inputs]
        out = self.old[op.outputs[0]]
        if kind == "SELECT" and len(x[0]) == 1 and len(out) > 1:
            raise Error(f"{self.where} uses a condition per batch and this command cannot shorten it")
        if kind in BROADCAST:
            return self.merge(range(len(x)))
        if kind in UNARY:
            return x[0]
        if kind in NORMALIZE:
            if x[0][-1] != was[0][-1]:
                self.warn("normalizes over the shortened axis and can give different answers if the removed entries were included")
            return x[0]
        if kind in ("REVERSE_V2", "CUMSUM"):
            axes = self.values(1)
            if (kind == "REVERSE_V2" or options.reverse) and any(x[0][a] != was[0][a] for a in axes):
                raise Error(f"{self.where} reads from the end of the shortened axis")
            return x[0]
        if kind in RESHAPE:
            pieces = [piece for axis in self.factors(op.inputs[0]) for piece in axis]
            found = regroup([o for o, _ in pieces], out, [n for _, n in pieces])
            if found is None:
                raise Error(f"{self.where} folds the length into another axis ({was[0]} to {out})")
            result, self.parts[op.outputs[0]] = found
            if kind == "RESHAPE":
                if len(op.inputs) > 1 and op.inputs[1] >= 0:
                    self.replace(1, [n if v != -1 else -1 for v, n in zip(self.values(1), result)])
                if options is not None:
                    options.newShape = list(result)
            return result
        if kind == "TRANSPOSE":
            return tuple(x[0][i] for i in self.values(1))
        if kind == "FULLY_CONNECTED":
            if x[0][-1] != x[1][-1]:  # the weights may be computed, as in an attention product
                raise self.trained_weights()
            if x[0][-1] != was[0][-1]:
                self.warn("multiplies along the shortened axis and can give different answers")
            return (*(x[0][:-1] if len(out) == len(x[0]) else (prod(x[0]) // x[1][-1],)), x[1][0])
        if kind == "BATCH_MATMUL":
            flip = bool(options.adjX), bool(options.adjY)
            contract = -2 if flip[0] else -1, -1 if flip[1] else -2
            inner = tuple(d[a] for d, a in zip(x, contract))
            if inner[0] != inner[1]:
                raise self.trained_weights()
            summed = [self.factors(i)[a] for i, a in zip(op.inputs, contract)]
            if summed[0] != summed[1] and any(map(has_gaps, summed)):
                raise Error(f"{self.where} multiplies folded axes that keep different entries")
            if inner != tuple(d[a] for d, a in zip(was, contract)):
                self.warn("multiplies along the shortened axis and can give different answers")
            rank = max(len(x[0]), len(x[1]))
            batch = self.merge((0, 1), skip=(rank - 2, rank - 1))[:-2]
            return (*batch, x[0][-1 if flip[0] else -2], x[1][-2 if flip[1] else -1])
        if kind in REDUCE or kind in ("ARG_MAX", "ARG_MIN"):
            axes = {a % len(x[0]) for a in self.values(1)}
            if any(x[0][a] != was[0][a] for a in axes):
                reduction = kind.lower().replace("_", " ")
                article = "an" if kind.startswith("ARG") else "a"
                if id(op) in self.scaled_sums:
                    self.warn("takes a sum along the length and keeps the fixed scale for the old length")
                else:
                    self.warn(f"takes {article} {reduction} along the length and can give different answers")
            keep = kind in REDUCE and bool(options and options.keepDims)
            return tuple(1 if i in axes else d for i, d in enumerate(x[0]) if keep or i not in axes)
        if kind == "CONCATENATION":
            axis = options.axis % len(out)
            if any(a[axis] != b[axis] for a, b in zip(x[:-1], was[:-1])):
                self.warn("joins pieces along the shortened axis and can move the entries that follow")
            joined = self.merge(range(len(x)), skip=(axis,))
            return (*joined[:axis], sum(self.new[i][axis] for i in op.inputs), *joined[axis + 1:])
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D", "MAX_POOL_2D", "AVERAGE_POOL_2D", "L2_POOL_2D"):
            if kind.endswith("CONV_2D"):
                if x[0][3] != was[0][3] or x[1:] != was[1:]:
                    raise self.trained_weights()
                window = [(x[1][1] - 1) * options.dilationHFactor + 1, (x[1][2] - 1) * options.dilationWFactor + 1]
            else:
                window = [options.filterHeight, options.filterWidth]
            same, step = options.padding == schema.Padding.SAME, (options.strideH, options.strideW)
            size = [-(-(d if same else d - w + 1) // s) for d, w, s in zip(x[0][1:3], window, step)]
            if min(size) < 1:
                raise Error(f"{self.where} needs a longer input")
            for i, (width, stride, count) in enumerate(zip(window, step, size), 1):
                if x[0][i] == was[0][i]:
                    continue
                pad = max(0, (count - 1) * stride + width - x[0][i]) if same else 0
                old_pad = max(0, (out[i] - 1) * stride + width - was[0][i]) if same else 0
                if pad // 2 != old_pad // 2:
                    self.warn("changes where its windows start because its padding shifts")
                elif pad > pad // 2:
                    self.warn("can change the values at the new edge where its windows use padding")
            return (x[0][0], *size, out[3] if kind.endswith("CONV_2D") else x[0][3])
        if kind == "TRANSPOSE_CONV":
            if x[2][3] != was[2][3] or x[1] != was[1] or x[3:] != was[3:]:
                raise self.trained_weights()
            step = 1, options.strideH, options.strideW, 1
            result = (x[2][0], *(out[i] + (x[2][i] - was[2][i]) * step[i] for i in (1, 2)), out[3])
            if min(result) < 1:
                raise Error(f"{self.where} needs a longer input")
            if any(x[2][i] != was[2][i] and x[1][i] > step[i] for i in (1, 2)):
                self.warn("can change the values at the new edge where its windows overlap")
            self.replace(0, list(result))
            return result
        if kind in ("PAD", "PADV2", "MIRROR_PAD"):
            pads = self.values(1)
            if kind == "MIRROR_PAD":
                offset = int(options.mode == schema.MirrorPadMode.REFLECT)
                if any(old != new and max(pads[2 * i:2 * i + 2]) > new - offset
                       for i, (old, new) in enumerate(zip(was[0], x[0]))):
                    raise Error(f"{self.where} needs a longer input for its mirror padding")
            if any(a != b and (pads[2 * i] or pads[2 * i + 1]) for i, (a, b) in enumerate(zip(x[0], was[0]))):
                self.warn("keeps the original padding counts, which can change the new edge or its alignment")
            return tuple(d + pads[2 * i] + pads[2 * i + 1] for i, d in enumerate(x[0]))
        if kind == "SLICE":
            begin, size = self.values(1), self.values(2)
            begin, size = map(list, zip(*(self.span(*row) for row in zip(begin, size, was[0], x[0]))))
            self.replace(1, begin)
            self.replace(2, size)
            return tuple(d - b if s == -1 else s for d, b, s in zip(x[0], begin, size))
        if kind == "STRIDED_SLICE":
            return self.strided(options, was[0], x[0], out)
        if kind == "SPLIT":
            axis = self.values(0)[0] % len(x[1])
            if x[1][axis] != was[1][axis]:
                raise Error(f"{self.where} would move the start of later pieces along the shortened axis")
            return tuple(d // options.numSplits if i == axis else d for i, d in enumerate(x[1]))
        if kind == "SPLIT_V" and x[0][self.values(2)[0]] == was[0][self.values(2)[0]]:
            axis = self.values(2)[0] % len(x[0])
            return [tuple(n if i == axis else d for i, d in enumerate(x[0])) for n in self.values(1)]
        if kind == "UNPACK" and x[0][options.axis] == was[0][options.axis]:
            axis = options.axis % len(x[0])
            return x[0][:axis] + x[0][axis + 1:]
        if kind == "PACK":
            axis = options.axis % len(out)
            joined = self.merge(range(len(x)))
            return (*joined[:axis], len(x), *joined[axis:])
        if kind == "GATHER":
            axis = options.axis % len(x[0])
            batch = options.batchDims % len(x[1]) if options.batchDims < 0 else options.batchDims
            if x[0][axis] != was[0][axis]:
                picks = self.values(1)
                if not batch and x[1] == (was[0][axis],) and picks == list(range(was[0][axis])):
                    op.inputs[1] = self.keep_first(int(op.inputs[1]), 0, x[0][axis])
                elif any(not 0 <= i < x[0][axis] for i in picks):
                    raise Error(f"{self.where} picks entries beyond the new length")
            return x[0][:axis] + self.new[op.inputs[1]][batch:] + x[0][axis + 1:]
        if kind == "GATHER_ND":
            width = x[1][-1]
            if width != was[1][-1]:
                raise Error(f"{self.where} would change how many coordinates each index holds")
            if x[0][:width] != was[0][:width]:
                indices = self.graph.tensors[op.inputs[1]]
                if constant(self.model, indices):
                    dtype = NUMPY_TYPES[indices.type].newbyteorder("<")
                    coords = np.frombuffer(self.model.buffers[indices.buffer].data, dtype).reshape(-1, width)
                    if any(old != new and coords[:, axis].max(initial=0) >= new
                           for axis, (old, new) in enumerate(zip(was[0][:width], x[0][:width]))):
                        raise Error(f"{self.where} picks entries beyond the new length")
                else:
                    self.warn("uses indices into a shortened axis and needs them to stay within the new length")
            return x[1][:-1] + x[0][width:]
        if kind == "EMBEDDING_LOOKUP":
            if x[1][0] != was[1][0]:
                raise Error(f"{self.where} would shorten the vocabulary it reads")
            return (*x[0], *x[1][1:])
        if kind == "ONE_HOT":
            depth = self.values(1)[0]
            axis = options.axis % len(out)
            return (*x[0][:axis], depth, *x[0][axis:])
        if kind in ("BROADCAST_TO", "TILE"):
            return self.stretch(kind, was[0], x[0], out)
        if kind in ("RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR"):
            size = []
            for o, n, w in zip(out[1:3], x[0][1:3], was[0][1:3]):
                target, remainder = divmod(o * n, w)
                if n != w and (remainder or not target or options.alignCorners):
                    raise Error(f"{self.where} would change the positions it samples along the shortened axis")
                if n != w and kind == "RESIZE_BILINEAR":
                    self.warn("can change the values at the new edge where it interpolates")
                size.append(target)
            self.replace(1, size)
            return (x[0][0], *size, x[0][3])
        if kind == "STABLEHLO_COMPOSITE":
            return self.inside(op, x)
        if kind in ("WHILE", "STABLEHLO_WHILE"):
            raise Error(f"{self.where} carries the length through a loop whose body this command cannot shorten")
        raise Error(f"{self.where} carries the length and this command has no rule for it")

    def factors(self, index):
        """The (old, new) factors of each axis, outermost first."""
        return self.parts.get(index) or [(pair,) for pair in zip(self.old[index], self.new[index])]

    def carry(self, kind):
        """Keep the factors of a folded axis through operators that leave the axis alone."""
        op, out = self.op, self.op.outputs[0]
        rank, found = len(self.old[out]), {}
        product = kind == "BATCH_MATMUL"
        for position, index in enumerate(op.inputs if product or kind in BROADCAST else op.inputs[:1]):
            if index not in self.parts:
                continue
            for axis, pieces in enumerate(self.parts[index]):
                to = axis + rank - len(self.old[index])
                if kind == "TRANSPOSE":
                    to = self.values(1).index(axis)
                elif kind == "FULLY_CONNECTED" and axis == len(self.old[index]) - 1:
                    continue
                elif product and to >= rank - 2:  # rows come from the left matrix and columns from the right one
                    flip = op.builtinOptions.adjY if position else op.builtinOptions.adjX
                    if (to == rank - 1) != (bool(position) != bool(flip)):
                        continue
                    to = rank - 1 if position else rank - 2
                if len(pieces) > 1 and 0 <= to < rank and prod(o for o, _ in pieces) == self.old[out][to] and prod(n for _, n in pieces) == self.new[out][to]:
                    found[to] = pieces
        if found:
            self.parts[out] = [found.get(i, (pair,)) for i, pair in enumerate(zip(self.old[out], self.new[out]))]

    def inside(self, op, dims):
        """Cut a composite through its decomposition when its attributes permit it."""
        options = op.builtinOptions2
        number = options.decompositionSubgraphIndex
        signature_uses = any(s.subgraphIndex == number for s in items(self.model.signatureDefs))
        if signature_uses or number == self.number or any(o is not op for o in subgraph_users(self.model, number)):
            raise Error(f"{self.where} shares its decomposition with another operator")
        if len(items(options.compositeAttributes)):
            try:
                attrs = flexbuffers.Loads(bytes(options.compositeAttributes))
            except (ValueError, TypeError, IndexError, KeyError, OverflowError):
                attrs = None
            # Floats, flags and names cannot hold a length. A whole number can: refuse one that goes into the length being cut.
            changed = {old for i, now in zip(items(op.inputs), dims, strict=True) if i >= 0 for old, new in zip(self.old[int(i)], now, strict=True) if old != new}
            if (options.compositeAttributesFormat != schema.CustomOptionsFormat.FLEXBUFFERS or not isinstance(attrs, dict)
                    or any(n and n % old == 0 for n in whole_numbers(attrs) for old in changed)):
                raise Error(f"{self.where} has composite attributes that may hold a fixed shape")
        untouched, buffers, dims = deepcopy(self.model.subgraphs[number]), len(self.model.buffers), list(dims)
        while True:
            work = Cutter(self.model, number, nested=True, preview=self.preview)
            try:
                work.run({int(i): d for i, d in zip(work.graph.inputs, dims, strict=True)})
                break
            except CallerTable as need:
                position, axis, size = need.args
                del self.model.buffers[buffers:]
                self.model.subgraphs[number] = deepcopy(untouched)
                op.inputs[position] = self.keep_first(int(op.inputs[position]), axis, size)
                dims[position], buffers = self.new[op.inputs[position]], len(self.model.buffers)
        self.notes += work.notes
        self.warnings.update({key: value for key, value in work.warnings.items() if key not in self.warnings})
        self.operands += work.operands
        self.tables.update({(number, *key): value for key, value in work.tables.items()})
        return [work.new[i] for i in work.graph.outputs]

    def span(self, begin, size, was, now):
        """One axis of a slice whose source went from `was` to `now` entries."""
        if was == now or (begin < now and (size == -1 or begin + size <= now)):
            return begin, size
        if begin == 0 and size == was:
            return 0, now
        tail = was - begin - size
        if size > begin + tail and now > begin + tail >= 0:
            self.warn("treats a fixed slice as a crop from both ends, so check which entries it keeps")
            return begin, now - begin - tail
        raise Error(f"{self.where} reads a fixed slice beyond the new length")

    def strided(self, options, was, now, out):
        begin, end, step = self.values(1), self.values(2), self.values(3)
        if options.ellipsisMask or options.newAxisMask or options.offset or len(begin) != len(was):
            raise Error(f"{self.where} uses a slice form this command has no rule for")
        result = []
        output = iter(out)
        for i, (old, size) in enumerate(zip(was, now)):
            shrink = options.shrinkAxisMask >> i & 1
            original = None if shrink else next(output)
            start = None if options.beginMask >> i & 1 else begin[i]
            stop = None if options.endMask >> i & 1 else end[i]
            if old != size:
                if step[i] != 1:
                    raise Error(f"{self.where} steps along the length")
                if start is not None and start < 0:
                    raise Error(f"{self.where} starts at the end of the shortened axis")
                if shrink:
                    if start is not None and start >= size:
                        raise Error(f"{self.where} reads a fixed slice beyond the new length")
                    continue
                first, last, _ = slice(start, stop).indices(size)
                if first >= last:
                    raise Error(f"{self.where} needs a longer input to keep its slice")
                if stop is not None and stop > size and stop != old:
                    self.warn("clips its fixed slice at the new edge")
                original = last - first
            if not shrink:
                result.append(original)
        return tuple(result)

    def stretch(self, kind, was, now, out):
        """Resize only the axes that changed on the input."""
        lead = len(out) - len(was)
        result = []
        for i, size in enumerate(out):
            old, new = (was[i - lead], now[i - lead]) if i >= lead else (1, 1)
            if old != new:
                size = size // old * new
                if kind == "TILE" and size != new:
                    self.warn("repeats a shortened axis and can move the repeated entries")
            result.append(size)
        self.replace(1, result if kind == "BROADCAST_TO" else [r // n for r, n in zip(result, (1,) * lead + tuple(now))])
        return tuple(result)

    def run(self, inputs):
        for index, dims in inputs.items():
            self.new[index] = dims
        for number, op in enumerate(self.graph.operators):
            self.op, kind = op, op_name(self.model, op)
            self.where = f"Operator {number} ({kind})"
            op.inputs = [int(i) for i in items(op.inputs)]
            touched = any(i >= 0 and self.new[i] != self.old[i] for i in op.inputs)
            if not touched:
                self.ops.append(op)
                continue
            if kind not in UNARY | BROADCAST | RESHAPE | {"TRANSPOSE", "FULLY_CONNECTED", "BATCH_MATMUL"} and any(
                has_gaps(axis) for i in op.inputs if i >= 0 for axis in (self.factors(i)[-1:] if kind in NORMALIZE else self.factors(i))
            ):
                self.warn("uses a folded axis where shortening removes entries between the ones it keeps")
            result = self.shape_after(kind)
            for i, index in enumerate(op.outputs):
                self.new[index] = tuple(int(d) for d in (result[i] if isinstance(result, list) else result))
            if kind in UNARY | BROADCAST | NORMALIZE | {"TRANSPOSE", "FULLY_CONNECTED", "BATCH_MATMUL", "CUMSUM", "REVERSE_V2"}:
                self.carry(kind)
            self.ops.append(op)
        for index in self.graph.outputs:
            if any(has_gaps(axis) for axis in self.factors(index)):
                raise Error("An output folds the shortened length into separated groups of entries")
        needed, kept = set(self.graph.outputs), []
        for op in reversed(self.ops):
            if id(op) not in self.copied or needed.intersection(op.outputs):
                kept.append(op)
                needed.update(items(op.inputs))
        self.graph.operators = kept[::-1]
        for tensor, dims in zip(self.graph.tensors, self.new):
            if dims != shape(tensor):
                tensor.shape, tensor.shapeSignature = list(dims), None


def _axes(source, signature, old, chosen):
    """{tensor: axes} of the inputs that carry the length."""
    graph, result = source.model.subgraphs[signature.graph], {}
    for label, index in signature.inputs.items():
        dims = shape(graph.tensors[index])
        axes = [i for i, d in enumerate(dims) if d == old] if chosen is None else chosen.get(label, [])
        if chosen is None and len(axes) > 1:
            raise Error(f"Use --axis for input {label!r} because more than one axis has {old} entries")
        if any(not -len(dims) <= a < len(dims) or dims[a] != old for a in axes):
            raise Error(f"Choose axes of input {label!r} that have {old} entries (its shape is {dims})")
        if axes:
            result[index] = {a % len(dims) for a in axes}
    if not result or chosen and set(chosen) - set(signature.inputs):
        raise Error(f"Choose a length that an input of signature {signature.key!r} has")
    return result


def _shorten(source, old, new, signature, axes, *, preview=False):
    _check_sidecars(source.model)
    if signature is None and len(source.signatures) > 1:
        raise Error(f"Choose one signature of {', '.join(source.signatures)}")
    if signature is not None and signature not in source.signatures:
        raise Error(f"Choose one signature of {', '.join(source.signatures)}")
    key = signature or next(iter(source.signatures))
    if not 0 < new < old:
        raise Error("Choose a new length between zero and the old one")
    graph_number = source.signatures[key].graph
    if not preview and (subgraph_users(source.model, graph_number) or any(
        s.key != key and s.graph == graph_number for s in source.signatures.values()
    )):
        raise Error("The selected graph is also used by another operator or signature")
    chosen = source.signatures[key]
    graph, moved = source.model.subgraphs[chosen.graph], _axes(source, chosen, old, axes)
    work = Cutter(source.model, chosen.graph, preview=preview)
    if axes is None and len(moved) > 1:
        selected = ", ".join(f"{label}:{axis}" for label, i in chosen.inputs.items() if i in moved for axis in sorted(moved[i]))
        work.notes.append(f"Shortening {selected} because each axis has {old} entries.")
    work.run({i: tuple(new if a in where else d for a, d in enumerate(shape(graph.tensors[i]))) for i, where in moved.items()})
    return chosen, work


def _lengths(old):
    yield old // 2
    # If the length holds an odd number of groups, that count has a prime factor p.
    # Splitting into p equal parts keeps whole groups without trying every length.
    remaining, p = old, 2
    while remaining > 1:
        if p * p > remaining:
            p = remaining
        if remaining % p == 0:
            if 2 < p < old:
                yield old // p * (p // 2)
            while remaining % p == 0:
                remaining //= p
        p += 1


def _choices(axes, old):
    repeated = [k for k in axes if len(axes[k]) > 1]
    for new in _lengths(old):
        yield new, axes, bool(repeated)
    # A square mask carries both positions. A data input may have a width equal to the length.
    if len(repeated) == 1 and "mask" not in repeated[0].lower():
        key = repeated[0]
        for axis in axes[key]:
            for new in _lengths(old):
                yield new, {**axes, key: [axis]}, True


def suggestions(source):
    """Preview signatures whose graphs are used only by the selected signature."""
    counts = Counter(signature.graph for signature in source.signatures.values())
    referenced = {number for graph in source.model.subgraphs for op in graph.operators
                  for number in subgraph_references(op)}
    for signature in source.signatures.values():
        if counts[signature.graph] == 1 and signature.graph not in referenced:
            for old, new, axes, explicit in _suggestions_for_signature(source, signature):
                yield signature, old, new, axes, explicit


def _suggestions_for_signature(source, signature):
    """Try one size at a time, keeping the first cut that reaches the end of the graph."""
    graph = source.model.subgraphs[signature.graph]
    sizes = {}
    for key, index in signature.inputs.items():
        tensor = graph.tensors[index]
        if not fixed(tensor) or tensor.type not in NUMPY_TYPES:
            return
        dims = shape(tensor)
        # Skip images with channels first or last, allowing masks such as [1, 1, 1, length]
        # and [1, 1, length, length] beside a sequence.
        if len(dims) == 4 and "mask" not in key.lower():
            _, a, b, c = dims
            if (a in (1, 3, 4) and min(b, c) > 1 and b != c) or (c in (1, 3, 4) and min(a, b) > 1):
                return
        for axis, old in enumerate(dims):
            if old >= 8:  # Smaller dimensions are usually batch sizes, channels or heads.
                sizes.setdefault(old, {}).setdefault(key, []).append(axis)
    # A square without another input of that length could be an image, whatever its channel count.
    for axes in sizes.values():
        if len(axes) == 1:
            key, positions = next(iter(axes.items()))
            if len(positions) > 1 and "mask" not in key.lower():
                return
    for old, axes in sorted(sizes.items()):
        for new, choice, explicit in _choices(axes, old):
            try:
                _shorten(source, old, new, signature.key, choice if explicit else None, preview=True)
            except Exception:
                # A failed shape rule must not interrupt inspection of the rest of the model.
                continue
            yield old, new, choice, explicit
            break


def cut(src, dst, old, new, signature=None, axes=None):
    """Write `src` with its length `old` cut to `new`. `axes` = {input: [axis, ...]} when `old` also names another size."""
    source = Model(src)
    chosen, work = _shorten(source, old, new, signature, axes)
    graph = work.graph
    # Graphs that no signature reaches would still be compiled at load time, so they are left out.
    place = _retain_subgraphs(source.model, sorted({s.graph for s in source.signatures.values()}))
    for sig in items(source.model.signatureDefs):
        sig.subgraphIndex = place[sig.subgraphIndex]
    with staging(dst, [src]) as temporary:
        storage(source.model, set(range(1, len(source.model.buffers))))
        result = write_verified(temporary, source.model, source.archive())
        _verify(result, result.signatures[chosen.key])
        size = len(result.data)
    return {"signature": chosen.key, "inputs": {k: shape(graph.tensors[i]) for k, i in chosen.inputs.items()},
            "outputs": {k: shape(graph.tensors[i]) for k, i in chosen.outputs.items()},
            "operands": work.operands, "tables": len(work.tables), "notes": [*work.notes, *work.warnings.values()], "bytes": size}


def _verify(source, signature):
    """Run the new file on zeros and compare the shape of every tensor with what the runtime computes."""
    graph = source.model.subgraphs[signature.graph]
    runner = CpuRunner(source, signature, preserve=True)
    values = {}
    for label, i in signature.inputs.items():
        tensor = graph.tensors[i]
        if tensor.type not in NUMPY_TYPES:
            raise Error(f"Cut cannot verify the input type of {label!r}")
        values[label] = np.zeros(shape(tensor), NUMPY_TYPES[tensor.type])
    runner.invoke(values)
    for op in graph.operators:
        for index in items(op.outputs):
            actual = tuple(runner.tensor(int(index)).shape)
            if actual != shape(graph.tensors[index]):
                raise Error(f"Keep the source because {op_name(source.model, op)} gives {actual}, not {shape(graph.tensors[index])}")


def real_entries(signature, case):
    """The number under `valid` in a case, or None. If the model has an input of this name, all inputs stand under SIGNATURE/."""
    if "valid" not in case.values or "valid" in signature.inputs and not all(
            f"{signature.key}/{label}" in case.values for label in signature.inputs):
        return None
    valid = case.values["valid"]
    if valid.ndim or valid.dtype.kind not in "iu" or valid < 1:
        raise Error(f"Supply a positive whole number of real entries in {case.path}")
    return int(valid)


def compare_cut(base, short, cases, signature=None, *, reference=False, answers=None):
    """Compare the short form with the full one on cases (or their files) padded to the full length.

    When `valid` is set, output axes that shorten in proportion to an input axis keep only the entries it covers:
    `valid` itself for a sequence, 256 times `valid` for a vocoder that writes 256 samples a frame. `answers` collects
    the compared entries of the full form's outputs by name.
    """
    full, small = Model(base), Model(short)
    key = signature or next(iter(small.signatures))
    left, right = full.signatures[key], small.signatures[key]
    graphs = full.model.subgraphs[left.graph], small.model.subgraphs[right.graph]
    runners = CpuRunner(full, left, reference=reference), CpuRunner(small, right, reference=reference)
    rows = []

    def sizes(index):
        dims, now = shape(graphs[0].tensors[index[0]]), shape(graphs[1].tensors[index[1]])
        return tuple(zip(dims, now, strict=True))

    input_sizes = {k: sizes((i, right.inputs[k])) for k, i in left.inputs.items()}
    shortened = {(old, new) for dims in input_sizes.values() for old, new in dims if old != new}
    fit = min((new for _, new in shortened), default=None)

    def kept(old, new, limit):
        covered = [limit * old // a for a, b in shortened if old * b == new * a] if limit is not None else []
        return max(1, min([new, *covered]))

    def first(array, dims, limit=None):
        return array[tuple(slice(kept(old, new, limit)) if old != new else slice(None) for old, new in dims)]

    for case in (c for given in cases for c in ([given] if isinstance(given, Case) else load_cases([given]))):
        values = input_values(full, left, case.values)
        limit = real_entries(left, case)
        if None not in (limit, fit) and limit > fit:
            raise Error(f"Choose cases that fit the new length ({case.path} has {limit} real entries)")
        cuts = {label: np.require(first(array, input_sizes[label]), requirements="C") for label, array in values.items()}
        a, b = runners[0].call(values), runners[1].call(cuts)
        for label in a:
            dims = sizes((left.outputs[label], right.outputs[label]))
            wanted = first(a[label], dims, limit)
            if answers is not None:
                answers.setdefault(label, []).append(wanted)
            rows.append((case.path.name, label, output_metrics(wanted, first(b[label], dims, limit))))
    return rows


def repeated(source, signature, moved, values, valid, count):
    """The same inputs with `count` real entries: the first `valid` again and again, then the padding as it was.

    The kind of the mask, the range of the indices and the size of the numbers stay those of the app. Positions
    (0, 1, 2, ...) go on, and an input that only holds the length gets the new one.
    """
    result = {}
    for label, i in signature.inputs.items():
        value, axes = values[label], moved.get(i, ())
        for axis in axes:
            entries = np.arange(value.shape[axis])
            entries[valid:count] %= valid
            longer = value.take(entries, axis)
            line = np.moveaxis(value, axis, 0)[:valid]
            if len(axes) == 1 < valid and value.dtype.kind in "iu" and np.all(line[1:] == line[:-1] + 1):
                more = np.arange(valid, count, dtype=value.dtype).reshape(-1, *[1] * (value.ndim - 1))
                np.moveaxis(longer, axis, 0)[valid:count] = line[:1] + more
            value = longer
        if not axes and value.dtype.kind in "iuf" and value.size and np.all(value == valid):
            value = np.full_like(value, count)
        result[label] = value
    return result


def proven_length(base, key, old, new, axes, cases, agreed, *questions):
    """Up to how many real entries a shorter form is right, and the cases = (name, inputs, real entries) up to there.

    `agreed` says for each case whether the answers were the same. A model can look past the end of the input, so a
    form can fail only when it is nearly full. Between the longest case that agreed and the shortest that did not, or
    the full form, each question(name, inputs, real entries) is asked about the longest case, repeated. The first finds
    the number, so it should be a quick one, and the next ones confirm it or lower it.
    """
    def entries(case):
        return new if case[2] is None else case[2]

    beyond = min((entries(case) for case, same in zip(cases, agreed, strict=True) if not same), default=new + 1)
    cases = [case for case in cases if entries(case) < beyond]
    if not cases:
        return 0, []
    source = Model(base)
    signature = source.signatures[key]
    moved = _axes(source, signature, old, axes)
    longest = max(cases, key=entries)
    for agrees in questions:
        most, count = entries(longest), beyond - 1
        while beyond - most > 1:
            try:
                same = agrees(f"{longest[0]}, repeated to {count} entries",
                              repeated(source, signature, moved, longest[1], longest[2], count), count)
            except (ValueError, RuntimeError, OverflowError):  # the model does not take this input
                same = False
            most, beyond = (count, beyond) if same else (most, count)
            count = (most + beyond) // 2
    return most, cases


def same_on_cpu(base, short, signature, min_db):
    """The question for proven_length whether both forms give the same answers on this CPU."""
    prefix = f"{signature.key}/" if "valid" in signature.inputs else ""

    def agrees(name, values, count):
        case = Case(Path(name), {"valid": np.array(count), **{prefix + k: v for k, v in values.items()}})
        return all(row[2][0] >= min_db for row in compare_cut(base, short, [case], signature.key))

    return agrees


def limit_on_cases(base, short, key, old, new, axes, cases, rows, min_db):
    """Up to how many real entries the shorter form is right, from the rows that compare_cut gave for the cases."""
    source = Model(base)
    signature = source.signatures[key]
    size = len(signature.outputs)
    known = [(case.path.name, input_values(source, signature, case.values), real_entries(signature, case)) for case in cases]
    agreed = [all(row[2][0] >= min_db for row in rows[i:i + size]) for i in range(0, len(rows), size)]
    return proven_length(base, key, old, new, axes, known, agreed, same_on_cpu(base, short, signature, min_db))[0]


def compare_on_random_inputs(base, short, key, old, axes, fills, min_db, *, details=None):
    """Compare both forms on random inputs with `fills` real entries, the most first.

    Returns the rows and the most real entries up to which the answers agree, or 0 if random inputs do not show any.
    A file does not say whether its mask multiplies or adds, so both kinds are tried. Agreement counts only when
    every output that the model computes has changed with the input, in the entries that are compared.
    For auto, put fresh cases at the chosen limit and any probe diagnostics in details.
    """
    source, small, tried, partial = Model(base), Model(short), [], []
    signature, target = source.signatures[key], small.signatures[key]
    graph, moved = source.model.subgraphs[signature.graph], _axes(source, signature, old, axes)
    computed = {label for label, i in signature.outputs.items() if i in graph.inputs or not constant(source.model, graph.tensors[i])}

    sizes, unknown = index_ranges(source.model, graph)  # an index has to fit into the tables of both forms
    small_sizes, small_unknown = index_ranges(small.model, small.model.subgraphs[target.graph])
    for label, i in signature.inputs.items():
        j = target.inputs[label]
        if j in small_sizes:
            sizes[i] = min(small_sizes[j], sizes.get(i, small_sizes[j]))
        if j in small_unknown:
            unknown.add(i)

    def samples(fills, additive):
        return random_cases(source, signature, moved, fills, additive=additive, ranges=(sizes, unknown))

    def run(fills, additive, answers=None):
        cases = samples(fills, additive)
        rows, size = compare_cut(base, short, cases, key, answers=answers), len(signature.outputs)
        return rows, [all(row[2][0] >= min_db for row in rows[i:i + size]) for i in range(0, len(rows), size)]

    def changed(one, other):
        shared = tuple(map(slice, map(min, one.shape, other.shape)))
        return not np.array_equal(one[shared], other[shared])

    def result(rows, limit, additive, reason=None):
        if details is not None:
            details["reason"] = reason
            counts = fills if limit == fills[0] else (limit, max(1, limit * 3 // 4))
            details["cases"] = samples(counts, additive) if limit else []
        return rows, limit

    def probe(counts, additive):
        answers = {}
        rows, good = run(counts, additive, answers)
        reason = None
        if any(metrics[2] for _, _, metrics in rows):
            reason = "non-finite reference"
        elif not computed:
            reason = "no computed outputs"
        else:
            for label in sorted(computed):
                if not changed(*answers[label]):
                    why = "all zero" if not any(np.any(a) for a in answers[label]) else "unchanged"
                    reason = f"{label} {why}"
                    break
        if details is not None and reason:
            mask = "additive mask" if additive else "0/1 mask" if floats else "random inputs"
            details.setdefault("skipped", []).append(f"{mask} ({reason})")
        return rows, good, reason

    floats = any(graph.tensors[i].type in (TYPE.FLOAT16, TYPE.FLOAT32) for i in mask_inputs(graph, signature, moved, sizes.keys() | unknown))
    for additive in (False, True) if floats else (False,):
        rows, good, reason = probe(fills, additive)
        if not reason:
            if all(good):
                return result(rows, fills[0], additive)
            if good[-1]:
                partial.append((additive, rows))
        tried.append((rows, additive, reason))

    rows, additive, reason = max(tried, key=lambda t: (not t[2], min((r[2][0] for r in t[0]), default=0)))
    best = 0, rows, additive, reason
    for additive, rows in partial:  # the end of the input matters, so find how much of it has to stay free
        most, too_many = fills[-1], fills[0]
        while too_many - most > 1:
            middle = (most + too_many) // 2
            more, passed = run((middle,), additive)
            rows += more
            most, too_many = (middle, too_many) if passed[0] else (most, middle)
        if most > best[0]:
            # A count tested second uses a different seed when it becomes the
            # first case. Check both cases at the proposed limit before reporting it.
            more, passed, reason = probe((most, max(1, most * 3 // 4)), additive)
            rows += more
            if not reason and all(passed):
                best = most, rows, additive, None
            elif not best[0] and rows is best[1]:
                best = 0, rows, additive, reason
    return result(best[1], best[0], best[2], best[3])

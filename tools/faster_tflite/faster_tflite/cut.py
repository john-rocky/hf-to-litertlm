"""A shorter form of a fixed-length model, made from its file alone.

Many exports hold one length, so a short input is padded and costs as much as the longest one. `cut` follows that
length from the inputs through the graph and rewrites shape operands and tables for a shorter prefix.
"""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import partial
from math import prod
from pathlib import Path

import numpy as np
from flatbuffers import flexbuffers

from . import relative
from .model import (
    OP, TYPE, Error, Model, append_buffer, append_tensor, fixed, items, name, op_name, operation, schema,
    shape, small_weights, staging, storage, write_verified,
)
from .accept import (
    CutComparison, Gate, nonfinite, passes, probe_ranges, random_gate, rate_entries, settled, verify as verify_outputs, worst_db,
)
from .probe import mask_inputs, mask_values, random_cases
from .runtime import NUMPY_TYPES, Case, CpuRunner, input_values, load_cases, matched
from .transforms import _check_sidecars, _retain_subgraphs, constant, isolate_signatures, subgraph_references, sum_means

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

_masks = ContextVar("mask_outputs", default=())


@contextmanager
def mask_outputs(*names):
    token = _masks.set(frozenset(names))
    try:
        yield
    finally:
        _masks.reset(token)


def whole_numbers(value):
    """Every integer inside a composite's attributes, whatever they are nested in."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [n for v in value for n in whole_numbers(v)]
    return [value] if type(value) is int else []


class Uneven(Error):
    """The new length leaves `left` entries over where the model folds an axis into groups of `group`.

    The axis has `before` entries in the full form and `now` in the shorter one. It can run at another rate than
    the input.
    """

    def __init__(self, message, left, group, before, now):
        super().__init__(message)
        self.left, self.group, self.before, self.now = left, group, before, now

    def distance(self, old, new, up):
        """How far the input length must move from `new`, at least, until the axis can fill whole groups."""
        entries = self.group - self.left if up else self.left
        if (self.before, self.now) == (old, new):
            return entries
        # At an unknown rate, a step of d moves the axis by at most the ceiling of d * (before - now + 1) / (old - new).
        return (entries - 1) * (old - new) // (self.before - self.now + 1) + 1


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
                raise Uneven("Choose a length that fills whole groups", now[k] % rest, rest, before[k], now[k])
            pieces[own[-1]] = pieces[own[-1]][0], now[k] // rest  # the outermost piece of the axis shrinks
        for k in b:
            low = inside(after, b, k)
            parts[k] = tuple(pieces[m] for m in reversed(pieces) if low <= m < low * after[k])
            result[k] = prod(new for _, new in parts[k])
    return tuple(result), parts


def subgraph_users(model, number):
    return [op for graph in model.subgraphs for op in graph.operators if number in subgraph_references(op)]


def has_gaps(pieces):
    """Whether shortening one axis removes entries between the ones we keep."""
    for at, (old, new) in enumerate(pieces):
        if old != new and any(n > 1 for _, n in pieces[:at]):
            return True
    return False


class InputLength(Error):
    """A join needs an axis of an input that the command left alone."""

    def __init__(self, message, index, axis, size):
        super().__init__(message)
        self.index, self.axis, self.size = index, axis, size


class CallerTable(Exception):
    """A decomposition reads a table that its caller holds at full length: (input position, axis, size)."""


class Cutter:
    def __init__(self, model, number, nested=False, preview=False, users=None):
        self.preview = preview
        self.users = users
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
        self.reader = dict.fromkeys(self.graph.outputs)
        for op in self.graph.operators:
            for i in items(op.inputs):
                self.reader[i] = None if i in self.reader else op
        self.replaced = set()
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

    def replace(self, position, values, inputs=None):
        inputs = self.op.inputs if inputs is None else inputs
        if values == self.integers(inputs[position]):
            return
        tensor = self.graph.tensors[inputs[position]]
        buffer = append_buffer(self.model, np.array(values, "<i4" if tensor.type == TYPE.INT32 else "<i8"))
        inputs[position] = self.tensor(f"{name(tensor.name)}/cut_{len(self.new)}", tensor.type, shape(tensor), buffer)
        self.operands += 1

    def tensor(self, tag, kind, dims, buffer=0):
        index = append_tensor(self.graph, tag, kind, dims, buffer)
        self.old.append(tuple(dims))
        self.new.append(tuple(dims))
        return index

    def keep_first(self, index, axis, size, pieces=None):
        return self.keep(index, axis, size, pieces=pieces)

    def keep(self, index, axis, size, *, pieces=None, window=None):
        """Copy the part of a table that this reader uses."""
        if self.new[index][axis] == size:
            return index
        dims = list(self.new[index])
        dims[axis] = size
        key = (index, tuple(dims), pieces, window)
        if key in self.tables:
            return self.tables[key]
        tensor = self.graph.tensors[index]
        tag = f"{name(tensor.name)}/first_{size}"
        if window:
            tag = f"{name(tensor.name)}/relative_{window.start}_{size}"
        if index in self.graph.inputs:
            if self.nested:
                raise CallerTable(list(self.graph.inputs).index(index), axis, size)
            raise InputLength(f"{self.where} needs another axis of input {name(tensor.name)!r} shortened with --axis",
                              index, axis, size)
        q = tensor.quantization
        if q is not None and len(items(q.scale)) > 1 and q.quantizedDimension == axis:
            raise Error(f"{self.where} reads a table quantized along its length")
        if constant(self.model, tensor):
            data = np.frombuffer(self.model.buffers[tensor.buffer].data, np.uint8)
            if tensor.sparsity is not None or not prod(self.new[index]) or data.size % prod(self.new[index]):
                raise Error(f"{self.where} reads a table with packed entries")
            data = data.reshape(*self.new[index], -1)
            if pieces:
                # Repeated masks can fold heads and time together. Check the
                # copies before interpreting an otherwise ambiguous table.
                groups, width = pieces
                blocks = data.reshape(*data.shape[:axis], groups[0], width[0], *data.shape[axis+1:])
                first = np.take(blocks, [0], axis=axis)
                if not np.all(blocks == first):
                    raise Error(f"{self.where} would cut the wrong entries of a folded table")
                part = np.ascontiguousarray(blocks[(slice(None),) * (axis+1) + (slice(width[1]),)])
            elif window:
                part = window.crop(data, axis)
            else:
                part = np.ascontiguousarray(data[(slice(None),) * axis + (slice(size),)])
            result = self.tensor(tag, tensor.type, dims, append_buffer(self.model, part))
            kept = f"the first {size} of {self.new[index][axis]} entries"
            if window:
                kept = f"columns {window.start} to {window.start + window.size - 1} of {window.width}"
            self.notes.append(f"kept {kept} of {name(tensor.name)[-60:]} {self.new[index]}")
        else:
            result = self.copy_table(index, axis, size, dims, tag, window)
        self.graph.tensors[result].quantization = q
        self.old[result] = self.old[index]
        self.tables[key] = result
        return result

    def copy_table(self, index, axis, size, dims, tag, window):
        """Copy only through operators that keep the same entries when cropped."""
        first = f"{self.where} cannot trace the length through {name(self.graph.tensors[index].name)[-60:]} {self.old[index]}"
        op = self.made.get(index)
        if op is None:
            raise Error(first)
        kind, options = op_name(self.model, op), op.builtinOptions
        ins = list(map(int, op.inputs))
        version = self.model.operatorCodes[op.opcodeIndex].version
        if kind in UNARY:
            ins[0] = self.keep(ins[0], axis, size, window=window)
        elif kind in BROADCAST - {"SELECT"} or kind == "BROADCAST_TO":
            if kind == "BROADCAST_TO":
                self.replace(1, dims, ins)
            for p, i in enumerate(ins[:1] if kind == "BROADCAST_TO" else ins):
                own = axis - len(dims) + len(self.new[i])
                if own >= 0 and self.new[i][own] != 1:
                    ins[p] = self.keep_first(i, own, size)
        elif kind == "TRANSPOSE":
            ins[0] = self.keep(ins[0], self.integers(ins[1])[axis], size, window=window)
        elif window and kind == "FULLY_CONNECTED" and axis == len(dims) - 1:
            for p in range(1, len(ins)):
                if ins[p] >= 0:
                    ins[p] = self.keep(ins[p], 0, size, window=window)
        elif window and kind in {"RESHAPE", "FULLY_CONNECTED"}:
            before, after = self.new[ins[0]], self.new[index]
            if kind == "FULLY_CONNECTED":
                before, after = before[:-1], after[:-1]
            found = window.through_view(before, after, axis)
            if found is None:
                raise Error(first)
            own, count, view = found
            ins[0] = self.keep(ins[0], own, count, window=view)
            if kind == "RESHAPE":
                ins, options, version = ins[:1], schema.ReshapeOptionsT(newShape=dims), 1
        elif kind in RESHAPE:
            if len(ins) > 1 and ins[1] >= 0:
                self.integers(ins[1])
            before = self.new[ins[0]]
            try:
                target = regroup(self.new[index], before, dims)
            except Uneven:
                target = None
            if target is None or any(has_gaps(a) for a in target[1]):
                raise Error(first)
            for a, (old, new) in enumerate(zip(before, target[0])):
                if old != new:
                    ins[0] = self.keep_first(ins[0], a, new)
            kind, ins, options, version = "RESHAPE", ins[:1], schema.ReshapeOptionsT(newShape=dims), 1
        elif kind == "EMBEDDING_LOOKUP" and axis == 0 and len(self.new[ins[0]]) == 1:
            # A prefix of the output needs only the leading lookup IDs. Keep the vocabulary intact.
            ins[0] = self.keep_first(ins[0], 0, size)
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

    def fixed_table(self, index):
        if index in self.graph.inputs:
            return False
        op = self.made.get(index)
        if op is None:
            return constant(self.model, self.graph.tensors[index])
        return (op_name(self.model, op) in {"DEQUANTIZE", "FULLY_CONNECTED", "RESHAPE", "TRANSPOSE"}
                and all(self.fixed_table(i) for i in op.inputs if i >= 0))

    def relative_positions(self, result):
        op = self.op
        out, table = op.outputs[0], op.inputs[1]
        length, width = self.old[out][-2:]
        size = result[-2]
        if size >= length:
            return False
        found = relative.block(self, out)
        if not found:
            return False
        path, (center, sign) = found
        if any(map(has_gaps, self.factors(op.inputs[0]))):
            raise Error(f"{self.where} takes the distance between entries, and shortening removes some between them")
        if result[:-2] != self.old[out][:-2] or not self.fixed_table(table):
            raise Error(f"{self.where} needs a fixed relative position table and batch")
        # For an even table keep the spare column on its original side.
        span = 2 * size - width % 2
        start = center - size + 1 - int(width % 2 == 0 and center >= length)
        axis = len(self.old[table]) - (2 if op.builtinOptions.adjY else 1)
        op.inputs[1] = self.keep(table, axis, span, window=relative.Window(width, start, span, sign < 0))
        offset = center - start if sign > 0 else start + span - 1 - center
        relative.rewrite(self, path, size, span, offset)
        return True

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
                    pieces = next((v for v in layouts if has_gaps(v)), None)
                    index = int(self.op.inputs[p])
                    if pieces and (len(pieces) != 2 or pieces[0][0] != pieces[0][1]
                                   or not constant(self.model, self.graph.tensors[index])):
                        raise Error(f"{self.where} would cut the wrong entries of a folded table")
                    self.op.inputs[p] = self.keep_first(index, own, size, pieces)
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
            message = f"{self.where} folds the length into another axis ({was[0]} to {out})"
            try:
                found = regroup([o for o, _ in pieces], out, [n for _, n in pieces])
            except Uneven as error:
                raise Uneven(message, error.left, error.group, error.before, error.now) from None
            if found is None:
                raise Error(message)
            result, self.parts[op.outputs[0]] = found
            if kind == "RESHAPE":
                if len(op.inputs) > 1 and op.inputs[1] >= 0:
                    self.replace(1, [n if v != -1 else -1 for v, n in zip(self.values(1), result)])
                if options is not None:
                    options.newShape = list(result)
            elif kind == "SQUEEZE" and (options is None or not len(items(options.squeezeDims))):
                op.builtinOptionsType = schema.BuiltinOptions.SqueezeOptions
                op.builtinOptions = schema.SqueezeOptionsT(squeezeDims=[i for i, d in enumerate(was[0]) if d == 1])
            return result
        if kind == "TRANSPOSE":
            return tuple(x[0][i] for i in self.values(1))
        if kind == "FULLY_CONNECTED":
            if x[0][-1] != x[1][-1] or was[0][-1] != was[1][-1]:
                raise self.trained_weights()
            data, weights = map(self.factors, op.inputs[:2])
            if data[-1] != weights[-1] and any(map(has_gaps, (data[-1], weights[-1]))):
                raise Error(f"{self.where} multiplies folded axes that keep different entries")
            if x[0][-1] != was[0][-1]:
                self.warn("multiplies along the shortened axis and can give different answers")
            rows, parts = x[0][:-1], data[:-1]
            if options is None or not options.keepNumDims:
                rows = (prod(rows),)
                parts = [tuple(piece for axis in parts for piece in axis if piece[0] != 1)]
            self.parts[op.outputs[0]] = parts + weights[:1]
            return (*rows, x[1][0])
        if kind == "BATCH_MATMUL":
            flip = bool(options.adjX), bool(options.adjY)
            contract = -2 if flip[0] else -1, -1 if flip[1] else -2
            inner = tuple(d[a] for d, a in zip(x, contract))
            if inner[0] != inner[1]:
                for p, axis in enumerate(contract):
                    i = op.inputs[p]
                    if i in self.graph.inputs and inner[p] == was[p][axis] > inner[1-p]:
                        raise InputLength(str(self.trained_weights()), i, axis % len(x[p]), inner[1-p])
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
        if kind == "DYNAMIC_UPDATE_SLICE":
            if x[2] != was[2] or len(x[0]) != len(x[1]) or any(b > a for a, b in zip(*x[:2])):
                raise Error(f"{self.where} update does not fit the shortened tensor")
            if constant(self.model, self.graph.tensors[op.inputs[2]]):
                if any(s < 0 or s + b > a for s, a, b in zip(self.values(2), *x[:2])):
                    raise Error(f"{self.where} would move the update to fit the new length")
            else:
                self.warn("needs start coordinates that keep the entire update inside the new shape")
            if x[1] != was[1]:
                self.warn("shortens the update, so compare only the updated prefix")
            return x[0]
        if kind == "SLICE":
            if not constant(self.model, self.graph.tensors[op.inputs[1]]):
                size = self.values(2)
                if any(not 0 < k <= n for k, n in zip(size, x[0], strict=True)):
                    raise Error(f"{self.where} needs a fixed size within the new length")
                self.warn("needs runtime starts within the new length")
                return tuple(size)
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
            sizes = self.values(1)
            if -1 in sizes:
                sizes[sizes.index(-1)] = x[0][axis] - sum(n for n in sizes if n != -1)
            return [tuple(n if i == axis else d for i, d in enumerate(x[0])) for n in sizes]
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
            data, indices = map(self.factors, op.inputs)
            if data[:batch] != indices[:batch] or has_gaps(data[axis]):
                raise Error(f"{self.where} cannot match the indices to the shortened entries")
            self.parts[op.outputs[0]] = data[:axis] + indices[batch:] + data[axis + 1:]
            if x[0][axis] != was[0][axis]:
                if not constant(self.model, self.graph.tensors[op.inputs[1]]):
                    self.warn("needs indices within the new length")
                    return x[0][:axis] + x[1][batch:] + x[0][axis + 1:]
                picks = self.values(1)
                if not batch and x[1] == (was[0][axis],) and picks == list(range(was[0][axis])):
                    op.inputs[1] = self.keep_first(int(op.inputs[1]), 0, x[0][axis])
                    self.parts[op.outputs[0]] = data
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
                if constant(self.model, self.graph.tensors[op.inputs[0]]):
                    if any(not 0 <= i < x[1][0] for i in self.values(0)):
                        raise Error(f"{self.where} would shorten the vocabulary it reads")
                else:
                    self.warn("needs indices within the new length")
            self.parts[op.outputs[0]] = self.factors(op.inputs[0]) + self.factors(op.inputs[1])[1:]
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
                elif product and to >= rank - 2:  # rows come from the left matrix and columns from the right one
                    flip = op.builtinOptions.adjY if position else op.builtinOptions.adjX
                    if (to == rank - 1) != (bool(position) != bool(flip)):
                        continue
                    to = rank - 1 if position else rank - 2
                if len(pieces) > 1 and 0 <= to < rank and prod(o for o, _ in pieces) == self.old[out][to] and prod(n for _, n in pieces) == self.new[out][to]:
                    found[to] = pieces
        if found:
            self.parts[out] = [found.get(i, (pair,)) for i, pair in enumerate(zip(self.old[out], self.new[out]))]

    def carry_same(self, op):
        """Keep the factors of a folded axis that keeps its place and its sizes, as the batch does in a split."""
        for out in op.outputs:
            for index in op.inputs:
                if out in self.parts or index not in self.parts or len(self.old[index]) != len(self.old[out]):
                    continue
                pairs = list(zip(self.old[out], self.new[out]))
                same = [len(pieces) > 1 and pair == before for pieces, pair, before in
                        zip(self.parts[index], pairs, zip(self.old[index], self.new[index]))]
                if any(same):
                    self.parts[out] = [pieces if keep else (pair,) for pieces, keep, pair in zip(self.parts[index], same, pairs)]

    def inside(self, op, dims):
        """Cut a composite through its decomposition when its attributes permit it."""
        options = op.builtinOptions2
        number = options.decompositionSubgraphIndex
        signature_uses = any(s.subgraphIndex == number for s in items(self.model.signatureDefs))
        if self.users is None:
            self.users = Counter(i for graph in self.model.subgraphs for node in graph.operators
                                 for i in subgraph_references(node))
        if signature_uses or number == self.number or self.users[number] != 1:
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
            work = Cutter(self.model, number, nested=True, preview=self.preview, users=self.users)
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
        if size == 1 and begin == was - 1:
            self.warn("selects the new last entry, which can differ from the original last entry")
            return now - 1, 1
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
                if step[i] <= 0 or shrink and step[i] != 1:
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
                original = len(range(first, last, step[i]))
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

    def mask_table(self, lengths, kind):
        """Recognize independent ramps. Only change declared graph outputs."""
        y, = self.op.outputs
        if y not in self.requested and not (self.preview and y in self.graph.outputs):
            return
        for slot, i in enumerate(self.op.inputs):
            other = self.op.inputs[1-slot]
            if prod(self.old[other]) != 1 or constant(self.model, self.graph.tensors[other]):
                continue
            dims = self.old[i]
            n = prod(dims)
            if n <= 1 or n not in dims:
                continue
            root = i
            while root in self.made:
                op = self.made[root]
                if op_name(self.model, op) not in RESHAPE | {"CAST"}:
                    break
                root = op.inputs[0]
            t = self.graph.tensors[root]
            dtype = NUMPY_TYPES.get(t.type)
            if (not constant(self.model, t) or t.sparsity or dtype is None or dtype.kind not in "iuf"
                    or len(items(getattr(t.quantization, "scale", None)))):
                continue
            data = np.frombuffer(self.model.buffers[t.buffer].data, dtype)
            if data.size != n or not np.array_equal(data, np.arange(n)):
                continue
            # A frame ramp may use a length derived earlier from audio.
            sizes = {b for a, b in lengths if a == n} | {
                b for before, after in zip(self.old, self.new)
                for a, b in zip(before, after) if a == n and 0 < b < a}
            if not sizes:
                continue
            if len(sizes) > 1:
                if y in self.requested:
                    raise Error(f"{self.where} has an ambiguous mask length")
                return
            size = sizes.pop()
            if y in self.requested:
                self.op.inputs[slot] = self.keep_first(i, dims.index(n), size)
                self.mask_roots.add(y)
            else:
                target = tuple(size if d == n else d for d in self.old[y])
                self.mask_shapes[y] = (target, kind in {"EQUAL", "NOT_EQUAL"})
            return

    def run(self, inputs):
        self.requested = set()
        if not self.nested:
            for label in _masks.get():
                ids = [i for i in self.graph.outputs if name(self.graph.tensors[i].name) == label]
                if len(ids) != 1:
                    raise Error(f"Choose one exported mask tensor named {label!r}")
                self.requested.update(ids)
        self.mask_shapes = {}
        self.mask_roots = set()
        lengths = {(a, b) for i, dims in inputs.items() for a, b in zip(self.old[i], dims) if a > b > 0}
        for index, dims in inputs.items():
            self.new[index] = dims
        for number, op in enumerate(self.graph.operators):
            if id(op) in self.replaced:
                continue
            self.op, kind = op, op_name(self.model, op)
            self.where = f"Operator {number} ({kind})"
            op.inputs = [int(i) for i in items(op.inputs)]
            if kind in {"LESS", "LESS_EQUAL", "GREATER", "GREATER_EQUAL", "EQUAL", "NOT_EQUAL"}:
                self.mask_table(lengths, kind)
            if self.preview and kind in {"CAST", "LOGICAL_NOT"} and op.inputs[0] in self.mask_shapes:
                self.mask_shapes[op.outputs[0]] = self.mask_shapes[op.inputs[0]]
            touched = any(i >= 0 and self.new[i] != self.old[i] for i in op.inputs)
            if not touched:
                self.ops.append(op)
                continue
            if kind not in UNARY | BROADCAST | RESHAPE | {"TRANSPOSE", "FULLY_CONNECTED", "BATCH_MATMUL", "GATHER"} and any(
                has_gaps(axis) for i in op.inputs if i >= 0 for axis in (self.factors(i)[-1:] if kind in NORMALIZE else self.factors(i))
            ):
                self.warn("uses a folded axis where shortening removes entries between the ones it keeps")
            result = self.shape_after(kind)
            if kind == "BATCH_MATMUL" and self.relative_positions(result):
                continue
            for i, index in enumerate(op.outputs):
                self.new[index] = tuple(int(d) for d in (result[i] if isinstance(result, list) else result))
            if kind in UNARY | BROADCAST | NORMALIZE | {"TRANSPOSE", "BATCH_MATMUL", "CUMSUM", "REVERSE_V2"}:
                self.carry(kind)
            else:
                self.carry_same(op)
            self.ops.append(op)
        if self.requested != self.mask_roots:
            raise Error("Choose a zero-based comparison mask matching a shortened axis")
        for index in self.graph.outputs:
            if any(has_gaps(axis) for axis in self.factors(index)):
                raise Error("An output folds the shortened length into separated groups of entries")
        needed, kept = set(self.graph.outputs), []
        for op in reversed(self.ops):
            if id(op) not in self.copied or needed.intersection(op.outputs):
                kept.append(op)
                needed.update(items(op.inputs))
        self.graph.operators = kept[::-1]
        # A table that no operator reads any more would otherwise keep its buffer alive.
        for index, tensor in enumerate(self.graph.tensors):
            if index not in needed and constant(self.model, tensor):
                tensor.buffer = 0
        for tensor, dims in zip(self.graph.tensors, self.new):
            if dims != shape(tensor):
                if len(items(tensor.shapeSignature)):
                    tensor.shapeSignature = [s if a == b else b for s, a, b in
                                             zip(tensor.shapeSignature, shape(tensor), dims, strict=True)]
                tensor.shape = list(dims)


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


def _changes(source, sig, lengths, axes):
    """Resolve all axes against the original shapes before applying any cut."""
    graph = source.model.subgraphs[sig.graph]
    explicit = {}
    for label, positions in (axes or {}).items():
        if label not in sig.inputs:
            raise Error(f"Choose a length that an input of signature {sig.key!r} has")
        dims = shape(graph.tensors[sig.inputs[label]])
        for axis in positions:
            if not -len(dims) <= axis < len(dims) or dims[axis] not in lengths:
                raise Error(f"Choose axes of input {label!r} that have a requested length (its shape is {dims})")
            explicit.setdefault(dims[axis], {}).setdefault(label, []).append(axis)
    changes, moved = {}, {}
    for old, new in lengths.items():
        if not 0 < new < old:
            raise Error("Choose a new length between zero and the old one")
        for index, positions in _axes(source, sig, old, explicit.get(old)).items():
            dims = changes.setdefault(index, list(shape(graph.tensors[index])))
            moved.setdefault(index, set()).update(positions)
            for axis in positions:
                dims[axis] = new
    return {i: tuple(dims) for i, dims in changes.items()}, moved


def _signature_key(source, signature):
    if signature is None and len(source.signatures) == 1:
        return next(iter(source.signatures))
    if signature not in source.signatures:
        raise Error(f"Choose one signature of {', '.join(source.signatures)}")
    return signature


def _shorten(source, old, new, signature, axes, *, preview=False, lengths=None):
    _check_sidecars(source.model)
    key = _signature_key(source, signature)
    if not 0 < new < old:
        raise Error("Choose a new length between zero and the old one")
    if not preview:
        isolate_signatures(source, {key})
        if subgraph_users(source.model, source.signatures[key].graph):
            raise Error("The selected graph is also used by another operator")
    chosen = source.signatures[key]
    changes, _ = _changes(source, chosen, lengths or {old: new}, axes)
    work = Cutter(source.model, chosen.graph, preview=preview)
    work.run(changes)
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


def _linked(source, old, new, signature, axes):
    """Retry from the original graph so a newly discovered input changes all its readers."""
    lengths = {old: new}
    selected = {label: list(positions) for label, positions in (axes or {}).items()}
    while True:
        try:
            _shorten(source, old, new, signature, selected or None, preview=True, lengths=lengths)
            return lengths, selected
        except InputLength as need:
            sig = source.signatures[signature or next(iter(source.signatures))]
            graph = source.model.subgraphs[sig.graph]
            label = next(k for k, i in sig.inputs.items() if i == need.index)
            size = shape(graph.tensors[need.index])[need.axis]
            if (size == old or lengths.get(size, need.size) != need.size
                    or need.axis in selected.get(label, ()) or not 0 < need.size < size):
                raise
            lengths[size] = need.size
            selected.setdefault(label, []).append(need.axis)


def axis_labels(axes):
    return [f"{key}:{axis}" for key, positions in axes.items() for axis in positions]


@dataclass
class CutPlan:
    lengths: dict
    axes: dict | None
    linked: tuple = ()


def _resolve(source, signature, lengths, axes, notes):
    """Keep the request separate from the axes needed to carry it out."""
    old, new = next(iter(lengths.items()))
    sig = source.signatures[_signature_key(source, signature)]
    if len(lengths) > 1:
        _, moved = _changes(source, sig, lengths, axes)
        return CutPlan(lengths, axes, _confirmed_links(source, sig, old, lengths, moved))
    try:
        sizes, selected = _linked(source, old, new, signature, axes)
    except Error as error:
        advice = _advice(source, old, new, signature, axes, error)
        if advice:
            raise Error(f"{error}. {advice}") from error
        raise
    graph = source.model.subgraphs[sig.graph]
    if axes is None:
        same = [f"{label}:{axis}" for label, i in sig.inputs.items()
                for axis, size in enumerate(shape(graph.tensors[i])) if size == old]
        if len(same) > 1:
            notes.append(f"Shortening {', '.join(same)} because each axis has {old} entries.")
    if len(sizes) == 1:
        return CutPlan(lengths, axes)
    partners = {a: [] for a in sizes if a != old}
    for label, positions in selected.items():
        dims = shape(graph.tensors[sig.inputs[label]])
        for axis in positions:
            if dims[axis] != old:
                partners[dims[axis]].append(f"{label}:{axis}")
    pairs = ", ".join(f"{a}={sizes[a]} ({', '.join(labels)})" for a, labels in partners.items())
    notes.append(f"Also shortening {pairs} because the model joins them with the first length.")
    return CutPlan(sizes, selected, tuple(partners))


def _nearest(source, old, new, signature, axes, up=False, *, floor=0):
    """The nearest length to `new` that fills the groups into which the model folds it, or None."""
    for attempt in range(32):
        if not 0 < new < old or (attempt and new <= floor):
            return None
        try:
            return _linked(source, old, new, signature, axes)
        except Uneven as error:
            distance = error.distance(old, new, up)
            new += distance if up else -distance
        except Exception:
            return None
    return None


def fitting(source, old, new, *, signature, axes):
    """The longest length up to `new` that fits, or `new` itself if none above half of it does."""
    found = _nearest(source, old, new, signature, axes, floor=new // 2)
    return found[0][old] if found else new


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
    """Only independent lengths can also be tried together."""
    for signature, lengths, _, required in cut_commands(source):
        old, new = next(iter(lengths.items()))
        yield signature, old, new, required, len(lengths) > 1


def cut_commands(source):
    """Preview signatures whose graphs are used only by the selected signature."""
    counts = Counter(signature.graph for signature in source.signatures.values())
    referenced = {number for graph in source.model.subgraphs for op in graph.operators
                  for number in subgraph_references(op)}
    for signature in source.signatures.values():
        if counts[signature.graph] == 1 and signature.graph not in referenced:
            for lengths, axes, required in _suggestions_for_signature(source, signature):
                yield signature, lengths, axes, required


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
            # A failed shape rule must not interrupt inspection of the rest of the model.
            found = _nearest(source, old, new, signature.key, choice if explicit else None, floor=old // 8)
            if found:
                lengths, selected = found
                if len(lengths) > 1:
                    _, moved = _changes(source, signature, lengths, selected)
                    labels = {k: sorted(moved[i]) for k, i in signature.inputs.items() if i in moved}
                else:
                    labels = choice
                yield lengths, labels, choice if explicit else None
                break


def _advice(source, old, new, signature, axes, error):
    """What to write instead of a refused cut, tried on the shapes of the model."""
    key = signature or next(iter(source.signatures))
    if key in source.signatures and subgraph_users(source.model, source.signatures[key].graph):
        return None  # `cut` can refuse every length of such a graph
    if isinstance(error, (InputLength, Uneven)):
        near = set()
        for up in (False, True):
            found = _nearest(source, old, new, signature, axes, up)
            if found:
                near.add(found[0][old])
        if near:
            return f"{' or '.join(map(str, sorted(near)))} would fit"
    if axes is None and key in source.signatures:
        for lengths, _, required in _suggestions_for_signature(source, source.signatures[key]):
            if old == next(iter(lengths)) and required:
                return "For example: --axis " + " ".join(axis_labels(required))
    return None


def cut(src, dst, old, new, signature=None, axes=None, *, lengths=None, cases=(), undecided=None):
    """Write `src` with its length `old` cut to `new`. `axes` = {input: [axis, ...]} when `old` also names another size."""
    source = _model(src)
    selected = matched(source, cases) if cases else {}
    notes = []
    plan = _resolve(source, signature, lengths or {old: new}, axes, notes)
    if isinstance(src, Model):
        # The caller still needs the original graph to compare the two forms.
        src = src.path
        source = Model(src)
    chosen, work = _shorten(source, old, new, signature, plan.axes,
                            lengths=plan.lengths if len(plan.lengths) > 1 else None)
    _, sample = form_cases(chosen, selected, new, False)
    graph = work.graph
    # Graphs that no signature reaches would still be compiled at load time, so they are left out.
    place = _retain_subgraphs(source.model, sorted({s.graph for s in source.signatures.values()}))
    for sig in items(source.model.signatureDefs):
        sig.subgraphIndex = place[sig.subgraphIndex]
    with staging(dst, [src]) as temporary:
        storage(source.model, set(range(1, len(source.model.buffers))))
        result = write_verified(temporary, source.model, source.archive())
        _verify(result, result.signatures[chosen.key], sample)
        untouched = {k: k for k in result.signatures if k != chosen.key}
        if untouched:
            verify_outputs(Model(src), result, cases, mapping=untouched, command="cut", undecided=undecided)
        size = len(result.data)
    return {"signature": chosen.key, "inputs": {k: shape(graph.tensors[i]) for k, i in chosen.inputs.items()},
            "outputs": {k: shape(graph.tensors[i]) for k, i in chosen.outputs.items()},
            "operands": work.operands, "tables": len(work.tables), "plan": plan,
            "notes": [*notes, *work.notes, *work.warnings.values()], "bytes": size}


def _verify(source, signature, sample=None):
    """Check all computed shapes on a cropped capture, falling back to zeros."""
    graph = source.model.subgraphs[signature.graph]
    runner = CpuRunner(source, signature, preserve=True)
    values = {}
    for label, i in signature.inputs.items():
        tensor = graph.tensors[i]
        if tensor.type not in NUMPY_TYPES:
            raise Error(f"Cut cannot verify the input type of {label!r}")
        if sample is None:
            values[label] = np.zeros(shape(tensor), NUMPY_TYPES[tensor.type])
        else:
            values[label] = np.require(sample[label][tuple(map(slice, shape(tensor)))], requirements="C")
    runner.invoke(values)
    for op in graph.operators:
        for index in items(op.outputs):
            actual = tuple(runner.tensor(int(index)).shape)
            if actual != shape(graph.tensors[index]):
                raise Error(f"Keep the source because {op_name(source.model, op)} gives {actual}, not {shape(graph.tensors[index])}")


def real_entries(signature, case, old=None):
    """How many entries of the length `old` are real: the number under `valid_OLD` in a case, else that under `valid`, or None.

    If the model has an input of this name, all inputs stand under SIGNATURE/.
    """
    qualified = all(f"{signature.key}/{label}" in case.values for label in signature.inputs)
    for name in ([f"valid_{old}"] if old else []) + ["valid"]:
        if name not in case.values or name in signature.inputs and not qualified:
            continue
        valid = case.values[name]
        if valid.ndim or valid.dtype.kind not in "iu" or valid < 1:
            raise Error(f"Supply a positive whole number of real entries under {name} in {case.path}")
        return int(valid)
    return None


def form_cases(signature, selected, length, multiple, old=None):
    """Keep single-form checks strict. A shorter sibling may need random probes instead."""
    samples = selected.get(signature.key, ())
    if multiple:
        samples = [(c, v) for c, v in samples if (real_entries(signature, c, old) or 0) <= length]
    elif selected and not samples:
        raise Error(f"Supply a matching case for {signature.key}")
    return [c for c, _ in samples], samples[0][1] if samples else None


def _model(value):
    return value if isinstance(value, Model) else Model(value)


def compare_cut(base, short, cases, signature=None, *, reference=False, answers=None, target=None, primary=None,
                random=False, linked=()):
    """Compare corresponding prefixes. Independent streams retain their full extent."""
    full, small = _model(base), _model(short)
    key = signature or next(iter(small.signatures))
    left, right = full.signatures[key], small.signatures[target or key]
    if not left.outputs or left.outputs.keys() != right.outputs.keys():
        raise Error("Supply forms with matching nonempty outputs")
    dual = small_weights(full.model)
    plain = dual or reference
    runners = CpuRunner(full, left, reference=plain), CpuRunner(small, right, reference=plain)
    fast = (CpuRunner(full, left), CpuRunner(small, right)) if dual else None
    comparison = CutComparison(full, left, small, right, primary, linked, random)
    rows, gate = [], Gate(None)

    for case in (c for given in cases for c in ([given] if isinstance(given, Case) else load_cases([given]))):
        values = input_values(full, left, case.values)
        limit = real_entries(left, case, primary)
        if comparison.fit is not None and limit is not None and limit > comparison.fit:
            raise Error(f"Choose cases that fit the new length ({case.path} has {limit} real entries)")
        cuts = {k: np.require(array[comparison.crop[k]], requirements="C")
                for k, array in values.items()}
        extra = (fast[0].call(values), fast[1].call(cuts)) if fast else None
        same = extra and settled(*extra, comparison.prefix, limit)
        a = extra[0] if same else runners[0].call(values)
        if nonfinite(a):
            if not random:
                raise Error(f"The source has non-finite output for signature {key} on {case.path}")
            # A non-finite source invalidates the entire random call, even
            # when the offending value falls outside the common prefix.
            bad = sum(int(np.count_nonzero(~np.isfinite(v))) for v in a.values() if v.dtype.kind in "fc")
            rows.extend((case.path.name, label, (-np.inf, np.inf, bad, 0, None)) for label in a)
            continue
        b = extra[1] if same else runners[1].call(cuts)
        metrics = gate.compare(left, case.path, a, b, prefix=comparison.prefix, valid=limit, fast=None if same else extra)
        for label in a:
            if answers is not None:
                answers.setdefault(label, []).append(comparison.prefix(label, a[label], b[label], limit)[0])
            rows.append((case.path.name, label, metrics[label]))
    return rows


def repeated(source, signature, moved, values, valid, count, rates=None):
    """The same inputs with `count` real entries: the first `valid` again and again, then the padding as it was.

    The kind of the mask, the range of the indices and the size of the numbers stay those of the app. Positions
    (0, 1, 2, ...) go on, and an input that only holds the length gets the new one.
    """
    result = {}
    for label, i in signature.inputs.items():
        value, axes = values[label], moved.get(i, ())
        for axis in axes:
            size = value.shape[axis]
            start, stop = valid, count
            if rates and size in rates:
                start, stop = (rate_entries(n, *rates[size])[0] for n in (valid, count))
                if not start:
                    raise ValueError("No real entries to repeat at this rate")
            entries = np.arange(size)
            entries[start:stop] %= start
            longer = value.take(entries, axis)
            line = np.moveaxis(value, axis, 0)[:start]
            if len(axes) == 1 < start and value.dtype.kind in "iu" and np.all(line[1:] == line[:-1] + 1):
                more = np.arange(start, stop, dtype=value.dtype).reshape(-1, *[1] * (value.ndim - 1))
                np.moveaxis(longer, axis, 0)[start:stop] = line[:1] + more
            value = longer
        if i not in moved and value.dtype.kind in "iuf" and value.size and np.all(value == valid):
            value = np.full_like(value, count)
        result[label] = value
    return result


def _covered(count, rates):
    """Up to which length the entries at the other rates were all compared, when a case with `count` real ones agreed."""
    compared = {size: rate_entries(count, *rate)[0] for size, rate in rates.items()}
    while count and any(rate_entries(count, *rates[size])[1] > n for size, n in compared.items()):
        count -= 1
    return count


def proven_length(base, key, old, new, axes, cases, agreed, *questions, lengths=None, linked=()):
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
    longest = max(cases, key=entries)
    # Independent streams have no known real-entry count.
    rates = {a: (old, new, a, lengths[a]) for a in linked}
    if entries(longest) == beyond - 1:
        return _covered(entries(longest), rates), cases
    source = _model(base)
    signature = source.signatures[key]
    _, moved = _changes(source, signature, lengths or {old: new}, axes)
    repeat = partial(repeated, rates=rates) if rates else repeated
    graph = source.model.subgraphs[signature.graph]
    for i, positions in moved.items():
        dims = shape(graph.tensors[i])
        moved[i] = {a for a in positions if dims[a] == old or dims[a] in rates}
    for agrees in questions:
        most, count = entries(longest), beyond - 1
        while beyond - most > 1:
            try:
                same = agrees(f"{longest[0]}, repeated to {count} entries",
                              repeat(source, signature, moved, longest[1], longest[2], count), count)
            except (ValueError, RuntimeError, OverflowError):  # the model does not take this input
                same = False
            most, beyond = (count, beyond) if same else (most, count)
            count = (most + beyond) // 2
    return _covered(most, rates), cases


def same_on_cpu(base, short, signature, min_db, *, target=None, primary=None, linked=()):
    """The question for proven_length whether both forms give the same answers on this CPU."""
    prefix = f"{signature.key}/" if "valid" in signature.inputs else ""

    def agrees(name, values, count):
        case = Case(Path(name), {"valid": np.array(count), **{prefix + k: v for k, v in values.items()}})
        rows = compare_cut(base, short, [case], signature.key, target=target, primary=primary, linked=linked)
        return passes(rows, min_db)

    return agrees


def _agreements(rows, signature, min_db):
    size = len(signature.outputs)
    return [passes(rows[i:i + size], min_db) for i in range(0, len(rows), size)]


def limit_on_cases(base, short, key, old, new, axes, cases, rows, min_db, *, target=None, lengths=None, linked=()):
    """Up to how many real entries the shorter form is right, from the rows that compare_cut gave for the cases."""
    source = _model(base)
    signature = source.signatures[key]
    known = [(case.path.name, input_values(source, signature, case.values), real_entries(signature, case, old)) for case in cases]
    question = same_on_cpu(source, short, signature, min_db, target=target, primary=old, linked=linked)
    return proven_length(source, key, old, new, axes, known, _agreements(rows, signature, min_db),
                         question, lengths=lengths, linked=linked)[0]


def _confirmed_links(source, signature, old, lengths, moved):
    """Explicit pairs share a rate only if the graph requires precisely those axes."""
    graph = source.model.subgraphs[signature.graph]
    primary = {}
    for label, i in signature.inputs.items():
        for axis in moved.get(i, ()):
            if shape(graph.tensors[i])[axis] == old:
                primary.setdefault(label, []).append(axis)
    try:
        inferred, axes = _linked(source, old, lengths[old], signature.key, primary)
        if inferred == lengths and _changes(source, signature, inferred, axes)[1] == moved:
            return tuple(a for a in lengths if a != old)
    except Error:
        pass
    return ()


def compare_on_random_inputs(base, short, key, old, axes, fills, min_db, *, details=None, target=None, lengths=None, linked=None):
    """Compare both forms on random inputs with `fills` real entries, the most first.

    Returns the rows and the most real entries up to which the answers agree, or 0 if random inputs do not show any.
    Unless the graph shows whether its mask multiplies or adds, both kinds are tried. Agreement counts only when
    every output that the model computes has changed with the input, in the entries that are compared.
    For auto, put fresh cases at the chosen limit and any probe diagnostics in details.
    """
    source, small = _model(base), _model(short)
    tried, partial = [], []
    signature, target = source.signatures[key], small.signatures[target or key]
    graph = source.model.subgraphs[signature.graph]
    _, moved = _changes(source, signature, lengths or {old: fills[0]}, axes)
    flags, hidden = mask_values(source.model, graph) if moved else (set(), {})
    computed = {label for label, i in signature.outputs.items() if i in graph.inputs or not constant(source.model, graph.tensors[i])}

    sizes = probe_ranges(source, signature, small, target)

    if linked is None:
        linked = _confirmed_links(source, signature, old, lengths, moved) if lengths and len(lengths) > 1 else ()

    def samples(fills, additive):
        return random_cases(source, signature, moved, fills, additive=additive, ranges=(sizes, set()),
                            capacities=lengths, linked=linked)

    def run(cases, answers=None):
        rows = compare_cut(source, small, cases, key, answers=answers, target=target.key, primary=old,
                           random=True, linked=linked)
        return rows, _agreements(rows, signature, min_db)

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
        cases = samples(counts, additive)
        rows, good = run(cases, answers)
        reason = None
        for label, i in signature.inputs.items():
            if sizes.get(i, 1) == 1:
                continue
            key = f"{signature.key}/{label}" if "valid" in signature.inputs else label
            # Padding alone must not count as a change in the index.
            dims = shape(graph.tensors[i])
            shared = tuple(slice(min(counts)) if axis in moved.get(i, ()) else slice(None)
                           for axis in range(len(dims)))
            if np.array_equal(cases[0].values[key][shared], cases[1].values[key][shared]):
                reason = f"index {label} unchanged, supply --inputs"
                break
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

    if sizes is None:
        reason = "runtime coordinates require real cases with --inputs"
        if details is not None:
            details.setdefault("skipped", []).append(reason)
        return result([], 0, False, reason)
    floats = any(graph.tensors[i].type in (TYPE.FLOAT16, TYPE.FLOAT32)
                 for i in mask_inputs(graph, signature, moved, sizes.keys()) - flags - hidden.keys())
    for additive in (False, True) if floats else (False,):
        rows, good, reason = probe(fills, additive)
        if not reason:
            if all(good):
                return result(rows, fills[0], additive)
            if good[-1]:
                partial.append((additive, rows))
        tried.append((rows, additive, reason))

    rows, additive, reason = max(tried, key=lambda t: (not t[2], worst_db(r[2][0] for r in t[0])))
    best = 0, rows, additive, reason
    for additive, rows in partial:  # the end of the input matters, so find how much of it has to stay free
        most, too_many = fills[-1], fills[0]
        while too_many - most > 1:
            middle = (most + too_many) // 2
            more, passed = run(samples((middle,), additive))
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


def add_forms(source, forms, *, axes=None, notes=None):
    """Append named cuts without writing or rereading a model per form.

    forms maps new keys to (existing key, {old length: new length}). Apply
    cuts simultaneously, so a target length can also be another source
    length. Share all untouched buffers. Like other low-level transforms,
    this mutates the model. Check outputs on representative inputs before use.
    """
    from .model import signatures
    from .transforms import _map_subgraphs, _signature_entry

    model = source.model
    _check_sidecars(model)
    if not model.signatureDefs:
        raise Error("Use a model with named signatures")
    plans = {}
    for label, (key, lengths) in forms.items():
        if not label or label in source.signatures or key not in source.signatures:
            raise Error("Choose an existing source and a unique new signature")
        sig = source.signatures[key]
        inferred = []
        plan = plans[label] = _resolve(source, key, lengths, axes, inferred)
        changes, _ = _changes(source, sig, plan.lengths, plan.axes)
        number = len(model.subgraphs)
        # Each cut needs private copies of the callees it may reshape.
        pending, copies = [sig.graph], {sig.graph: number}

        def clone(i):
            if i not in copies:
                if not 0 <= i < number:
                    raise Error("Export valid operator subgraph indices before rewriting")
                copies[i] = number + len(pending)
                pending.append(i)
            return copies[i]

        for index in pending:
            graph = deepcopy(model.subgraphs[index])
            for op in graph.operators:
                if op_name(model, op) == "VAR_HANDLE":
                    raise Error("Each form would keep a state of its own. Cut one length at a time")
                for options in (op.builtinOptions, op.builtinOptions2):
                    _map_subgraphs(options, clone)
            model.subgraphs.append(graph)
        model.subgraphs[number].name = label.encode()
        work = Cutter(model, number)
        work.run(changes)
        if notes is not None:
            notes.update(inferred)
            notes.update(work.notes)
            notes.update(work.warnings.values())
        model.signatureDefs.append(_signature_entry(sig, label, number - sig.graph))
        source.signatures = signatures(model)
    return plans


def shortest_forms(entries):
    """Keep the smallest capacity for each usable limit and set of secondary cuts."""
    kept = {}
    for item, key, lengths, limit in entries:
        (old, new), *others = lengths
        group = key, old, frozenset(others), limit
        if group not in kept or new < kept[group][0]:
            kept[group] = new, item
    return [item for _, item in kept.values()]


def finish_forms(src, dst, forms, limits, prefix=None, renamed=None):
    """Update a staged file only if checked forms need dropping or renaming. `renamed` = new names of signatures that stay."""
    def bucket(label):
        try:
            return float(label)
        except ValueError:
            return label

    kept = shortest_forms((label, key, lengths.items(), limits[label])
                          for label, (key, lengths) in forms.items())
    source = _model(src)
    names = dict(renamed or {})
    used = {bucket(names.get(k, k)) for k in source.signatures.keys() - forms.keys()}
    for label in kept:
        candidate = label
        limit, number = limits[label], bucket(label)
        if prefix or isinstance(number, float) and number > limit:
            candidate = f"{prefix or ''}{limit}"
            while bucket(candidate) in used:
                limit = limit - 1 if limit > 1 else limit / 2
                candidate = f"{prefix or ''}{limit}"
        names[label] = candidate
        used.add(bucket(candidate))
    if forms.keys() <= names.keys() and all(a == b for a, b in names.items()):
        return None, names
    model = source.model
    dropped = forms.keys() - names.keys()
    model.signatureDefs = [s for s in model.signatureDefs if name(s.signatureKey) not in dropped]
    for sig in model.signatureDefs:
        label = name(sig.signatureKey)
        if label in names:
            sig.signatureKey = model.subgraphs[sig.subgraphIndex].name = names[label].encode()
    if dropped:
        # add_forms appends private graphs. Preserve all original graph indices.
        first = min(source.signatures[label].graph for label in forms)
        roots = [*range(first), *(source.signatures[label].graph for label in kept)]
        place = _retain_subgraphs(model, roots)
        for sig in model.signatureDefs:
            sig.subgraphIndex = place[sig.subgraphIndex]
        storage(model, set(range(1, len(model.buffers))))
    with staging(dst, [source.path]) as temporary:
        write_verified(temporary, model, source.archive())
    return Model(dst), names


def write_forms(src, dst, forms, axes=None, *, cases=(), undecided=None, notes=None):
    """Append, serialize once, and verify shapes on every added signature."""
    source = Model(src)
    plans = add_forms(source, forms, axes=axes, notes=notes)
    with staging(dst, [src]) as temporary:
        output = write_verified(temporary, source.model, source.archive())
        base = Model(src)
        verify_outputs(base, output, cases, command="cut", undecided=undecided)
        selected = matched(base, cases) if cases else {}
        for label, (key, lengths) in forms.items():
            old, new = next(iter(lengths.items()))
            _, sample = form_cases(base.signatures[key], selected, new, len(forms) > 1, old)
            _verify(output, output.signatures[label], sample)
        return len(output.data), plans


def masked_lengths(source, signature, samples):
    """Find paired NAME / NAME_mask sequences and the last occupied position.

    Only boolean masks with an unambiguous sequence axis are evidence.
    Keep unrelated inputs of the same length out of the proposed cut.
    """
    if not samples:
        return
    graph = source.model.subgraphs[signature.graph]
    for label, index in signature.inputs.items():
        mask = label + "_mask"
        if mask not in signature.inputs:
            continue
        tensor = graph.tensors[signature.inputs[mask]]
        dims = shape(tensor)
        if tensor.type != TYPE.BOOL or not fixed(tensor) or not dims or any(d != 1 for d in dims[1:-1]):
            continue
        length = dims[-1]
        axis = len(dims) - 1
        if length <= 1 or shape(graph.tensors[index])[:len(dims)] != dims:
            continue
        occupied = max((int(np.nonzero(data[mask])[-1].max(initial=-1)) + 1 for data in samples), default=0)
        axes = {label: [axis], mask: [axis]}
        for other, i in signature.inputs.items():
            if other.startswith(label + "_") and shape(graph.tensors[i])[:len(dims)] == dims:
                axes[other] = [axis]
        yield label, length, occupied, axes


def variants(src, dst, forms, *, convert_deconv=False, verify=True):
    """Cut and join static entry graphs in memory, sharing the original buffers.

    forms maps a new name to (source signature, [(old, new), ...]). Each
    successive cut uses the dimensions left by its predecessor. As for join,
    callers should check the resulting signatures with representative inputs.
    Pass verify=False to take responsibility for checking the output yourself.
    """
    from .model import signatures
    from .transforms import _signature_entry
    from .deconv import rewrite

    source = Model(src)
    model = source.model
    _check_sidecars(model)
    if not forms:
        raise Error("Supply at least one form")
    if convert_deconv:
        changed, skipped = rewrite(source)
        if not changed or skipped:
            raise Error(f"Could not convert every transpose convolution: {skipped}")
    originals = model.subgraphs
    model.subgraphs, model.signatureDefs = [], []
    notes = {}
    for label, (key, cuts) in forms.items():
        if key not in source.signatures:
            raise Error(f"Unknown signature {key}")
        sig = source.signatures[key]
        graph = deepcopy(originals[sig.graph])
        if any(subgraph_references(op) for op in graph.operators):
            raise Error("Use cut and join separately for graphs calling other graphs")
        graph.name = label.encode()
        model.signatureDefs.append(_signature_entry(sig, label, len(model.subgraphs) - sig.graph))
        model.subgraphs.append(graph)
        view = copy(source)
        view.signatures = signatures(model)
        notes[label] = []
        for old, new in cuts:
            _, work = _shorten(view, old, new, label, None)
            notes[label].extend(work.warnings.values())
    storage(model, set(range(1, len(model.buffers))))
    undecided = []
    with staging(dst, [src], undecided=undecided) as temporary:
        output = write_verified(temporary, model, source.archive())
        if verify:
            base = Model(src)
            for label, (key, cuts) in forms.items():
                if not cuts:
                    verify_outputs(base, output, mapping={label: key}, command="cut", undecided=undecided)
                    continue
                left, right = base.signatures[key], output.signatures[label]
                full = base.model.subgraphs[left.graph]
                short = output.model.subgraphs[right.graph]
                # Resolve successive cuts against the original input dimensions.
                lengths = {a: b for k, i in left.inputs.items() for a, b in zip(
                    shape(full.tensors[i]), shape(short.tensors[right.inputs[k]]), strict=True) if a != b}
                old, new = next(iter(lengths.items()))
                rows, limit = compare_on_random_inputs(
                    base, output, key, old, None, (new, max(1, new * 3 // 4)), 60, target=label, lengths=lengths
                )
                if limit != new:
                    for case, name, (db, _, bad, *_) in rows:
                        if not bad and db < 60:
                            raise Error(f"Cut changed {label}/{name} on {case} ({db:.2f} dB). Nothing written")
                    undecided.append(label)
                    notes[label].append("Random inputs were inconclusive. Check the .unchecked file on real inputs.")
    return notes


def split_sequence(src, dst, index, axis, length, *, convert_deconv=False, verify=True):
    """Split a static pipeline at one intermediate and shorten the second stage.

    The caller chooses how much context to pass to the second stage. The
    returned file exposes front(...)->features and back(features)->... .
    Pass verify=False to take responsibility for checking the output yourself.
    """
    from .model import Signature, signatures
    from .transforms import _signature_entry
    from .deconv import rewrite
    source = Model(src)
    m = source.model
    _check_sidecars(m)
    if len(m.subgraphs) != 1 or len(source.signatures) != 1:
        raise Error("Supply one static signature and graph")
    sig, = source.signatures.values()
    g, = m.subgraphs
    if convert_deconv:
        changed, skipped = rewrite(source)
        if not changed or skipped:
            raise Error(f"Could not convert every transpose convolution: {skipped}")
    if any(t.isVariable for t in g.tensors) or any(subgraph_references(op) for op in g.operators):
        raise Error("Use a stateless graph with no nested calls")
    if not 0 <= index < len(g.tensors) or not fixed(g.tensors[index]):
        raise Error("Choose a fixed intermediate")
    dims = shape(g.tensors[index])
    if not 0 <= axis < len(dims) or not 0 < length < dims[axis]:
        raise Error("Choose a shorter length along the selected axis")
    positions = [j for j,op in enumerate(g.operators) if index in op.outputs]
    if len(positions) != 1:
        raise Error("Choose one computed intermediate")
    at = positions[0] + 1
    front, back = g, deepcopy(g)
    front.operators, back.operators = g.operators[:at], back.operators[at:]
    inputs = {int(i) for op in back.operators for i in op.inputs
              if i >= 0 and not constant(m,back.tensors[i])}
    produced = {int(i) for op in back.operators for i in op.outputs}
    if inputs - produced != {index} or not set(back.outputs) <= produced:
        raise Error("Choose a boundary with exactly one live intermediate and all outputs downstream")
    front.outputs, back.inputs = [index], [index]
    front.name, back.name = b"front", b"back"
    m.subgraphs = [front, back]
    features = {"features":index}
    m.signatureDefs = [
        _signature_entry(Signature("front",0,sig.inputs,features),"front",0),
        _signature_entry(Signature("back",1,features,sig.outputs),"back",0)]
    source.signatures = signatures(m)
    _,work = _shorten(source,dims[axis],length,"back",{"features":[axis]})
    notes, undecided = list(work.warnings.values()), []
    with staging(dst, [src], undecided=undecided) as temporary:
        output = write_verified(temporary, m, source.archive())
        if verify:
            original = Model(src)
            dual = small_weights(original.model)
            keep = tuple(slice(length) if i == axis else slice(None) for i in range(len(dims)))

            def pipeline(plain):
                start = CpuRunner(output, output.signatures["front"], reference=plain)
                end = CpuRunner(output, output.signatures["back"], reference=plain)

                def run(values):
                    features = start.call(values)["features"]
                    return end.call({"features": np.ascontiguousarray(features[keep])})

                return run

            if not random_gate(original, sig, pipeline(dual), 60, "split_sequence",
                               fast_call=pipeline(False) if dual else None):
                undecided.append(sig.key)
                notes.append("Random inputs were inconclusive. Check the .unchecked file on real inputs.")
    return notes

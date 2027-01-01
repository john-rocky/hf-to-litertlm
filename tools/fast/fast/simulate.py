"""Runs a graph in numpy, with small stand-ins for its weight matrices.

Two graphs that are meant to compute the same thing can be compared this way in seconds, without reading one weight: each matrix is
replaced by a random one of low rank that is known by its name. Arithmetic defaults to 64 bits. The body of a composite is run, as
a runtime without a kernel for it does; `kernels` may hold functions that stand for such kernels.
"""
import zlib
from copy import copy

import numpy as np

from . import kv_cache, progress
from .errors import Refused
from .graph import erf
from .half_products import mixed
from .moe import MOE, mixture, one_hot, top
from .lengths import settled
from .old_graph import constant
from .proof_math import product, projection, sigmoid

RANK = 6


def random(name, shape):
    return np.random.default_rng(zlib.crc32(name.encode())).standard_normal(shape)


class StandIn:
    """A random matrix that keeps the size of what it is multiplied with. `size` makes all of its products smaller."""

    def __init__(self, name, shape, size=1.0):
        self.shape = shape
        self.rows = random(name + " rows", (shape[0], RANK)) * size / RANK**0.5
        self.columns = random(name + " columns", (shape[1], RANK)) / shape[1] ** 0.5

    def times(self, x):
        return projection(x @ self.columns, self.rows)

    def astype(self, dtype):
        result = copy(self)
        result.columns, result.rows = self.columns.astype(dtype), self.rows.astype(dtype)
        return result

    def take(self, rows):
        return self.rows[rows] @ self.columns.T


class Stacked:
    """Rows of several matrices, one below the other: (matrix, first row, number of rows) for each part."""

    def __init__(self, parts):
        self.parts = parts
        self.shape = sum(n for _, _, n in parts), parts[0][0].shape[1]

    def times(self, x):
        result = np.empty((*x.shape[:-1], self.shape[0]))
        first = 0
        for m, at, n in self.parts:
            projection(x @ m.columns, m.rows[at : at + n], result[..., first:first+n])
            first += n
        return result

    def astype(self, dtype):
        return Stacked([(m.astype(dtype), at, n) for m, at, n in self.parts])


def gain(name, count):
    """A stand-in for the gain of a norm, away from zero."""
    return 1.0 + 0.5 * np.tanh(random(name, count))


def number_type(tensor):
    if tensor.type in ("FLOAT32", "FLOAT16", "FLOAT64"):
        return np.float64
    if tensor.type == "INT8":
        return np.int8
    if tensor.type == "BOOL":
        return np.bool_
    if tensor.type in ("INT32", "INT64"):
        return np.int64
    raise Refused(f"The graph computes with numbers of type {tensor.type}, which this tool does not know.")


def fits(tensor, made, body):
    """Whether the shape that a graph writes for a value is the one it has. One body can serve several operators, for q and for k: it then
    writes 1 where the numbers of heads differ, and a runtime works the shape out itself."""
    written, unsure = tensor.shape, tensor.model.unsure
    return made == written or len(made) == len(written) and all(m in (w, unsure.get(w)) or body and w == 1 for w, m in zip(written, made))


def shaped(o, y):
    """The numbers of y in the shape that the graph writes for the first output of an operator."""
    return y.reshape(settled(o.outputs[0].shape, y.size, o.outputs[0].model.unsure))


def half(x):
    """Numbers as a GPU that computes in 16 bits would hold them. Beyond 65,504 there is only infinity."""
    return x.astype("f2").astype(x.dtype) if x.dtype.kind == "f" else x


class Table:
    """Keep the file's FLOAT32 view. Only the rows used at this step need widening for the proof."""
    def __init__(self, tensor, single):
        self.data = tensor.values()
        self.dtype = np.float32 if single else np.float64

    def take(self, rows):
        if rows.size and (rows.min() < 0 or rows.max() >= len(self.data)):
            raise Refused(f"A table of the graph ends at row {len(self.data)}, before the end of the context.")
        return self.data[rows].astype(self.dtype, copy=False)


def only_rows(graph, tensor):
    """Widening after indexing is exact only when every reader selects complete rows."""
    if len(tensor.shape) != 2 or tensor in graph.outputs:
        return False
    for op in graph.operators:
        if tensor in op.inputs:
            if op.kind == "EMBEDDING_LOOKUP" and op.inputs[1] is tensor:
                continue
            if op.kind != "GATHER" or op.inputs[0] is not tensor or op.option(0) or op.option(1):
                return False
    return True


def run(graph, inputs, weights, kernels=None, watch=None, keep=True, body=False, half_width=False, copied=(), single=False, count=None, overrides=None, *, batch=False):
    """In a batch, pause at each stored projection so several runs can share one unpacking."""
    steps = _steps(graph, inputs, weights, kernels, watch, keep, body, half_width, copied, single, count, overrides, batch)
    return steps if batch else next(steps)


def _steps(graph, inputs, weights, kernels, watch, keep, body, half_width, copied, single, count, overrides, batch):
    """Computes the outputs of a graph from the values of its inputs, both as lists. An input may be a function that makes its value.

    weights(tensor) gives the stand-in of a constant, or None for a constant whose own numbers are to be used.
    watch(tensor, value) is called for every value on the way. Without `keep` the outputs are only shown to it, and not returned.
    count(array) can measure storage, including the temporary results inside a composite.
    overrides maps individual operators to computations with the same arguments as COMPUTE, for replaying decisions in a second run.
    With `single` the floating-point tensors and composite bodies use float32.
    With `half_width` the result of every operator is rounded to 16 bits, but nothing inside the body of a composite.
    A set of tensors in its place rounds only the operators that make them, and what these read from the others.
    `copied`: id() of the operators that the new graph has as they are. An activation may be built into them. Elsewhere only a matrix product may include ReLU.
    Check other activations explicitly. A comparison at small inputs could miss a cut at a large value.
    """
    products = not body and mixed(graph) and not graph.model.copy_casts
    narrow = {o.inputs[1] for o in graph.operators if o.kind == "FULLY_CONNECTED" and o.inputs[0].type == "FLOAT16"} if products else set()
    single = single or products
    values = {id(t): v for t, v in zip(graph.inputs, inputs, strict=True)}
    rounded, made = set(), set(graph.inputs)
    # The triangular selector for a history row is relu(1 - abs(index - position)).
    if any(o.kind == "CUMSUM" for o in graph.operators):
        absolute = {o.outputs[0] for o in graph.operators if o.kind == "ABS"}
        selectors = {o.inputs[1] for o in graph.operators if o.kind == "BATCH_MATMUL" and o.outputs[0] in graph.outputs}
        masks = {o.inputs[0] for o in graph.operators if o.kind == "RESHAPE" and o.outputs[0] in selectors}
        copied = set(copied) | {id(o) for o in graph.operators if o.kind == "SUB" and o.option(0, "b") == 1
                               and o.outputs[0] in masks and o.inputs[1] in absolute and constant(graph, o.inputs[0])
                               and o.inputs[0].values().size == 1 and o.inputs[0].values().item() == 1}
    last = {id(t): i for i, o in enumerate(graph.operators) for t in o.inputs if t is not None}
    if keep:
        last.update({id(t): len(graph.operators) for t in graph.outputs})
    looked_up = [o.inputs[at] for o in graph.operators for kind, at in (("EMBEDDING_LOOKUP", 1), ("GATHER", 0)) if o.kind == kind]
    tables = {id(t) for t in looked_up if t.type == "FLOAT32"}  # cosine and sine for every position take more room than other constants

    def value(tensor):
        if tensor is None:
            return None
        if id(tensor) in values:
            if callable(values[id(tensor)]):
                values[id(tensor)] = values[id(tensor)]()
            if products and tensor.type == "FLOAT32" and isinstance(values[id(tensor)], np.ndarray):
                values[id(tensor)] = values[id(tensor)].astype("f4", copy=False)
            return values[id(tensor)]
        x = weights(tensor)
        if x is None:
            if not constant(graph, tensor):
                raise Refused(f"The graph reads the value {tensor.name}, which nothing makes.")
            limit = 1 << 26 if id(tensor) in tables else 1 << 20
            if len(tensor.shape) == 4 and tensor.shape[:3] == (1, 1028, 1):
                limit = 1028**2  # 1,024 experts plus the gate group
            size = int(np.prod(tensor.shape))
            if id(tensor) in tables and (1 << 20) < size < (1 << 31) and only_rows(graph, tensor):
                x = Table(tensor, single)
                if count:
                    count(x.data)
            elif size > limit:
                raise Refused(f"The graph holds a matrix, {tensor.name}, whose part in the model this tool does not know.")
            else:
                x = tensor.values().astype(np.float32 if single and number_type(tensor) == np.float64 else number_type(tensor))
        if products and isinstance(x, (StandIn, Stacked)):
            x = x.astype("f2" if tensor in narrow else "f4")
        if products and isinstance(x, np.ndarray) and x.dtype.kind == "f":
            x = x.astype("f2" if tensor in narrow or tensor.type == "FLOAT16" else "f4", copy=False)
        if count and isinstance(x, np.ndarray):
            count(x)
        values[id(tensor)] = x
        return x

    for i, o in enumerate(graph.operators):
        if not body:
            progress.place(i + 1, len(graph.operators))
        x = [value(t) for t in o.inputs]
        rounding = half_width is True or bool(half_width) and o.outputs[0] in half_width
        if rounding and half_width is not True:
            x = [half(v) if t in made and t not in rounded else v for t, v in zip(o.inputs, x)]
        made.update(o.outputs)
        if overrides and o in overrides:
            out = overrides[o](o, *x)
        elif batch and o.kind == "FULLY_CONNECTED" and hasattr(x[1], "times"):
            product = yield x[1], x[0].reshape(-1, x[1].shape[1])
            out = fully_connected(o, *x, product=product)
            del product
        elif o.body is not None:
            if kernels and o.kind in kernels:
                out = kernels[o.kind](o, x)
            else:
                out = run(graph.model.graph(o.body), x, weights, kernels, body=True, single=single, count=count)
        elif o.kind in COMPUTE:
            try:
                out = (COPIED if id(o) in copied else COMPUTE)[o.kind](o, *x)
            except (ValueError, IndexError, TypeError) as e:
                raise Refused(f"The graph contradicts itself: {o.kind} can not take its inputs ({e}).") from None
        else:
            raise Refused(f"The graph uses {o.kind}, an operator that this tool does not know.")
        for t, v in zip(o.outputs, out if isinstance(out, (list, tuple)) else [out], strict=True):
            if not fits(t, v.shape, body):
                raise Refused(f"The graph contradicts itself: {o.kind} makes {list(v.shape)} where {list(t.shape)} is written.")
            if products and t.type == "FLOAT16":
                v = v.astype("f2", copy=False)
            elif single and v.dtype == np.float64:
                v = v.astype("f4")
            # Merely moving a rounded result cannot change any of its bits.
            if rounding and not (o.kind in ("RESHAPE", "TRANSPOSE", "SLICE", "SQUEEZE", "EXPAND_DIMS")
                                 and o.inputs[0] in rounded):
                v = half(v)
            if rounding:
                rounded.add(t)
            if count:
                count(v)
            if watch:
                watch(t, v)
            if id(t) in last:
                values[id(t)] = v
        for t in o.inputs:
            if t is not None and last[id(t)] == i:
                values.pop(id(t), None)
    result = [value(t) for t in graph.outputs] if keep else None
    if batch:
        return result
    yield result


class Part:
    """The operators of a graph that lead from its inputs to some of its values, as a graph of its own.

    ports: {name of an input that they read: tensor}"""

    def __init__(self, signature, outputs):
        graph, wanted, found = signature.graph, {id(t) for t in outputs}, []
        for o in reversed(graph.operators):
            if any(id(t) in wanted for t in o.outputs):
                found.append(o)
                wanted.update(id(t) for t in o.inputs if t is not None)
        self.model, self.operators, self.outputs = graph.model, found[::-1], list(outputs)
        self.ports = {name: t for name, t in signature.inputs.items() if id(t) in wanted}
        self.inputs = list(self.ports.values())
        self.made = {id(t) for o in self.operators for t in o.outputs} | {id(t) for t in self.inputs}
        self.own = {id(o) for o in self.operators}
        self.numbers = {}

    def values(self, **given):
        """What it makes of these inputs."""
        return run(self, [given[name].reshape(t.shape) for name, t in self.ports.items()], self._constant, copied=self.own)

    def _constant(self, tensor):
        """It is run for one position after the other, so its constants are read once."""
        if id(tensor) not in self.numbers:
            self.numbers[id(tensor)] = tensor.values().astype(number_type(tensor)) if constant(self, tensor) else None
        return self.numbers[id(tensor)]


# Operators


def plain(o, field=0):
    """Refuses an operator with an activation built into it."""
    if o.option(field, "b"):
        raise Refused(f"The graph has {o.kind} with an activation built in, which this tool does not know.")


def two(function):
    def compute(o, a, b):
        plain(o)
        return function(a, b)

    return compute


def two_plain(function):
    return lambda o, a, b: function(a, b)


def divide(a, b):
    return a / b if a.dtype.kind == "f" else np.trunc(a / b).astype(np.int64)


def fully_connected(o, x, w, bias=None, *, product=None):
    relu = o.option(0, "b") == 1
    if not relu:
        plain(o)
    if o.option(1, "b"):
        raise Refused("The graph has a matrix with shuffled weights, which this tool does not know.")
    x = x.reshape(-1, w.shape[1])
    y = product if product is not None else w.times(x) if hasattr(w, "times") else x @ w.T
    y = y if bias is None else y + bias
    return shaped(o, np.maximum(y, 0) if relu else y)


def lookup(o, rows, table):
    return shaped(o, table.take(rows) if hasattr(table, "take") and not isinstance(table, np.ndarray) else table[rows])


def matrix_product(o, a, b):
    a = np.swapaxes(a, -1, -2) if o.option(0, "?", False) else a
    b = np.swapaxes(b, -1, -2) if o.option(1, "?", False) else b
    if a.ndim >= 3 and b.ndim >= 3 and a.dtype == np.float64:
        return product(a, b)
    return a @ b


def softmax(o, x):
    if o.option(0, "f", 0.0) != 1.0:
        raise Refused("The graph has a softmax with a factor of its own, which this tool does not know.")
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def reduce(function):
    return lambda o, x, axes: function(x, axis=tuple(int(a) for a in np.ravel(axes)), keepdims=bool(o.option(0, "?", False)))


def reshape(o, x, shape=None):
    if shape is None:
        shape = o.outputs[0].shape
    if np.ndim(shape) > 1:  # LiteRT uses the operator's shape when its second input is not a vector.
        shape = o.options.numbers(0) if o.options else ()
        if tuple(shape) == (0,) and x.size == 1:
            return x.reshape(())
    shape = tuple(int(n) for n in np.atleast_1d(shape))
    unsure = o.outputs[0].model.unsure
    if unsure and -1 not in shape:
        shape = settled(shape, x.size, unsure, (o.inputs[0].shape, x.shape))
    return x.reshape(shape)


def broadcast(o, x, shape):
    # A non-singleton input determines the corresponding output axis.
    unsure = o.outputs[0].model.unsure
    target = [int(n) for n in shape]
    for i, n in enumerate(reversed(x.shape), 1):
        if n != 1 and n == unsure.get(target[-i]):
            target[-i] = n
    return np.broadcast_to(x, target)


def cut(o, x, start, size):
    unsure = o.outputs[0].model.unsure
    if unsure:
        # Look-ahead attention puts a few draft scores before the slots.
        # Only shorten a suffix that ends at the same boundary in both layouts.
        size = list(size)
        for i, (n, a, s) in enumerate(zip(x.shape, start, size, strict=True)):
            end = int(a + s)
            if (short := unsure.get(int(s))) is not None and a + short == n and o.inputs[0].model.sizes.get(end, end) == o.inputs[0].shape[i]:
                size[i] = short
    for n, a, s in zip(x.shape, start, size, strict=True):
        if a < 0 or a + max(s, 0) > n:
            raise Refused("The graph cuts out more than there is.")
    return x[tuple(slice(int(a), None if s == -1 else int(a + s)) for a, s in zip(start, size))]


def strided(o, x, start, end, step):
    if o.option(2) or o.option(3) or o.option(5, "?", False):
        raise Refused("The graph has a STRIDED_SLICE of a kind that this tool does not know.")
    first, open_end, shrink = o.option(0), o.option(1), o.option(4)
    parts = []
    for i, (a, b, s) in enumerate(zip(start, end, step)):
        a, b = None if first >> i & 1 else int(a), None if open_end >> i & 1 else int(b)
        parts.append(int(a or 0) if shrink >> i & 1 else slice(a, b, int(s)))
    return x[tuple(parts)]


def concatenate(o, *x):
    plain(o, 1)
    return np.concatenate(x, axis=o.option(0))


def split(o, axis, x):
    return np.split(x, len(o.outputs), axis=int(np.asarray(axis).item()))


def split_sizes(o, x, sizes, axis):
    axis = int(np.asarray(axis).item())
    sizes = np.asarray(sizes).ravel()
    if -1 in sizes:
        sizes = np.where(sizes == -1, x.shape[axis] - sizes[sizes != -1].sum(), sizes)
    return np.split(x, np.cumsum(sizes)[:-1].astype(int), axis=axis)


def gather(o, x, rows):
    if o.option(1):
        raise Refused("The graph has a GATHER of a kind that this tool does not know.")
    axis = o.option(0)
    if not isinstance(x, np.ndarray):
        if axis:
            raise Refused("The graph gathers columns of a matrix, which this tool does not know.")
        if isinstance(x, Table):
            return x.take(rows)
        return shaped(o, x.take(rows.reshape(-1)))
    if rows.size and (rows.min() < 0 or rows.max() >= x.shape[axis]):
        raise Refused(f"A table of the graph ends at row {x.shape[axis]}, before the end of the context.")
    return np.take(x, rows, axis=axis)


def write_slice(o, x, part, start):
    at = [int(min(max(a, 0), n - m)) for a, n, m in zip(start, x.shape, part.shape, strict=True)]
    y = x.copy()
    y[tuple(slice(a, a + m) for a, m in zip(at, part.shape))] = part
    return y


def depthwise(o, x, w, bias):
    """A valid convolution over time, one filter per channel, with no bias. Time is the height or the width, and the other one is 1."""
    options = (o.option(0, "b"), o.option(1), o.option(2), o.option(3), o.option(5, "i", 1), o.option(6, "i", 1))
    plain(o, 4)
    if options[0] == 0 and options[3] > 1:  # late.py sums and spreads the log decays of each head
        width, multiple = w.shape[2], options[3]
        if (options == (0, 1, 1, multiple, 1, 1) and x.shape[:2] == (1, 1) and w.shape == (1, 1, width, x.shape[-1] * multiple)
                and bias.shape == w.shape[-1:]):
            rows = np.pad(np.repeat(x, multiple, axis=3), ((0, 0), (0, 0), ((width - 1) // 2, width // 2), (0, 0)))
            return bias + sum(rows[:, :, i : i + x.shape[2]] * tap for i, tap in enumerate(w[0, 0]))
    time = 1 if x.shape[2] == 1 else 2
    if options != (1,) * 6 or x.shape[3 - time] != 1 or w.shape[time] not in (3, 4, 5, 7) or w.size != w.shape[time] * w.shape[3] or w.shape[3] != x.shape[3]:
        raise Refused("This tool takes only a valid short convolution with unit stride, dilation and multiplier.")
    if bias is None or bias.shape != (x.shape[-1],) or np.any(bias):
        raise Refused("The bias of a short convolution must be zero.")
    t = x.shape[time] - w.shape[time] + 1
    # A slice reads the rows from the transposed history directly. take would
    # first copy the whole history for each row of the filter.
    def product(i, row):
        part = x[:, i : i + t] if time == 1 else x[:, :, i : i + t]
        return np.multiply(part, row, order="C")

    return sum(product(i, row) for i, row in enumerate(w.reshape(-1, w.shape[3])))


def cumulative(o, x, axis):
    if o.option(0, "?") or o.option(1, "?"):
        raise Refused("The graph needs an inclusive forward sum for linear attention.")
    return np.cumsum(x, axis=int(axis.item()))


def delta(o, *inputs):
    from . import gated_delta

    counted = len(inputs) == 7 and o.inputs[6].type == "INT32" and inputs[6].shape == (1,)
    if not o.attributes.items() <= gated_delta.PLAIN.items() or len(inputs) != 6 and not counted:
        raise Refused("Linear attention needs a token-by-token update with a 32-bit state.")
    return gated_delta.custom_update(o, *inputs)


def gather_nd(o, x, indices):
    if indices.ndim != 2 or indices.shape[-1] != 1 or np.any(indices < 0) or np.any(indices >= len(x)):
        raise Refused("This tool takes GATHER_ND only for rows inside the convolution history.")
    return x[indices[:, 0]]


def gelu(o, x):
    """With the error function, or, where the option says `approximate`, with tanh."""
    return 0.5 * x * (1 + (np.tanh((2 / np.pi) ** 0.5 * (x + 0.044715 * x**3)) if o.option(0, "?", False) else erf(x / 2**0.5).astype(x.dtype, copy=False)))


COMPUTE = {
    "QUANTIZE": lambda o, x: kv_cache.codes(x, kv_cache.scale(o.outputs[0])),
    "DEQUANTIZE": lambda o, x: x.astype("f8") * kv_cache.scale(o.inputs[0]),
    MOE: mixture,
    "TOPK_V2": top,
    "ONE_HOT": one_hot,
    "ADD": two(np.add),
    "SUB": two(np.subtract),
    "MUL": two(np.multiply),
    "DIV": two(divide),
    "FULLY_CONNECTED": fully_connected,
    "EMBEDDING_LOOKUP": lookup,
    "BATCH_MATMUL": matrix_product,
    "SOFTMAX": softmax,
    "MEAN": reduce(np.mean),
    "SUM": reduce(np.sum),
    "CUMSUM": cumulative,
    "custom operator gated_delta_update": delta,
    "REDUCE_MAX": reduce(np.max),
    "REDUCE_MIN": reduce(np.min),
    "RESHAPE": reshape,
    "SQUEEZE": shaped,
    "EXPAND_DIMS": lambda o, x, axis: shaped(o, x),
    "TRANSPOSE": lambda o, x, order: np.transpose(x, [int(i) for i in np.ravel(order)]),
    "BROADCAST_TO": broadcast,
    "TILE": lambda o, x, times: np.tile(x, [int(n) for n in np.ravel(times)]),
    "SLICE": cut,
    "STRIDED_SLICE": strided,
    "CONCATENATION": concatenate,
    "PACK": lambda o, *x: np.stack(x, axis=o.option(1)),
    "SPLIT": split,
    "SPLIT_V": split_sizes,
    "GATHER": gather,
    "GATHER_ND": gather_nd,
    "ARG_MAX": lambda o, x, axis: np.argmax(x, axis=int(np.asarray(axis).item())),
    "DEPTHWISE_CONV_2D": depthwise,
    "SELECT": lambda o, c, a, b: np.where(c, a, b),
    "REDUCE_ALL": reduce(np.all),
    "REDUCE_ANY": reduce(np.any),
    "PAD": lambda o, x, sizes: np.pad(x, [(int(a), int(b)) for a, b in np.reshape(sizes, (-1, 2))]),
    "DYNAMIC_UPDATE_SLICE": write_slice,
    "CAST": lambda o, x: x.astype(number_type(o.outputs[0])),
    "SELECT_V2": lambda o, c, a, b: np.where(c, a, b),
    "LOGISTIC": lambda o, x: sigmoid(x),
    "GELU": gelu,
    "RELU": lambda o, x: np.maximum(x, 0.0),
    "TANH": lambda o, x: np.tanh(x),
    "EXP": lambda o, x: np.exp(x),
    "LOG": lambda o, x: np.log(x),
    "POW": two_plain(np.power),
    "NEG": lambda o, x: -x,
    "SIGN": lambda o, x: np.sign(x),
    "ABS": lambda o, x: np.abs(x),
    "FLOOR": lambda o, x: np.floor(x),
    "FLOOR_DIV": lambda o, a, b: np.floor_divide(a, b),
    "FLOOR_MOD": lambda o, a, b: np.mod(a, b),
    "SQRT": lambda o, x: np.sqrt(x),
    "RSQRT": lambda o, x: 1 / np.sqrt(x),
    "SQUARE": lambda o, x: x * x,
    "SQUARED_DIFFERENCE": lambda o, a, b: (a - b) ** 2,
    "COS": lambda o, x: np.cos(x),
    "SIN": lambda o, x: np.sin(x),
    "MAXIMUM": lambda o, a, b: np.maximum(a, b),
    "MINIMUM": lambda o, a, b: np.minimum(a, b),
    "EQUAL": lambda o, a, b: a == b,
    "NOT_EQUAL": lambda o, a, b: a != b,
    "LESS": lambda o, a, b: a < b,
    "LESS_EQUAL": lambda o, a, b: a <= b,
    "GREATER": lambda o, a, b: a > b,
    "GREATER_EQUAL": lambda o, a, b: a >= b,
    "LOGICAL_AND": lambda o, a, b: a & b,
    "LOGICAL_OR": lambda o, a, b: a | b,
    "LOGICAL_NOT": lambda o, a: ~a,
}


# Activations that can be built into an operator with two inputs, by their numbers in the format
BUILT_IN = {0: lambda x: x, 1: lambda x: np.maximum(x, 0.0), 2: lambda x: np.clip(x, -1.0, 1.0), 3: lambda x: np.clip(x, 0.0, 6.0), 4: np.tanh}


def activated(function):
    def compute(o, a, b):
        if (kind := o.option(0, "b")) not in BUILT_IN:
            plain(o)
        return BUILT_IN[kind](function(a, b))

    return compute


COPIED = COMPUTE | {"ADD": activated(np.add), "SUB": activated(np.subtract), "MUL": activated(np.multiply), "DIV": activated(divide)}


def router_stand_in(name, shape, chosen):
    """Leave a gap for either sign of the projection so rounding cannot change which experts are chosen."""
    n = shape[0]
    value = StandIn(name, shape)
    rows = np.linspace(-1., 1., n)
    rows[:chosen] -= .5
    rows[-chosen:] += .5
    value.rows = rows[random(name, n).argsort(), None]
    value.columns = value.columns[:, :1]
    return value

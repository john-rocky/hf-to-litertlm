"""Replay a packed picture signature, including the bodies of its composites."""
from collections import Counter

import numpy as np

from .errors import Refused
from .graph import erf

HALF = "picture_numbers.half"
ACCUM = "picture_numbers.half_accum"
LIMIT = 65504 / 4
BINARY = dict(ADD=np.add, SUB=np.subtract, MUL=np.multiply, DIV=np.divide, MAXIMUM=np.maximum,
              FLOOR_MOD=np.remainder, FLOOR_DIV=np.floor_divide, LESS=np.less, EQUAL=np.equal, LOGICAL_AND=np.logical_and)
UNARY = dict(COS=np.cos, SIN=np.sin, SIGN=np.sign, ABS=np.abs, RSQRT=lambda x: 1 / np.sqrt(x),
             RELU=lambda x: np.maximum(x, 0), LOGISTIC=lambda x: 1 / (1 + np.exp(-x)))


def peak(x):
    return float(np.maximum(x.max(), -x.min()))


def half(x):
    return x.astype("f2").astype("f4")


def matrix(t):
    if t.type != "INT8":
        return t.values().astype("f4", copy=False)
    at, size, _ = t.place
    codes = np.frombuffer(t.model.source.read(at, size), "i1").reshape(t.shape)
    return codes * t.quantization.numbers(2, "f4")[:, None]


class Replay:
    def __init__(self, narrow=False):
        self.narrow = narrow
        self.ranges = {}
        self.lost = {}
        self.squares = []
        self.linear_inputs = {}

    def record(self, name, x):
        if x.dtype.kind == "f":
            self.ranges[name] = peak(x)
        return x

    def rounded(self, x):
        return half(x) if self.narrow and x.dtype.kind == "f" else x

    def weight(self, t):
        return matrix(t)

    def run(self, signature, **given):
        self.squared = {o.outputs[0] for o in signature.graph.operators if o.kind == "MUL" and o.inputs[0] is o.inputs[1]}
        inputs = {t: self.rounded(given[k]) for k, t in signature.inputs.items()}
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            out = self.compute(signature.graph, inputs, "")
        return {k: out[t] for k, t in signature.outputs.items()}

    def compute(self, graph, values, prefix):
        uses = Counter(t for op in graph.operators for t in op.inputs)
        uses.update(graph.outputs)
        # Expand only the matrix about to be used.
        weights = {op.outputs[0]: op.inputs[0] for op in graph.operators if op.kind == "DEQUANTIZE"}
        for op in graph.operators:
            if op.kind == "DEQUANTIZE":
                continue
            name = prefix + str(op.at) + " " + op.kind
            args = []
            if op.kind == "FULLY_CONNECTED":
                matrix_name = weights.get(op.inputs[1], op.inputs[1]).name
                name += " " + matrix_name
            for i, t in enumerate(op.inputs):
                if t is None:
                    continue
                if t in values:
                    x = values[t]
                    uses[t] -= 1
                    if not uses[t]:
                        del values[t]
                elif t in weights or t.type == "FLOAT16":
                    w = weights.get(t, t)
                    x = self.rounded(self.weight(w))
                else:
                    x = self.rounded(t.values())
                args.append(self.record(name + f" in{i}", x))
            if op.kind == "FULLY_CONNECTED":
                # All parts of a tiled projection have to fit one scale.
                value = self.ranges[name + " in0"]
                self.linear_inputs[matrix_name] = float(np.maximum(self.linear_inputs.get(matrix_name, 0.), value))
            if op.body is not None:
                body = graph.model.graph(op.body)
                y = self.compute(body, dict(zip(body.inputs, args)), name + "/")[body.outputs[0]]
            else:
                y = self.apply(name, op, *args)
                if op.kind not in ("SLICE", "RESHAPE", "TRANSPOSE", "CONCATENATION"):
                    y = self.rounded(y)
            values[op.outputs[0]] = self.record(name, y)
            del args, y, x
        return values

    def product(self, name, a, b):
        # Every pair of a column and the corresponding row meets in a dot product.
        def maxima(x, axis):
            return np.maximum(x.max(axis), -x.min(axis))

        self.record(name + " products", maxima(a, -2) * maxima(b, -1))
        return self.multiply(name, a, b)

    def multiply(self, name, a, b):
        return a @ b

    def total(self, name, x):
        return self.record(name + " sum", x.sum(-1, keepdims=True))

    def apply(self, name, op, x, *rest):
        kind = op.kind
        if kind in BINARY:
            if kind == "ADD" and rest[0].size == 1 and x.dtype.kind == "f" and 0 < rest[0].item() < .001:
                a, b = half(x), half(rest[0])
                self.lost[name] = (float(rest[0].item()), int(np.count_nonzero(half(a + b) == a)), a.size)
            return BINARY[kind](x, *rest)
        if kind in UNARY:
            return UNARY[kind](x)
        if kind == "FULLY_CONNECTED":
            return self.product(name, x, rest[0].T)
        if kind == "BATCH_MATMUL":
            a, b = x, rest[0]
            if op.option(0, "?"):
                a = a.swapaxes(-1, -2)
            if op.option(1, "?"):
                b = b.swapaxes(-1, -2)
            return self.product(name, a, b)
        if kind == "SOFTMAX":
            shifted = self.record(name + " shifted", x - x.max(-1, keepdims=True))
            e = np.exp(shifted)
            return e / self.total(name, e)
        if kind == "SUM":
            return self.total(name, x)
        if kind == "MEAN":
            total = self.total(name, x)
            if "/" in name or op.inputs[0] in self.squared:
                self.squares.append(peak(total))
            return total / x.shape[-1]
        if kind == "REDUCE_MAX":
            return x.max(tuple(rest[0]), keepdims=True)
        if kind == "CAST":
            return x.astype("f4")
        if kind == "SELECT_V2":
            return np.where(x, *rest)
        if kind == "GATHER":
            indices, axis = rest[0], op.option(0)
            if indices.size and (indices.min() < 0 or indices.max() >= x.shape[axis]):
                raise Refused(f"Check the indices of GATHER on axis {axis} in the picture encoder.")
            return np.take(x, indices, axis=axis)
        if kind == "ONE_HOT":
            count, yes, no = rest
            return np.where(x[..., None] == np.arange(count), yes, no)
        if kind == "RESHAPE":
            return x.reshape(op.outputs[0].shape)
        if kind == "SLICE":
            return x[tuple(slice(i, i + n) for i, n in zip(*rest))]
        if kind == "TRANSPOSE":
            return x.transpose(rest[0])
        if kind == "CONCATENATION":
            return np.concatenate([x, *rest], axis=op.option(0))
        if kind == "GELU":
            if op.option(0, "?"):
                z = np.tanh(np.float32(np.sqrt(2 / np.pi)) * x * (1 + .044715 * x * x))
            else:
                z = erf(x / np.float32(np.sqrt(2))).astype("f4")
            return .5 * x * (1 + z)
        raise Refused(f"Cannot check picture operator {kind}.")


class HalfSums(Replay):
    """Slow stress trial. Round after each multiply-add, and at every node of a reduction tree."""

    def __init__(self):
        super().__init__(narrow=True)

    def total(self, name, x):
        a = half(x)
        while a.shape[-1] > 1:
            if a.shape[-1] % 2:
                a = np.concatenate([a, np.zeros_like(a[..., :1])], axis=-1)
            a = half(a[..., ::2] + a[..., 1::2])
            self.record(name + f" partial {a.shape[-1]}", a)
        return self.record(name + " sum", a)

    def multiply(self, name, a, b):
        # A product of two finite binary16 inputs fits exactly in binary32.
        # Keep the partial sums in binary16, even for long dot products.
        result = np.empty(a.shape[:-1] + (b.shape[-1],), "f4")
        b = np.broadcast_to(b, a.shape[:-2] + b.shape[-2:])
        # Tile long rows of scores and projections. A large partial dot
        # product can be hidden by cancellation at the end of the row.
        rows = max(1, (1 << 17) // b.shape[-1])
        largest = 0.
        for index in np.ndindex(a.shape[:-2]):
            x, y = a[index], b[index]
            for start in range(0, len(x), rows):
                part = slice(start, start + rows)
                acc = np.zeros((len(x[part]), y.shape[1]), "f2")
                work = np.empty(acc.shape, "f4")
                for left, right in zip(x[part].T, y, strict=True):
                    np.multiply(left[:, None], right, out=work)
                    np.add(acc, work, out=work)
                    largest = max(largest, peak(work))
                    acc[:] = work
                result[index][part] = acc
        self.ranges[name + " partial"] = float(np.float16(largest))
        return result

"""Read one matrix or one expert at a time from the packed decoder."""
from functools import lru_cache

import numpy as np

from .check_experts import project
from .check_file import File, TYPE, is_moe
from .graph import Model, WEIGHT
from .inkling_graph import query_scale, tap_order
from .inkling_reference import Decoder
from .inkling_weights import layout
from .moe import unpack
from .operators import unit
from .pack import JOINED


def cpu_norm():
    """Keep the CPU reduction order before requantizing each row on the next visit."""
    from ai_edge_litert.interpreter import Interpreter

    @lru_cache(maxsize=8)
    def kernel(width, epsilon):
        model = Model()
        g = model.graph("norm")
        x = g.tensor([1, 1, width])
        model.signature(g, {"x": x}, {"y": unit(g, x, epsilon, keep=True)})
        return Interpreter(model_content=model.serialize(), num_threads=1).get_signature_runner("norm")

    def normalize(x, gain, epsilon):
        width = x.shape[-1]
        y = kernel(width, epsilon)(x=x.reshape(-1, 1, width))["y"]
        return y.reshape(x.shape) * gain

    return normalize


def quantize(x):
    """Asymmetric input bytes, centered at zero, and one dequantization scale per row."""
    low = np.minimum(x.min(-1, keepdims=True), 0.)
    high = np.maximum(x.max(-1, keepdims=True), 0.)
    span = high - low
    span[span == 0] = 255
    gain = 255 / span
    zero = np.rint(-low * gain)
    return np.clip(np.rint(x * gain) + zero, 0, 255) - zero, 1 / gain


class Product:
    def __init__(self, matrix, start=0, rows=None):
        self.m, self.start, self.rows = matrix, start, rows or matrix.rows

    def times(self, x):
        byte = self.m.bits == 8 and not self.m.block
        if byte:
            x, scale = quantize(x)
        elif self.m.bits in (4, 8):
            from .check_model import cpu_inputs
            x = cpu_inputs(x)
        out = np.empty((*x.shape[:-1], self.rows), "f4")
        for i in range(0, self.rows, 1024):
            start, end = self.start + i, self.start + min(self.rows, i+1024)
            if byte:
                # The CPU applies both scales after accumulating the products of codes.
                w = self.m.codes[start:end].view("i1").astype("f4")
                out[..., i:i+len(w)] = (x @ w.T) * scale * self.m.scales[start:end, 0]
            else:
                w = self.m.floats(start, end)
                out[..., i:i+len(w)] = project(x, w) if self.m.bits == 32 else x @ w.T
        return out

    def take(self, ids):
        return np.concatenate([self.m.floats(i, i+1) for i in ids])


class Experts:
    def __init__(self, graph, code, scale):
        shape = list(code.shape)
        self.each = shape[0], shape[-1]
        if code.type == TYPE.INT4:
            shape[-1] //= 2
        self.codes = graph.stored(code).view("i1").reshape(shape)
        self.scales = graph.constant(scale).reshape(scale.shape)

    def expert(self, e):
        return unpack(self.codes, self.scales, e, np.empty(self.each[1], "f4"))

    def project(self, rows, ids):
        # Use the same dot products for one token and for a batch, as for the router.
        out = np.empty((len(rows), self.each[0]), rows.dtype)
        for e in np.unique(ids):
            which = ids == e
            out[which] = project(rows[which], self.expert(e))
        return out


def decoder(path, c):
    graph = File(path).decoder
    sub = graph.subgraph("decode")
    weights = {}
    _, shapes = layout(c)
    for op in sub.operators:
        if graph.name(op) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
            matrix = graph.matrix(sub, op)
            name = matrix.label.removeprefix(WEIGHT)
            layer, _, role = name.rpartition(".")
            if role in JOINED:
                start = 0
                for part in JOINED[role]:
                    key = f"{layer}.{part}"
                    rows = shapes[key][1][0]
                    weights[key] = Product(matrix, start, rows)
                    start += rows
            else:
                weights[name] = Product(matrix)
        if is_moe(graph, op):
            for i in (3, 5, 7):
                code, scale = (sub.tensors[x] for x in op.inputs[i:i+2])
                key = code.name.decode().removeprefix(WEIGHT).removesuffix("_codes")
                weights[key] = Experts(graph, code, scale)
    for tensor in sub.tensors:
        key = tensor.name.decode().removeprefix(WEIGHT)
        if tensor.type == TYPE.FLOAT32 and key not in weights and graph.stored(tensor) is not None:
            weights[key] = tap_order(key, graph.constant(tensor)) / query_scale(c, key)
    return Decoder(c, weights.__getitem__, normalize=cpu_norm())

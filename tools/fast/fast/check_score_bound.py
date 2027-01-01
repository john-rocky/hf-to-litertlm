"""A lower bound for isolated words at the first attention after recurrent layers."""
import numpy as np

from .check_file import TYPE


class Unknown(Exception):
    """Use the numerical scan."""


def require(condition):
    if not condition:
        raise Unknown


class Trace:
    """Follow producers inside one graph, including the actual bodies of composites."""

    def __init__(self, graph, sub):
        self.graph, self.sub = graph, sub
        self.made = {i: op for op in sub.operators for i in op.outputs}

    def body(self, op):
        return Trace(self.graph, self.graph.model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex])

    def source(self, i, name):
        op = self.made[i]
        require(self.graph.name(op) == name and op.outputs[0] == i)
        require(not getattr(op.builtinOptions, "fusedActivationFunction", 0))
        return op

    def shape(self, i):
        return tuple(self.sub.tensors[i].shape)

    def fixed(self, i, kind=TYPE.FLOAT32):
        t = self.sub.tensors[i]
        require(i >= 0 and i not in self.made and i not in self.sub.inputs and t.type == kind)
        require(self.graph.stored(t) is not None)
        return self.graph.constant(t)

    def norm(self, shape):
        """Check x * rsqrt(mean(x*x) + epsilon) * gain along the head axis."""
        x, gain = self.sub.inputs
        y, = self.sub.outputs
        unit, factor = self.source(y, "MUL").inputs
        require(factor == gain and len(shape) == 4 and self.shape(x) == shape and self.shape(gain) == shape[-1:])
        require(all(self.sub.tensors[i].type == TYPE.FLOAT32 for op in self.sub.operators for i in op.outputs))
        original, inverse = self.source(unit, "MUL").inputs
        require(original == x)
        row, = self.source(inverse, "RSQRT").inputs
        total, sizes = self.source(row, "RESHAPE").inputs
        require(tuple(self.fixed(sizes, TYPE.INT32)) == (*shape[:-1], 1))
        mean, eps = self.source(total, "ADD").inputs
        require(1e-12 <= self.fixed(eps).item() <= 1)
        square, axis = self.source(mean, "MEAN").inputs
        require(self.fixed(axis, TYPE.INT32).item() == 3)
        require(tuple(self.source(square, "MUL").inputs) == (x, x))

    def cut(self, i, first, stop):
        x, start, size = self.source(i, "SLICE").inputs
        require(tuple(self.fixed(start, TYPE.INT32)) == (0, 0, 0, first))
        require(tuple(self.fixed(size, TYPE.INT32)) == (*self.shape(x)[:-1], stop - first))
        return x

    def joined(self, i):
        op = self.source(i, "CONCATENATION")
        require(op.builtinOptions.axis == 3)
        a, b = op.inputs
        return a, b

    def turn(self, i):
        """At position zero cosine is one and sine is zero. Keep the two tensors to check."""
        width = self.shape(i)[-1]
        turned, rest = self.joined(i)
        n = self.shape(turned)[-1]
        x = self.cut(rest, n, width)
        direct, cross = self.source(turned, "ADD").inputs
        part, cosine = self.source(direct, "MUL").inputs
        shifted, sine = self.source(cross, "MUL").inputs
        require(self.cut(part, 0, n) == x)
        negative, left = self.joined(shifted)
        right, minus = self.source(negative, "MUL").inputs
        require(self.fixed(minus).item() == -1 and self.cut(left, 0, n//2) == self.cut(right, n//2, n) == part)
        return x, cosine, sine

    def bound(self, attention):
        scaled, cached = attention.inputs[:2]
        query, scale = self.source(scaled, "MUL").inputs
        update = self.source(cached, "odml.cache_update")
        cache = self.body(update)
        before, new, at = cache.source(cache.sub.outputs[0], "DYNAMIC_UPDATE_SLICE").inputs
        require((before, new, at) == tuple(cache.sub.inputs[[3, 0, 5]]))
        require(update.inputs[3] in self.sub.inputs)
        q, cosine, sine = self.turn(query)
        k, other_cos, other_sin = self.turn(update.inputs[0])
        require((cosine, sine) == (other_cos, other_sin))
        split = self.source(q, "odml.qkv_norm_rope")
        require(split.outputs[1] == k)
        body = self.body(split)
        width = self.shape(q)[-1]
        require(0 < width <= 1024 and self.shape(k)[-1] == width)
        require(self.shape(q) == self.shape(scaled) and self.shape(k) == self.shape(update.inputs[0]))
        require(self.shape(cached)[-1] == width)
        gains = []
        for j, tensor in enumerate((q, k)):
            norm = body.source(body.sub.outputs[j], "odml.rms_norm")
            require(norm.inputs[1] == body.sub.inputs[2+j])
            body.body(norm).norm(self.shape(tensor))
            gain = self.fixed(split.inputs[2+j]).astype("f8")
            require(gain.shape == (width,) and np.max(np.abs(gain)) <= 1e5)
            gains.append(gain)
        # Each normalized vector has length at most sqrt(width). At zero the
        # two gains form one diagonal matrix between them. Its norm is the
        # largest absolute diagonal entry. A sum of at most 1024 terms
        # costs less than 0.000062 in float32. Leave 1% for both norms,
        # the products and the dot. Epsilon covers any flushed squares.
        factor = abs(self.fixed(scale).item())
        require(factor <= 1)
        peak = 1.01 * width * factor * np.max(np.abs(gains[0] * gains[1])) + 1e-6
        return -float(peak), cosine, sine


def isolated(program):
    """Return a bound and the position tensors it requires, or leave the scan intact."""
    if (not program.independent or "embeddings" not in program.inputs or program.slots != program.spelled
            or program.custom or program.mixtures or getattr(program.sub, "half_products", None)):
        return None
    attention, _ = program.attentions[program.depths - 1][0]
    require(attention.inputs[3] == program.inputs["mask"])
    trace = Trace(program.graph, program.sub)
    require(trace.source(attention.inputs[1], "odml.cache_update").inputs[3] == program.inputs[f"kv_cache_k_{program.layer}"])
    return trace.bound(attention)


def same_positions(part, rows):
    """The embedder appends a constant. Only that suffix reaches the angle lookup."""
    helpers = [(g, name) for g in part.graph.file.helpers for name in g.signatures if "embeddings" in g.ports(name)[1]]
    if len(helpers) != 1:
        return False
    graph, name = helpers[0]
    sub = graph.subgraph(name)
    if [graph.name(o) for o in sub.operators] != ["RESHAPE", "EMBEDDING_LOOKUP", "CONCATENATION", "RESHAPE"]:
        return False
    ids, lookup, join, out = sub.operators
    ports, results = graph.ports(name)
    if (len(ports) != 1 or ids.inputs[0] != ports.get("token_ids") or out.outputs[0] != results["embeddings"]
            or ids.outputs[0] != lookup.inputs[0] or len(join.inputs) != 2 or join.inputs[0] != lookup.outputs[0]
            or join.outputs[0] != out.inputs[0] or join.builtinOptions.axis != 1):
        return False
    table = graph.matrix(sub, lookup)
    if (table.rows < rows or tuple(sub.tensors[lookup.outputs[0]].shape) != (1, table.columns)
            or tuple(sub.tensors[ids.inputs[0]].shape) != (1, 1)
            or graph.stored(sub.tensors[join.inputs[1]]) is None):
        return False
    trace = Trace(part.graph, part.sub)
    if any(p.source == part.inputs["embeddings"] for products in part.products.values() for p in products):
        return False
    for ops in part.operators.values():
        for op in ops:
            if part.inputs["embeddings"] in op.inputs:
                if part.graph.name(op) != "SLICE" or op.inputs[0] != part.inputs["embeddings"]:
                    return False
                start = trace.fixed(op.inputs[1], TYPE.INT32)
                if start.shape != (3,) or start[-1] < table.columns:
                    return False
    return True

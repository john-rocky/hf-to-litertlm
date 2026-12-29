"""Move a row selection back to the inputs of the last row-independent steps."""

from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass
from math import prod

import numpy as np

from .cut import BROADCAST, NORMALIZE, REDUCE, RESHAPE, UNARY
from .deconv import multiply_adds
from .model import (
    OP, TYPE, Error, Model, append_buffer, append_tensor, code, fixed, items, op_name, operation,
    schema, shape, staging, write_verified,
)
from .runtime import NUMPY_TYPES
from .transforms import _check_sidecars, constant, isolate_signatures

SELECTORS = {OP.SLICE, OP.STRIDED_SLICE, OP.GATHER, OP.SPLIT}
WORTH = .01  # many files drop a row or two behind their last multiplication, which saves no time


@dataclass
class Selection:
    source: int
    axis: int
    count: int
    outputs: list[int]
    positions: range | list[int] | None = None
    index: int | None = None
    batch: tuple = ()


def _axis(before, after, axis):
    # Equal lengths alone are ambiguous in a square matrix.
    if prod(before) == prod(after):
        for i, size in enumerate(before):
            if size == after[axis] and prod(before[i+1:]) == prod(after[axis+1:]):
                return i


class Rows:
    def __init__(self, model, graph):
        self.model, self.graph = model, graph
        self.tensors = graph.tensors

    def dims(self, i):
        return shape(self.tensors[i])

    def values(self, i):
        t = self.tensors[i]
        dtype = {TYPE.INT32: "<i4", TYPE.INT64: "<i8"}.get(t.type)
        if dtype and constant(self.model, t) and i not in items(self.graph.inputs):
            return np.frombuffer(self.model.buffers[t.buffer].data, dtype).tolist()

    def table(self, i):
        t = self.tensors[i]
        if t.type in NUMPY_TYPES and constant(self.model, t) and i not in items(self.graph.inputs) and not t.sparsity:
            return np.frombuffer(self.model.buffers[t.buffer].data, NUMPY_TYPES[t.type]).reshape(shape(t))

    def safe(self, op):
        if (code(self.model.operatorCodes[op.opcodeIndex]) == OP.CUSTOM
                or len(items(op.intermediates)) or any(items(op.mutatingVariableInputs))):
            return False
        tensors = (self.tensors[i] for i in [*items(op.inputs), *items(op.outputs)] if i >= 0)
        return all(fixed(t) and not t.isVariable and all(d > 0 for d in shape(t)) for t in tensors)

    def spans(self, op):
        dims = self.dims(op.inputs[0])
        vectors = [self.values(i) for i in op.inputs[1:]]
        if any(v is None for v in vectors):
            return
        if len(vectors) == 2:
            start, size = vectors
            if (len(start) == len(size) == len(dims)
                    and all(0 <= b < n and (s == -1 or 0 < s <= n-b) for b, s, n in zip(start, size, dims))):
                return [range(b, n if s == -1 else b+s) for b, s, n in zip(start, size, dims)]
            return
        opts = op.builtinOptions
        if (not opts or opts.offset or opts.newAxisMask or opts.ellipsisMask
                or len(vectors[0]) > len(dims) or any(len(v) != len(vectors[0]) for v in vectors)):
            return
        spans = []
        for i, (n, b, e, s) in enumerate(zip(dims, *vectors)):
            if not s:
                return
            bit = 1 << i
            if opts.shrinkAxisMask & bit:
                if opts.beginMask & bit:
                    b = 0
                if not -n <= b < n or s != 1:
                    return
                spans.append(range(b % n, b % n + 1))
            else:
                start = None if opts.beginMask & bit else b
                stop = None if opts.endMask & bit else e
                spans.append(range(n)[start:stop:s])
        return spans + [range(n) for n in dims[len(spans):]]

    def selection(self, op, uses):
        kind = op_name(self.model, op)
        opts = op.builtinOptions
        x = op.inputs[1 if kind == "SPLIT" else 0]
        dims = self.dims(x)
        outs = [i for i in op.outputs if i >= 0 and uses[i]]
        if not dims or not outs or not self.safe(op):
            return
        if kind == "GATHER":
            axis = getattr(opts, "axis", 0) % len(dims)
            index = op.inputs[1]
            indices = self.dims(index)
            batch = getattr(opts, "batchDims", 0)
            if batch < 0:
                batch += len(indices)
            if 0 <= batch <= axis and indices[:batch] == dims[:batch]:
                count = prod(indices[batch:])
                if count < dims[axis]:
                    prefix = dims[:batch] if prod(dims[:batch]) > 1 else ()
                    rows = self.values(index)
                    if rows and not prefix and all(0 <= i < dims[axis] for i in rows):
                        return Selection(x, axis, count, outs, rows)
                    return Selection(x, axis, count, outs, index=index, batch=prefix)
        elif kind == "SPLIT":
            which = self.values(op.inputs[0])
            if not which or len(outs) == len(op.outputs):
                return
            axis = which[0] % len(dims)
            width = dims[axis] // len(op.outputs)
            positions = [i for k, y in enumerate(op.outputs) if y >= 0 and uses[y]
                         for i in range(k * width, (k+1) * width)]
            return Selection(x, axis, len(positions), outs, positions)
        else:
            spans = self.spans(op)
            if spans:
                changed = [a for a, s in enumerate(spans) if s != range(dims[a])]
                if len(changed) == 1:
                    a, = changed
                    if 0 < len(spans[a]) < dims[a]:
                        return Selection(x, a, len(spans[a]), outs, spans[a])

    def through(self, op, a, batch):
        """Return the input ports and axes needing the very same rows."""
        if len(op.outputs) != 1 or not len(items(op.inputs)) or not self.safe(op):
            return
        kind, opts = op_name(self.model, op), op.builtinOptions
        xs, out = op.inputs, self.dims(op.outputs[0])
        x = self.dims(xs[0])
        # Per-example indices may move only while the batch prefix stays put.
        if batch and kind == "BATCH_MATMUL" and len(x) != len(out):
            return
        if kind in UNARY or kind in NORMALIZE and a < len(out)-1:
            return {0: a}
        if kind in BROADCAST:
            ports = {}
            for port, i in enumerate(xs):
                dims = self.dims(i)
                # Legacy SELECT can use a vector of flags for the first axis.
                if kind == "SELECT" and port == 0 and len(dims) == 1 and len(out) > 1:
                    if a == 0:
                        ports[port] = 0
                    continue
                b = a + len(dims) - len(out)
                if b >= 0 and dims[b] != 1:
                    if batch and len(dims) != len(out):
                        return
                    ports[port] = b
            return ports
        if kind in REDUCE:
            axes = self.values(xs[1])
            if axes is not None and x:
                reduced = {j % len(x) for j in axes}
                kept = [j for j in range(len(x)) if j not in reduced]
                if batch and any(j < len(batch) for j in reduced):
                    return
                b = a if getattr(opts, "keepDims", False) else kept[a]
                if b not in reduced:
                    return {0: b}
        if kind in RESHAPE:
            if len(xs) == 1 or self.values(xs[1]) is not None:
                return {0: _axis(x, out, a)}
        if kind == "TRANSPOSE":
            order = self.values(xs[1])
            if order and len(order) == len(out) and order[:len(batch)] == list(range(len(batch))):
                return {0: order[a]}
        if kind == "FULLY_CONNECTED" and a < len(out)-1:
            w = self.dims(xs[1])
            if len(w) == 2 and x and w[-1] == x[-1] and out[-1] == w[0]:
                return {0: _axis(x[:-1], out[:-1], a)}
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            if a == 0:
                return {0: a}
            if a in (1, 2) and self.dims(xs[1])[a] == 1 and (opts.strideH, opts.strideW)[a-1] == 1:
                return {0: a}
        if kind == "BATCH_MATMUL" and a == len(out)-2 and len(x) >= 2:
            return {0: len(x) - (1 if getattr(opts, "adjX", False) else 2)}
        if kind == "GATHER" and not batch and x and not getattr(opts, "batchDims", 0):
            axis = getattr(opts, "axis", 0) % len(x)
            rank = len(self.dims(xs[1]))
            if axis <= a < axis + rank:
                return {1: a-axis}
            return {0: a if a < axis else a-rank+1}
        if kind == "CONCATENATION" and opts.axis % len(out) != a:
            return dict.fromkeys(range(len(xs)), a)
        if kind in ("SLICE", "STRIDED_SLICE") and len(x) == len(out):
            spans = self.spans(op)
            if spans and spans[a] == range(x[a]):
                return {0: a}

    def plan(self, pick, producers, uses):
        # Wait for all branches, including both paths through a residual or norm.
        requests = defaultdict(list)
        pending = [(pick.source, pick.axis)]
        plan = {}
        while pending:
            y, axis = pending.pop()
            requests[y].append(axis)
            if len(requests[y]) != uses[y] or len(set(requests[y])) != 1 or y not in producers:
                continue
            op = producers[y]
            ports = self.through(op, axis, pick.batch)
            if not ports:
                continue
            needs = [(op.inputs[p], a) for p, a in ports.items()]
            if not all(self.compatible(i, a, pick) for i, a in needs) or self.per_axis(y, axis):
                continue
            plan[y] = axis, ports
            pending.extend(needs)
        # Swapping two selections can make a larger temporary and undo itself on the next run.
        if any(code(self.model.operatorCodes[producers[y].opcodeIndex]) not in SELECTORS for y in plan):
            return plan

    def compatible(self, i, a, pick):
        dims = self.dims(i)
        return (a is not None and len(pick.batch) <= a < len(dims) and dims[:len(pick.batch)] == pick.batch
                and dims[a] == self.dims(pick.source)[pick.axis] and not self.per_axis(i, a))

    def per_axis(self, i, a):
        q = self.tensors[i].quantization
        return q and (q.detailsType or len(items(q.scale)) > 1 and q.quantizedDimension == a)

    def param(self, values):
        b = append_buffer(self.model, np.array(values, "<i4"))
        return append_tensor(self.graph, f"trim/shape_{b}", TYPE.INT32, [len(values)], b)

    def apply(self, target, pick, plan):
        ops, selected = [], {}
        index, begin = pick.index, None
        index_shape = (*pick.batch, pick.count)
        if index is None:
            if np.all(np.diff(pick.positions) == 1):
                begin = pick.positions[0]  # neighbors need no index, only a SLICE
            else:
                index = self.param(pick.positions)
        elif self.dims(index) != index_shape:
            index = append_tensor(self.graph, f"trim/index_{index}", self.tensors[index].type, index_shape)
            ops.append(operation(self.model, OP.RESHAPE, [pick.index, self.param(index_shape)], [index]))

        def smaller(i, axis):
            dims = list(self.dims(i))
            dims[axis] = pick.count
            return dims

        def take(i, axis):
            if i in plan:
                return i
            if (i, axis) not in selected:
                t = copy(self.tensors[i])
                y = len(self.tensors)
                t.shape, t.shapeSignature = smaller(i, axis), None
                t.name, t.buffer, t.sparsity = f"trim/rows_{y}".encode(), 0, None
                self.tensors.append(t)
                table = self.table(i) if pick.index is None else None
                if table is not None:
                    # LiteRT's GPU path on a Mac rejected SLICE on a constant.
                    t.buffer = append_buffer(self.model, table.take(pick.positions, axis))
                elif begin is None:
                    opts = schema.GatherOptionsT(axis=axis, batchDims=len(pick.batch))
                    ops.append(operation(self.model, OP.GATHER, [i, index], [y], opts, version=5 if pick.batch else 1))
                else:
                    start = self.param([begin if a == axis else 0 for a in range(len(t.shape))])
                    ops.append(operation(self.model, OP.SLICE, [i, start, self.param(t.shape)], [y], schema.SliceOptionsT()))
                selected[i, axis] = y
            return selected[i, axis]

        # A runtime index may itself be computed just before the selection.
        # Place the shortened steps there, after all their full-sized inputs.
        kept = []
        for j, op in enumerate(self.graph.operators):
            if op is target:
                break
            if len(items(op.outputs)) != 1 or op.outputs[0] not in plan:
                kept.append(op)
                continue
            y = op.outputs[0]
            axis, ports = plan[y]
            dims = smaller(y, axis)
            kind = op_name(self.model, op)
            self.tensors[y].shape, self.tensors[y].shapeSignature = dims, None
            op.inputs = [take(i, ports[p]) if p in ports else i for p, i in enumerate(op.inputs)]
            if kind in RESHAPE:
                op = operation(self.model, OP.RESHAPE, [op.inputs[0], self.param(dims)], [y])
            elif kind == "SLICE":
                op.inputs[2] = self.param(dims)
            elif kind == "STRIDED_SLICE" and axis < len(self.values(op.inputs[1])):
                op.builtinOptions.beginMask |= 1 << axis
                op.builtinOptions.endMask |= 1 << axis
            ops.append(op)
        if len(pick.outputs) > 1:
            target.builtinOptions.numSplits = len(pick.outputs)
            target.outputs = pick.outputs
            ops.append(target)
        else:
            y, = pick.outputs
            if self.dims(pick.source) == self.dims(y):
                ops[-1].outputs = [y]
            else:
                ops.append(operation(self.model, OP.RESHAPE, [pick.source, self.param(self.dims(y))], [y]))
        self.graph.operators = kept + ops + self.graph.operators[j+1:]

    def run(self, preview=False):
        changed = set()
        graph = self.graph
        candidates = [op for op in graph.operators if code(self.model.operatorCodes[op.opcodeIndex]) in SELECTORS]
        refresh = True
        for op in reversed(candidates):
            if refresh:
                producers = {i: o for o in graph.operators for i in items(o.outputs)}
                uses = Counter(i for o in graph.operators for side in (o.inputs, o.intermediates) for i in items(side))
                uses.update(items(graph.outputs))
                refresh = False
            pick = self.selection(op, uses)
            if pick and uses[pick.source] == 1:
                plan = self.plan(pick, producers, uses)
                if plan:
                    if preview:
                        return True
                    self.apply(op, pick, plan)
                    changed.update(plan)
                    refresh = True
        return len(changed)


def shorten(model, graphs):
    """Change the graphs in place. Return how many operators changed in each, and the share of multiplications gone."""
    before = multiply_adds(model)[1]
    counts = {i: Rows(model, model.subgraphs[i]).run() for i in sorted(graphs)}
    return counts, 1 - multiply_adds(model)[1] / before if before else 0


def saving(source):
    """The share of multiplications that trim would leave out. The source stays as it is."""
    model = source.model
    graphs = {s.graph for s in source.signatures.values()}
    if (model.externalBuffers or model.externalBufferGroups
            or not any(Rows(model, model.subgraphs[i]).run(preview=True) for i in graphs)):
        return 0
    model = copy(model)
    model.subgraphs = deepcopy(model.subgraphs)
    model.buffers, model.operatorCodes = list(model.buffers), list(model.operatorCodes)
    return shorten(model, graphs)[1]


def trim(src, dst, *, signature=None, cases=(), minimum=60, least=0):
    from .accept import verify

    source = Model(src)
    model = source.model
    _check_sidecars(model)
    if signature is not None:
        if signature not in source.signatures:
            raise Error(f"Choose one signature of {', '.join(source.signatures)}")
        isolate_signatures(source, {signature})
    graphs = {s.graph for s in source.signatures.values() if signature is None or s.key == signature}
    counts, share = shorten(model, graphs)
    count = sum(counts.values())
    if not count or share < least:
        return None, [], 0
    message = (f"{count} {'operator now works' if count == 1 else 'operators now work'} on fewer rows. "
               f"Saved {share:.2%} of multiplications in FULLY_CONNECTED, CONV and BATCH_MATMUL.")
    changed = [s.key for s in source.signatures.values() if counts.get(s.graph)]
    with staging(dst, [src, *(case.path for case in cases)]) as temporary:
        output = write_verified(temporary, model, source.archive())
        rows = verify(Model(src), output, cases, minimum, required=changed, command="trim")
    return message, rows, len(output.data)

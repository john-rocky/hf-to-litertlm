"""Keep the key and value caches of a token step in the app.

The new step reads the old caches and the current row separately, and adds up the
same products in another order. DUS below stands for DYNAMIC_UPDATE_SLICE.
"""
import copy
import json
import sys
from collections import Counter
from math import prod
from types import SimpleNamespace

import numpy as np

from . import stream as st
from .accept import ComparisonFailed, two_kernels
from .model import (
    OP, TYPE, Error, Model, append_buffer, append_tensor, code, fixed, items,
    name, op_name, operation, schema as S, shape, signatures, small_weights, staging, _header_and_payloads,
)
from .transforms import _check_sidecars, constant, subgraph_references

KEY = "faster_tflite.kvstep"
NOTE = ("Keep the caches in your app. Mask every unused slot, as for the old step, "
        "and fill it with zeros or other finite values of the usual size. Sums run in another order, so answers can differ.")


def need(ok, reason="unexpected attention shape or wiring"):
    if not ok:
        raise Error(reason)


def layout(path):
    """Read a path or model bytes. signatures[key] lists layers in execution order.
    Use default for unsigned graphs. Flatten leading cache dimensions to heads.
    head_offset counts heads. row_offset counts flat output elements.
    A null row_output means no exported row. See row_input for host rows.
    """
    data = path if isinstance(path, (bytes, bytearray, memoryview)) else Model(path).data
    model = S.Model.GetRootAs(data)
    entries = [model.Metadata(i) for i in range(model.MetadataLength())
               if name(model.Metadata(i).Name()) == KEY]
    need(len(entries) == 1, f"expected one {KEY} entry")
    buf = model.Buffers(entries[0].Buffer())
    raw = data[buf.Offset():buf.Offset()+buf.Size()] if buf.Size() else buf.DataAsNumpy()
    doc = json.loads(bytes(raw))
    need(doc["version"] == 1, "unsupported kvstep layout")
    return doc


def infer(kind, opt, shapes, const):
    """Infer dimensions from proven operands. Unknown shape rules fail closed."""
    x = shapes[0]
    if kind in (OP.RSQRT, OP.LOGISTIC, OP.TANH, OP.SOFTMAX, OP.NEG, OP.CAST,
                OP.SIN, OP.COS, OP.SQUARE, OP.DEQUANTIZE, OP.QUANTIZE, OP.RELU):
        return x
    if kind in (OP.ADD, OP.SUB, OP.MUL, OP.DIV, OP.MAXIMUM, OP.MINIMUM,
                OP.EQUAL, OP.LESS, OP.GREATER, OP.SELECT_V2):
        return np.broadcast_shapes(*shapes)
    if kind == OP.RESHAPE:
        dims = const(1) if len(shapes) > 1 else tuple(map(int, opt.newShape))
        need(dims.count(-1) <= 1 and all(i >= -1 for i in dims))
        if -1 in dims:
            size = -prod(dims)
            need(size > 0)
            dims = tuple(prod(x)//size if i == -1 else i for i in dims)
        need(prod(x) == prod(dims))
        return dims
    if kind == OP.FILL:
        return const(0)
    if kind == OP.BROADCAST_TO:
        dims = const(1)
        need(np.broadcast_shapes(x, dims) == dims)
        return dims
    if kind == OP.TILE:
        return tuple(i*j for i, j in zip(x, const(1), strict=True))
    if kind == OP.SLICE:
        dims = []
        for d, b, n in zip(x, const(1), const(2), strict=True):
            need(0 <= b <= d and (n == -1 or 0 <= n <= d-b))
            dims.append(d-b if n == -1 else n)
        return tuple(dims)
    if kind == OP.TRANSPOSE:
        perm = const(1)
        need(sorted(perm) == list(range(len(x))))
        return tuple(x[i] for i in perm)
    if kind in (OP.SUM, OP.MEAN, OP.REDUCE_MAX):
        axes = {i % len(x) for i in const(1)}
        return tuple(1 if i in axes else n for i, n in enumerate(x)
                     if opt.keepDims or i not in axes)
    if kind == OP.CONCATENATION:
        axis = opt.axis % len(x)
        need(all(s[:axis]+s[axis+1:] == x[:axis]+x[axis+1:] for s in shapes))
        return x[:axis] + (sum(s[axis] for s in shapes),) + x[axis+1:]
    if kind == OP.PACK:
        need(all(s == x for s in shapes))
        axis = opt.axis % (len(x)+1)
        return x[:axis] + (len(shapes),) + x[axis:]
    if kind == OP.FULLY_CONNECTED:
        units, width = shapes[1]
        need(width > 0 and prod(x) % width == 0)
        if opt.keepNumDims:
            need(x[-1] == width)
            return (*x[:-1], units)
        return (prod(x)//width, units)
    if kind == OP.BATCH_MATMUL:
        y = shapes[1]
        opt = opt or S.BatchMatMulOptionsT()
        need(x[-2 if opt.adjX else -1] == y[-1 if opt.adjY else -2])
        return (*np.broadcast_shapes(x[:-2], y[:-2]),
                x[-1 if opt.adjX else -2], y[-2 if opt.adjY else -1])
    if kind == OP.DYNAMIC_UPDATE_SLICE:
        return x
    raise Error("unproven shape rule")


class Step:
    def __init__(self, m, g, split, vt, rows, no_dus):
        self.m, self.g = m, g
        self.split, self.vt, self.rows = split, vt, rows
        self.no_dus = no_dus
        self.p = {int(t): o for o in g.operators for t in o.outputs}
        self.inputs = set(map(int, g.inputs))
        self.drop, self.replace, self.parts = set(), {}, {}
        self.updates, self.log = {}, []
        self.layers, self.converted = [], set()
        self.exported = {}
        self.exclusive = Counter()
        self.constants = {}

    def constant(self, t):
        a = self.g.tensors[t]
        return (t >= 0 and t not in self.inputs and t not in self.p and constant(self.m, a))

    def vec(self, t):
        a = self.g.tensors[t]
        need(self.constant(t) and a.type in (TYPE.INT32, TYPE.INT64) and prod(shape(a)) <= 32,
             f"expected constant integer tensor {t}")
        v = np.frombuffer(self.m.buffers[a.buffer].data, "<i4" if a.type == TYPE.INT32 else "<i8")
        need(v.size == prod(shape(a)))
        return tuple(map(int, v))

    def prove(self, targets):
        # Walk backwards, then check in graph order, including deep decoder chains.
        ports = {OP.FILL: (0,), OP.RESHAPE: (1,), OP.TILE: (1,), OP.BROADCAST_TO: (1,),
                 OP.TRANSPOSE: (1,), OP.SLICE: (1, 2), OP.STRIDED_SLICE: (1, 2, 3),
                 OP.SUM: (1,), OP.MEAN: (1,), OP.REDUCE_MAX: (1,)}
        todo = set(targets)
        for o in reversed(self.g.operators):
            if todo.intersection(o.outputs):
                for j in ports.get(self.kind(o), ()):
                    if j < len(o.inputs):
                        i = int(o.inputs[j])
                        need(self.constant(i), f"{op_name(self.m, o)} tensor {o.outputs[0]} "
                             f"requires constant tensor {i} ({name(self.g.tensors[i].name)})")
                todo.update(int(i) for i in o.inputs if i >= 0)
        tensors = self.g.tensors
        known = {}
        for t in todo:
            a = tensors[t]
            need(fixed(a) and not a.isVariable, f"dynamic or variable tensor {t}")
            if t not in self.p:
                need(t in self.inputs or self.constant(t), f"unknown tensor {t}")
                known[t] = shape(a)
        for o in self.g.operators:
            for t in todo.intersection(o.outputs):
                try:
                    ins = list(map(int, o.inputs))
                    dims = infer(self.kind(o), o.builtinOptions, [known[i] for i in ins if i >= 0],
                                 lambda j: self.vec(ins[j]))
                    need(dims == shape(tensors[t]), f"inferred {dims}, declared {shape(tensors[t])}")
                    known[t] = dims
                except (ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError) as e:
                    raise Error(f"{op_name(self.m, o)} tensor {t} ({name(tensors[t].name)}): {e}") from e

    def sh(self, t):
        a = self.g.tensors[t]
        need(t >= 0 and fixed(a) and not a.isVariable and a.type == TYPE.FLOAT32
             and not len(items(getattr(a.quantization, 'scale', None))),
             "expected fixed float32 attention")
        return shape(a)

    def kind(self, o):
        return code(self.m.operatorCodes[o.opcodeIndex]) if o else None

    def get(self, t, kind, count, remove=False):
        o = self.p.get(t)
        need(self.kind(o) == kind and len(o.inputs) == count and len(o.outputs) == 1
             and min(o.inputs) >= 0 and not getattr(o.builtinOptions, "fusedActivationFunction", 0),
             f"unsupported producer at tensor {t}")
        if remove:
            self.drop.add(t)
        return tuple(map(int, o.inputs))

    def view(self, t, remove=False):
        if self.kind(self.p.get(t)) == OP.RESHAPE:
            x, dims = self.get(t, OP.RESHAPE, 2, remove)
            need(self.vec(dims) == self.sh(t) and prod(self.sh(x)) == prod(self.sh(t)))
            return x
        return t

    def bmm(self, t):
        a, b = self.get(t, OP.BATCH_MATMUL, 2)
        opt = self.p[t].builtinOptions
        need(not getattr(opt, "adjX", False), "unsupported BATCH_MATMUL adjX")
        return a, b, bool(getattr(opt, "adjY", False))

    def source(self, t, transpose):
        """Trace the physical layout, accounting for the BMM transpose."""
        h, n, d = self.sh(t)
        x = self.view(t, True)
        if transpose:
            permuted = x
            x, perm = self.get(x, OP.TRANSPOSE, 2, True)
            if self.vec(perm) == (0, 2, 1):
                need(self.sh(permuted) == (h, n, d) and self.sh(x) == (h, d, n))
                x = self.view(x, True)
            else:
                need(self.vec(perm) == (0, 1, 3, 2) and self.sh(permuted) == (1, h, n, d))
            d, n = n, d
        need(self.sh(x) == (1, h, n, d), "not a single-batch cache")
        kind = self.kind(self.p.get(x))
        if kind == OP.CONCATENATION:
            old, row = self.get(x, kind, 2, True)
            need(self.p[x].builtinOptions.axis in (2, -2))
            mode = ("append",)
            n -= 1
        elif kind == OP.ADD:
            a, b = self.get(x, kind, 2, True)
            old, keep = self.get(a, OP.MUL, 2, True)
            row, cur = self.get(b, OP.MUL, 2, True)
            need(self.sh(keep) == self.sh(cur) == (1, 1, n, 1))
            mode = ("blend", keep, cur)
        else:
            need(not self.no_dus, "DUS declined by --no-dus")
            old, row, pos = self.get(x, OP.DYNAMIC_UPDATE_SLICE, 3, True)
            need(shape(self.g.tensors[pos]) == (4,) and self.g.tensors[pos].type == TYPE.INT32)
            mode = ("update", pos)
            self.updates[x] = row
        need(n > 0 and self.sh(old) == (1, h, n, d) and self.sh(row) == (1, h, 1, d),
             "expected a single new row")
        return old, row, mode, x

    def const(self, v):
        a = np.asarray(v, dtype=np.int32)
        k = tuple(a)
        if k not in self.constants:
            self.constants[k] = self.tensor(a.shape, TYPE.INT32, append_buffer(self.m, a))
        return self.constants[k]

    def tensor(self, dims, dtype=TYPE.FLOAT32, buf=0):
        return append_tensor(self.g, f"kv_{len(self.g.tensors)}", dtype, dims, buf)

    def emit(self, op, args, dims, opt=None, out=None):
        t = self.tensor(dims) if out is None else out
        self.ops.append(operation(self.m, op, args, [t], opt))
        return t

    def reshape(self, x, dims, out=None):
        return self.emit(OP.RESHAPE, [x, self.const(dims)], dims, S.ReshapeOptionsT(), out)

    def setshape(self, t, dims):
        a = self.g.tensors[t]
        a.shape, a.shapeSignature = list(dims), None

    def cache(self, t, transpose):
        """Collect adjacent layer slices. Optionally replace them with inputs."""
        _, h, n, d = self.sh(t)
        tail = (d, n) if transpose else (n, d)
        if t in self.g.inputs:
            root, start = t, 0
        else:
            x = self.view(t, True)
            root, begin, size = self.get(x, OP.SLICE, 3, True)
            need(root in self.g.inputs, "cache slice must read an input")
            src = self.sh(root)
            a, z = self.vec(begin), self.vec(size)
            need(len(a) == len(src) == len(z))
            if len(src) == 4:
                need(src[0] == 1 and a == (0, a[1], 0, 0) and z == (1, h, n, d))
                start = a[1]
            else:
                need(len(src) == 5 and src[1:3] == (1, h)
                     and a == (a[0], 0, 0, 0, 0) and z == (1, 1, h, n, d))
                start = a[0] * h
            need(src[-2:] == (n, d) and self.sh(x) == z)
        self.parts.setdefault(root, []).append((start, h, t, transpose))
        if transpose or (self.split and root != t):
            self.exclusive.update({root} if root == t else {root, t, x})
        if self.split or root == t:
            return

        # Packed variant retains a slice in the requested storage order.
        z = (*z[:-2], *tail)
        self.setshape(x, z)
        self.emit(OP.SLICE, [root, begin, self.const(z)], z, S.SliceOptionsT(), x)
        if x != t:
            self.setshape(t, (1, h, *tail))
            self.reshape(x, self.sh(t), t)

    def layer(self, out):
        w3, v3, adj_v = self.bmm(out)
        w = self.view(w3)
        (bias_sum,) = self.get(w, OP.SOFTMAX, 1)
        scaled, bias = self.get(self.view(bias_sum), OP.ADD, 2)
        op = self.p.get(bias)
        if self.kind(op) == OP.RESHAPE:
            bias = int(op.inputs[0])
        scores, _ = self.get(self.view(scaled), OP.MUL, 2)
        q, k3, adj_k = self.bmm(scores)
        need(len(self.sh(q)) == len(self.sh(k3)) == len(self.sh(v3)) == 3)
        h, r, d = self.sh(q)
        n = self.sh(v3)[2 if adj_v else 1]
        need(self.sh(k3) == ((h, n, d) if adj_k else (h, d, n))
             and self.sh(v3) == ((h, d, n) if adj_v else (h, n, d))
             and self.sh(out) == (h, r, d) and self.sh(scores) == self.sh(w3) == (h, r, n))
        k, kr, mode, ku = self.source(k3, not adj_k)
        v, vr, other, vu = self.source(v3, adj_v)
        need(mode == other, "different K/V selectors")
        n = self.sh(k)[2]
        need(self.sh(v) == self.sh(k) and min(h, r, d) > 0)
        self.layers.append((mode, (k, kr, ku), (v, vr, vu), bias))
        self.log.append(f"{h} heads, {n} tokens of {d} numbers in each cache"
                        f"{f', {r} queries per head' if r > 1 else ''}"
                        f"{', value caches turned' if self.vt else ''}")

        self.ops = self.replace[scores] = []
        self.cache(k, False)
        query = self.reshape(q, (1, h, r, d))

        def mm(a, b, dims, adj=False):
            return self.emit(OP.BATCH_MATMUL, [a, b], dims, S.BatchMatMulOptionsT(adjY=adj))

        def swap(t, dims):
            if r == 1:
                return self.reshape(t, dims)
            return self.emit(OP.TRANSPOSE, [t, self.const([0, 1, 3, 2])], dims, S.TransposeOptionsT())

        old = mm(k, query, (1, h, n, r), True)
        one = (1, h, r, 1)
        new = mm(query, kr, one, True)
        full = (1, h, r, n)
        if mode[0] == "update":
            # Use the same clamped position on [1,H,N,G]. Only scores move.
            score = swap(new, (1, h, 1, r))
            old = self.emit(OP.DYNAMIC_UPDATE_SLICE, [old, score, mode[1]],
                            (1, h, n, r), S.DynamicUpdateSliceOptionsT())
        joined = swap(old, full)
        if mode[0] == "append":
            joined = self.emit(OP.CONCATENATION, [joined, new], (1, h, r, n+1),
                               S.ConcatenationOptionsT(axis=3))
        else:
            if mode[0] == "update":
                z = (1, 1, n, 1)
                zeros = self.tensor(z, buf=append_buffer(self.m, np.zeros(n, np.float32)))
                unit = self.tensor((1,)*4, buf=append_buffer(self.m, np.ones(1, np.float32)))
                cur = self.emit(OP.DYNAMIC_UPDATE_SLICE, [zeros, unit, mode[1]], z,
                                S.DynamicUpdateSliceOptionsT())
                keep = self.emit(OP.SUB, [unit, cur], z, S.SubOptionsT())
            else:
                _, keep, cur = mode
            a = self.reshape(keep, (1, 1, 1, n))
            b = self.reshape(cur, (1, 1, 1, n))
            if mode[0] == "blend":
                left = self.emit(OP.MUL, [joined, a], full, S.MulOptionsT())
                right = self.emit(OP.MUL, [new, b], full, S.MulOptionsT())
                joined = self.emit(OP.ADD, [left, right], full, S.AddOptionsT())
        self.reshape(joined, self.sh(scores), scores)

        # The original scale, mask, softmax and weight views stay in place.
        self.ops = self.replace[out] = []
        self.cache(v, self.vt)
        weights = self.reshape(w3, self.sh(joined))
        if mode[0] == "append":
            def part(offset, dims):
                return self.emit(OP.SLICE, [weights, self.const([0, 0, 0, offset]), self.const(dims)],
                                 dims, S.SliceOptionsT())
            prior, current = part(0, full), part(n, one)
        else:
            prior = self.emit(OP.MUL, [weights, a], full, S.MulOptionsT())
            current = mm(weights, b, one, True)
        y = (1, h, r, d)
        if self.vt:
            prev = swap(mm(v, prior, (1, h, d, r), True), y)
        else:
            prev = mm(prior, v, y)
        last = self.emit(OP.MUL, [current, vr], y, S.MulOptionsT())
        total = self.emit(OP.ADD, [prev, last], y, S.AddOptionsT())
        self.reshape(total, self.sh(out), out)

    def outputs(self):
        """Convert direct or stacked full-cache results only with --rows."""
        pending = set(self.updates)
        for t in self.g.outputs:
            if t in pending:
                need(self.rows, "full-cache output requires --rows and host scatter")
                row = self.updates[t]
                self.ops = self.replace[t] = []
                self.setshape(t, self.sh(row))
                self.reshape(row, self.sh(row), t)
                self.converted.add(t)
                self.exclusive[t] = 2
                self.exported[t] = (t, 0)
                pending.remove(t)
            elif self.kind(self.p.get(t)) == OP.RESHAPE:
                x = self.p[t].inputs[0]
                o = self.p.get(x)
                if self.kind(o) != OP.CONCATENATION or not pending.intersection(o.inputs):
                    continue
                need(self.rows, "stacked cache output requires --rows and host scatter")
                self.view(t, True)
                rows = list(o.inputs)
                need(set(rows) <= pending and o.builtinOptions.axis == 0
                     and self.sh(t) == (len(rows), *self.sh(rows[0])))
                self.get(x, OP.CONCATENATION, len(rows), True)
                self.ops = self.replace[t] = []
                values = [self.updates[j] for j in rows]
                dims = (len(rows), *self.sh(values[0])[1:])
                y = self.emit(OP.CONCATENATION, values, dims, S.ConcatenationOptionsT(axis=0))
                self.setshape(t, (len(rows), 1, *dims[1:]))
                self.reshape(y, self.sh(t), t)
                self.converted.add(t)
                for j, update in enumerate(rows):
                    self.exclusive[update] = 2
                    self.exported[update] = (t, j*prod(dims[1:]))
                pending.difference_update(rows)
        # Remaining updates are internal. Reject any surviving consumers below.

    def partition(self):
        maps, slots = {}, {}
        uses = Counter(i for o in self.g.operators for i in o.inputs)
        uses.update(self.g.outputs)
        for t, count in self.exclusive.items():
            need(uses[t] == count, f"cache tensor {t} used in another role")
        for root, parts in self.parts.items():
            src = self.sh(root)
            split = self.split and parts[0][2] != root
            turned = parts[0][-1]
            pos = 0
            for j, (start, h, t, tr) in enumerate(sorted(parts)):
                need(start == pos and tr == turned, "overlap or mixed cache layouts")
                pos += h
                dest = t if split else root
                suffix = (f"_L{j}" if split else "") + ("_T" if tr else "")
                if split or j == 0:
                    maps.setdefault(root, []).append((dest, suffix))
                    if tr:
                        self.setshape(dest, (*self.sh(dest)[:-2], src[-1], src[-2]))
                slots[t] = (dest, 0 if split else start, h, tr)
            need(pos == prod(src[:-2]), "incomplete cache partition")
        return maps, slots

    def row_outputs(self):
        # Trace contiguous row blocks through views and output concatenations.
        rows = {r for _, k, v, _ in self.layers for _, r, _ in (k, v)}
        blocks = {r: [(r, 0)] for r in rows}
        for o in self.g.operators:
            t = int(o.outputs[0])
            if t in rows or blocks.keys().isdisjoint(o.inputs):
                continue
            if self.kind(o) == OP.RESHAPE:
                blocks[t] = blocks.get(o.inputs[0], [])
            elif self.kind(o) == OP.CONCATENATION and not o.builtinOptions.fusedActivationFunction:
                dims = self.sh(t)
                if prod(dims[:o.builtinOptions.axis % len(dims)]) != 1:
                    continue
                blocks[t] = []
                base = 0
                for i in o.inputs:
                    blocks[t].extend((r, base+offset) for r, offset in blocks.get(i, []))
                    base += prod(self.sh(i))
        return {r: (int(t), offset) for t in self.g.outputs for r, offset in blocks.get(t, [])}

    def interface(self, sig, maps, slots, outputs):
        before = {int(a.tensorIndex): name(a.name) for a in sig.inputs}
        labels = {int(a.tensorIndex): name(a.name) for a in sig.outputs}
        sources = {i: (before[root], start) for root, parts in self.parts.items()
                   for start, _, i, _ in parts}

        def rename(entries, changes):
            old = {name(a.name) for a in entries}
            result = {}
            for a in entries:
                base = name(a.name)
                for t, suffix in changes.get(a.tensorIndex, [(int(a.tensorIndex), "")]):
                    label = base + suffix
                    need(base and (not suffix or label not in old) and t not in result,
                         f"ambiguous interface name {label}")
                    result[t] = label
            need(len(set(result.values())) == len(result), "duplicate interface name")
            return result

        ins = rename(sig.inputs, maps)
        outs = rename(sig.outputs, {t: [(t, "_row")] for t in self.converted})

        def entries(labels):
            return [S.TensorMapT(name=s.encode(), tensorIndex=t) for t, s in labels.items()]

        sig.inputs, sig.outputs = entries(ins), entries(outs)
        def describe(pair):
            t, row, update = pair
            i, start, h, tr = slots[t]
            dims = self.sh(i)
            out, offset = self.exported.get(update, outputs.get(row, (None, None)))
            source, offset_in = sources[t]
            original = {"source_output": labels[out]} if update in self.exported else {}
            return dict(input=ins[i], shape=dims, position_axis=len(dims)-(1 if tr else 2),
                        source_input=source, source_offset=offset_in, **original,
                        head_offset=start, heads=h, row_output=outs.get(out), row_offset=offset,
                        row_shape=self.sh(row), output_shape=self.sh(out) if out is not None else None,
                        row_input=ins.get(row))

        layers = []
        for mode, k, v, bias in self.layers:
            layer = dict(mode=mode[0], K=describe(k), V=describe(v), bias_input=before.get(bias))
            if mode[0] == "update":
                pos = mode[1]
                layer["position_input"] = ins.get(pos)
                if self.constant(pos):
                    layer["position"] = min(max(self.vec(pos)[2], 0), self.sh(k[0])[2]-1)
                if k[2] in self.exported or v[2] in self.exported:
                    need("position" in layer or layer["position_input"] is not None,
                         "expose the update position to verify host scatter")
            layers.append(layer)
        return layers

    def run(self, sigs):
        graph = self.g
        mats = [o for o in graph.operators if self.kind(o) == OP.BATCH_MATMUL]
        need(mats and len(mats) % 2 == 0, "no paired batch matmuls")
        self.prove([*graph.outputs, *(o.outputs[0] for o in mats)])
        for o in mats[1::2]:
            self.layer(int(o.outputs[0]))
        need(len(self.replace) == len(mats), "overlapping attention")
        if self.updates:
            self.outputs()
        maps, slots = self.partition()
        need(not set(graph.outputs).intersection(self.drop - self.replace.keys()), "extra cache output")
        ops = []
        for o in graph.operators:
            need(len(o.outputs) > 0, "side-effect operator")
            t = o.outputs[0]
            if t in self.replace:
                ops.extend(self.replace[t])
            elif t not in self.drop:
                need(not self.drop.intersection(o.inputs), "another consumer needs the cache")
                ops.append(o)
        graph.operators = ops
        outputs = self.row_outputs()

        def raw(indices):
            return [S.TensorMapT(name=graph.tensors[i].name, tensorIndex=int(i)) for i in indices]

        if sigs:
            manifest = {name(s.signatureKey): self.interface(s, maps, slots, outputs) for s in sigs}
            # Expand in physical input order. Private labels need not be unique.
            graph.inputs = [t for i in graph.inputs for t, _ in maps.get(i, [(int(i), "")])]
            direct = sigs[0]
        else:
            direct = S.SignatureDefT(inputs=raw(graph.inputs), outputs=raw(graph.outputs))
            manifest = {"default": self.interface(direct, maps, slots, outputs)}
            graph.inputs = [a.tensorIndex for a in direct.inputs]
        for entry in direct.inputs + direct.outputs:
            graph.tensors[entry.tensorIndex].name = entry.name
        missing = (set(self.p) | self.inputs) - set(graph.inputs)
        for o in ops:
            need(not missing.intersection(o.inputs), "missing or late dependency")
            missing.difference_update(o.outputs)
        return manifest


def rewrite(model, *, split=True, vt=False, rows=False, only=None, no_dus=False):
    """Commit only complete subgraph matches. Return changed indices and diagnostics."""
    metadata = list(items(model.metadata))
    if any(name(e.name) == KEY for e in metadata):
        return [], ["unchanged (already has kvstep metadata)"]
    refs = {i for g in model.subgraphs for o in g.operators for i in subgraph_references(o)}
    changed, lines = [], []
    manifest = {name(s.signatureKey): [] for s in items(model.signatureDefs)}
    for i, g in enumerate(model.subgraphs):
        if only is not None and i != only:
            continue
        sigs = [s for s in items(model.signatureDefs) if s.subgraphIndex == i]
        tag = ",".join(name(s.signatureKey) for s in sigs) or str(i)
        m = copy.copy(model)
        m.buffers, m.operatorCodes = model.buffers.copy(), model.operatorCodes.copy()
        try:
            need(i not in refs and (sigs or (not manifest and i == 0)), "internal graph")
            graph, copies = copy.deepcopy((g, sigs))
            step = Step(m, graph, split, vt, rows, no_dus)
            info = step.run(copies)
        except (Error, IndexError, AttributeError, TypeError, ValueError, KeyError) as exc:
            adj = any(code(model.operatorCodes[o.opcodeIndex]) == OP.BATCH_MATMUL
                      and getattr(o.builtinOptions, "adjY", False) for o in g.operators)
            detail = "BATCH_MATMUL adjY, " if adj else ""
            lines.append(f"{tag} unchanged ({detail}{exc})")
            continue
        model.buffers, model.operatorCodes = m.buffers, m.operatorCodes
        model.subgraphs[i] = graph
        for a, b in zip(sigs, copies):
            a.inputs, a.outputs = b.inputs, b.outputs
        changed.append(i)
        manifest.update(info)
        lines.extend(f"{tag} rewrote {count} layer(s) with {line}" for line, count in Counter(step.log).items())
    if changed:
        data = json.dumps(dict(version=1, signatures=manifest), separators=(",", ":")).encode()
        index = append_buffer(model, np.frombuffer(data, np.uint8))
        model.metadata = metadata + [S.MetadataT(name=KEY.encode(), buffer=index)]
        lines.insert(0, NOTE)
    return changed, lines


def suggestion(source):
    """Preview the file-wide command, including signatures that share a graph."""
    original = source.model
    _check_sidecars(original)
    # rewrite copies each graph and its buffer list, but updates signature maps in place.
    model = copy.copy(original)
    model.subgraphs = list(original.subgraphs)
    model.signatureDefs = copy.deepcopy(original.signatureDefs)
    changed, _ = rewrite(model, rows=True)
    if not changed:
        return None
    st.compatible(model)
    entry = next(e for e in model.metadata if name(e.name) == KEY)
    layers = json.loads(bytes(model.buffers[entry.buffer].data))["signatures"]
    counts = {key: len(layers[key]) for key, sig in source.signatures.items() if sig.graph in changed}
    # Only whole caches converted by --rows have a source_output in the layout.
    rows = any("source_output" in layer[side] for key in counts for layer in layers[key] for side in ("K", "V"))
    return counts, rows


def register(parser):
    p = parser.commands.add_parser("kvstep", help="keep the key and value caches of a token step in the app", description=NOTE)
    p.add_argument("source")
    p.add_argument("destination")
    p.add_argument("--packed", action="store_true", help="keep one cache input for several layers")
    p.add_argument("--turned-v", action="store_true", help="swap the last two axes of the value caches")
    p.add_argument("--rows", action="store_true", help="return only the new rows where the step returned whole caches")
    p.add_argument("--no-dus", action="store_true", help="refuse attention that reads caches updated with DYNAMIC_UPDATE_SLICE")
    p.add_argument("--inputs", action="extend", nargs="+", default=[],
                   help="also compare these NPZ files, with caches in the original layout")
    p.set_defaults(function=command)


def compare(label, *pairs):
    """Compare (old, new), on the plain kernels and if given also on the fast ones."""
    for a, b in pairs:
        need(a.shape == b.shape and a.dtype == b.dtype and a.size, f"Wrong shape or type for {label}")
    if a.dtype.kind != "f":
        if not all(np.array_equal(a, b) for a, b in pairs):
            raise ComparisonFailed(f"Different answers for {label}")
        return float("inf")
    (db, _), check = two_kernels(*pairs, st.score) if len(pairs) > 1 else (st.score(a, b), None)
    if not db >= 80:
        raise ComparisonFailed(f"Cache comparison failed for {label} at {db:.2f} dB")
    if check and (failure := check.failure(80)):
        raise ComparisonFailed(f"{label}: {failure}")
    return db


def outputs(layers, x, old, new, right):
    expected = old(**x)
    args = {k: x[k] for k in right.inputs if k in x}
    blocks = []
    for layer in layers:
        for kind in "KV":
            s = layer[kind]
            src = x[s["source_input"]]
            n, d = src.shape[-2:]
            start, h = s["source_offset"], s["heads"]
            cache = src.reshape(-1, n, d)[start:start+h]
            key = s["input"]
            if key != s["source_input"]:
                if key not in args:
                    args[key] = np.zeros(s["shape"], src.dtype)
                dst = args[key]
                if s["position_axis"] == dst.ndim-1:
                    dst = dst.swapaxes(-1, -2)
                offset = s["head_offset"]
                dst.reshape(-1, n, d)[offset:offset+h] = cache
            if "source_output" in s:
                pos = layer.get("position")
                if pos is None:
                    pos = int(np.clip(x[layer["position_input"]][2], 0, n-1))
                blocks.append((s, cache, pos))

    actual = new(**args)
    rebuild = {}
    for s, cache, pos in blocks:
        label, key = s["source_output"], s["row_output"]
        if label not in rebuild:
            rebuild[label] = (key, np.empty_like(expected[label]), set())
        row_key, full, used = rebuild[label]
        h, n, d = cache.shape
        rows = actual[key]
        j, rem = divmod(s["row_offset"], d)
        need(not rem and row_key == key and rows.shape == (*full.shape[:-2], 1, d),
             "Invalid row mapping")
        row = rows.reshape(-1, d)[j:j+h]
        yield expected[label].reshape(-1, n, d)[j:j+h, pos], row, key
        dest = full.reshape(-1, n, d)[j:j+h]
        dest[:] = cache
        dest[:, pos] = row
        used.update(range(j, j+h))
    for label, (key, full, used) in rebuild.items():
        need(used == set(range(prod(full.shape[:-2]))), "Incomplete row coverage")
        actual.pop(key)
        actual[label] = full
    need(expected.keys() == actual.keys() and expected, "Missing cache result")
    for k, v in expected.items():
        yield v, actual[k], k


def check_case(layers, x, old, new, right, fast=None):
    kernels = [(old, new), fast] if fast else [(old, new)]
    return min(compare(rows[0][2], *(pair for *pair, _ in rows))
               for rows in zip(*(outputs(layers, x, *k, right) for k in kernels), strict=True))


def verify(source, data, changed, paths=()):
    keys = [k for k, s in source.signatures.items() if s.graph in changed]
    cases = st.load_cases(paths)
    groups = st.matched(source, cases, keys)
    need(keys and {c.path for c in cases} == {c.path for group in groups.values() for c, _ in group},
         "Supply captures for the changed signatures")
    model = st.flatbuffer.convert_bytearray_to_object(data)
    other = SimpleNamespace(data=data, signatures=signatures(model))
    entries = layout(data)["signatures"]
    need(source.signatures.keys() == other.signatures.keys() == entries.keys(),
         "Signature mismatch")
    rng = np.random.default_rng(42)
    for key, left in source.signatures.items():
        if left.graph not in changed:
            continue
        layers = entries[key]
        need(layers, f"Missing layers for {key}")
        right = other.signatures[key]
        old, new = st.reference(source, left, plain=True), st.reference(other, right, plain=True)
        fast = (st.reference(source, left), st.reference(other, right)) if small_weights(source.model) else None
        g = source.model.subgraphs[left.graph]
        worst = float("inf")
        for trial in range(3):
            x = {}
            for label, i in left.inputs.items():
                t = g.tensors[i]
                dtype = st.NUMPY_TYPES.get(t.type)
                need(dtype is not None, f"Unsupported input {label}")
                x[label] = (rng.standard_normal(shape(t), dtype=np.float32).astype(dtype, copy=False)
                            if dtype.kind == "f" else np.zeros(shape(t), dtype))
            for layer in layers:
                n = x[layer["K"]["source_input"]].shape[-2]
                p = (0, n//2, n-1)[trial]
                if layer.get("position_input"):
                    x[layer["position_input"]][2] = p
                bias = layer["bias_input"]
                if bias and x[bias].ndim and x[bias].shape[-1] == n:
                    x[bias].fill(0)
                    x[bias][..., p+1:] = -1e4
            worst = min(worst, check_case(layers, x, old, new, right, fast))
        for case, x in groups[key]:
            worst = min(worst, check_case(layers, x, old, new, right, fast))
        print(f"{key} 3 cache probes, {len(groups[key])} captures, worst {worst:.2f} dB")


def command(a):
    src = Model(a.source)
    _check_sidecars(src.model)
    model = copy.copy(src.model)
    model.subgraphs = list(model.subgraphs)
    model.signatureDefs = copy.deepcopy(model.signatureDefs)
    changed, lines = rewrite(model, split=not a.packed, vt=a.turned_v,
                             rows=a.rows, no_dus=a.no_dus)
    need(changed, "No matching token step (" + ", ".join(lines) + ")")
    st.compatible(model)
    # Retain aligned external weights and inline metadata, as in write_verified.
    header, payloads, end = _header_and_payloads(model, {e.buffer for e in model.metadata})
    blob = bytearray(end)
    blob[:len(header)] = header
    for offset, payload in payloads:
        blob[offset:offset+len(payload)] = memoryview(payload).cast("B")
    archive = src.archive()
    if archive is not None:
        blob.extend(archive)
    data = bytes(blob)
    del blob
    try:
        verify(src, data, changed, getattr(a, "inputs", ()))
    except ComparisonFailed as error:
        print(f"{error}. No file written.", file=sys.stderr)
        return 1
    with staging(a.destination, [a.source]) as path:
        path.write_bytes(data)
        need(path.read_bytes() == data, "Cache file did not verify")
    print(*lines, sep="\n")
    print(f"Wrote {a.destination} ({len(data):,} bytes).")
    return 0

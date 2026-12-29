"""Pack fixed transformer projections and attention into GPU composites."""

from collections import Counter, defaultdict
from copy import copy
from math import prod

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers

from .model import (
    OP, TYPE, Buffers, Error, Model, append_buffer, append_tensor, code, fixed, items, name,
    operation, payload_size, schema, shape, staging, storage, write_verified,
)
from .probe import random_values
from .runtime import CpuRunner, matched, output_metrics
from .transforms import _check_sidecars, _retain_subgraphs, constant


DEFAULT_PARTS = ("qkv", "attention")
QKV_VNORM = "qkv-vnorm"
FLASH = "attention-flash"
LAYERNORM = "layernorm"
PARTS = ("qkv", QKV_VNORM, "attention", FLASH, "glu", LAYERNORM)
# Defaults in the QKV parser before and after V normalization support.
QKV_DEFAULTS = dict(num_heads=16, num_kv_heads=8, head_dim=128, min_timescale=1.0,
                    max_timescale=1000000.0, proportion=1.0, epsilon=float(np.float32(1e-6)))
SWAP_HEADS = (0, 2, 1, 3)
SWAP_LAST = (0, 1, 3, 2)
# Finite FP16 headroom for the kernel's base-2 softmax (bidirectional_sdpa.py of litert-torch).
FLASH_MASK_MIN = -3.0e4


class NoMatch(Exception):
    """The candidate cannot be represented by the delegate."""


def require(condition, reason="unsupported graph structure"):
    if not condition:
        raise NoMatch(reason)


def out(op):
    return int(op.outputs[0])


def plain(op):
    return not getattr(op.builtinOptions, "fusedActivationFunction", 0)


def remap_op(op, index):
    new = copy(op)
    for field in ("inputs", "outputs", "intermediates"):
        values = getattr(op, field)
        if values is not None:
            setattr(new, field, [index(int(i)) if i >= 0 else -1 for i in values])
    return new


def compact(model, graph, number, *, keep_indices=False):
    used = set(items(graph.inputs)) | set(items(graph.outputs))
    entries = [entry for sig in items(model.signatureDefs) if sig.subgraphIndex == number
               for entry in (*items(sig.inputs), *items(sig.outputs))]
    used.update(entry.tensorIndex for entry in entries)
    used.update(i for op in items(graph.operators) for side in (op.inputs, op.outputs, op.intermediates)
                for i in items(side) if i >= 0)
    if keep_indices:
        # An unnamed signature can expose tensor indices as input and output names.
        graph.tensors = [tensor if i in used else schema.TensorT()
                         for i, tensor in enumerate(graph.tensors)]
        return
    indices = {index: new for new, index in enumerate(sorted(used))}
    graph.tensors = [graph.tensors[i] for i in indices]
    graph.inputs = [indices[i] for i in items(graph.inputs)]
    graph.outputs = [indices[i] for i in items(graph.outputs)]
    graph.operators = [remap_op(op, indices.__getitem__) for op in items(graph.operators)]
    for entry in entries:
        entry.tensorIndex = indices[entry.tensorIndex]


class Graph:
    def __init__(self, model, graph, shared):
        self.model, self.graph, self.shared = model, graph, shared
        self.needs_new_gpu_runtime = False
        self.refresh()

    def refresh(self):
        ops = self.graph.operators
        self.positions = {op: i for i, op in enumerate(ops)}
        self.producers = {int(i): op for op in ops for i in items(op.outputs) if i >= 0}
        self.users = defaultdict(set)
        for op in ops:
            for i in (*items(op.inputs), *items(op.intermediates)):
                self.users[int(i)].add(op)
        self.public = set(items(self.graph.outputs)) | set(items(self.graph.inputs))

    def tensor(self, i):
        return self.graph.tensors[i]

    def dims(self, i):
        return shape(self.tensor(i))

    def kind(self, op):
        return code(self.model.operatorCodes[op.opcodeIndex]) if op is not None else None

    def producer(self, tensor, kind=None):
        op = self.producers.get(int(tensor))
        return op if kind is None or self.kind(op) == kind else None

    def const(self, i, dtype, tensor_type):
        if i >= 0 and i not in self.public and i not in self.producers:
            tensor = self.tensor(i)
            if tensor.type == tensor_type and constant(self.model, tensor):
                data = self.model.buffers[tensor.buffer].data
                if len(data) == prod(shape(tensor)) * np.dtype(dtype).itemsize:
                    return np.frombuffer(data, dtype)

    def ints(self, i):
        data = self.const(i, "<i4", TYPE.INT32)
        return tuple(data) if data is not None else ()

    def floats(self, i):
        return self.const(i, "<f4", TYPE.FLOAT32)

    def scalar(self, i):
        data = self.floats(i)
        if data is not None and data.size == 1:
            return float(data[0])

    def binary(self, tensor, kind):
        op = self.producer(tensor, kind)
        require(op is not None and len(op.inputs) == 2 and len(op.outputs) == 1 and plain(op))
        return op

    def float_tensors(self, *indices):
        require(all(i >= 0 and fixed(self.tensor(i)) and self.tensor(i).type == TYPE.FLOAT32
                    and not self.tensor(i).isVariable and all(d > 0 for d in self.dims(i))
                    for i in indices), "expected fixed float32 activations")

    def reshape(self, tensor, dims):
        op = self.producer(tensor, OP.RESHAPE)
        require(op is not None and len(op.outputs) == 1 and len(op.inputs) in (1, 2)
                and self.dims(tensor) == dims)
        target = (self.ints(op.inputs[1]) if len(op.inputs) == 2 else
                  tuple(items(op.builtinOptions.newShape)) if op.builtinOptions else ())
        require(len(target) == len(dims) and target.count(-1) <= 1
                and all(a in (b, -1) for a, b in zip(target, dims))
                and prod(self.dims(op.inputs[0])) == prod(dims))
        return op

    def transpose(self, tensor, permutation):
        op = self.producer(tensor, OP.TRANSPOSE)
        require(op is not None and len(op.outputs) == 1 and len(op.inputs) == 2
                and self.ints(op.inputs[1]) == permutation)
        dims = self.dims(op.inputs[0])
        require(len(dims) == len(permutation) and tuple(dims[i] for i in permutation) == self.dims(tensor))
        return op

    def attributes(self, op, label, n_inputs):
        opts = op.builtinOptions2 if self.kind(op) == OP.STABLEHLO_COMPOSITE else None
        require(opts is not None and name(opts.name) == label and opts.version == 0
                and len(op.inputs) == n_inputs and len(op.outputs) == 1
                and min(*op.inputs, *op.outputs) >= 0 and opts.compositeAttributesFormat == 0
                and 0 <= opts.decompositionSubgraphIndex < len(self.model.subgraphs))
        body = self.model.subgraphs[opts.decompositionSubgraphIndex]
        require(len(items(body.inputs)) == n_inputs and len(items(body.outputs)) == 1)
        try:
            values = flexbuffers.Loads(bytes(opts.compositeAttributes))
        except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as error:
            raise NoMatch("unreadable composite attributes") from error
        require(isinstance(values, dict))
        return values

    def new(self, dims):
        return append_tensor(self.graph, "", TYPE.FLOAT32, dims)

    def parameter(self, graph, values):
        values = tuple(values)
        if values not in self.shared["params"]:
            self.shared["params"][values] = append_buffer(self.model, np.array(values, "<i4"))
        return append_tensor(graph, "", TYPE.INT32, (len(values),), self.shared["params"][values])

    def transpose_node(self, graph, source, target, perm):
        return operation(self.model, OP.TRANSPOSE, [source, self.parameter(graph, perm)], [target])

    def reshape_node(self, graph, source, target):
        dims = shape(graph.tensors[target])
        return operation(self.model, OP.RESHAPE, [source, self.parameter(graph, dims)], [target],
                         schema.ReshapeOptionsT())

    def region(self, ops, outputs):
        require(len(set(ops)) == len(ops) and all(op in self.positions for op in ops))
        ops = set(ops)
        last = max(self.positions[op] for op in ops)
        for op in ops:
            require(not len(items(op.intermediates)) and not any(items(op.mutatingVariableInputs)),
                    "operator has private state")
            for i in items(op.outputs):
                others = self.users[i] - ops
                if i not in outputs:
                    require(i not in self.public and not others, "intermediate is used outside the fusion")
                else:
                    require(all(self.positions[use] > last for use in others),
                            "output is used before the fusion can run")
        return ops, last

    def replace(self, region, nodes):
        ops, last = region
        old = self.graph.operators
        self.graph.operators = [
            op for i, original in enumerate(old)
            for op in (nodes if i == last else () if original in ops else (original,))
        ]
        self.refresh()

    def decomposition(self, label, attrs, inputs, outputs, build):
        body = schema.SubGraphT(name=label.encode(), tensors=[], operators=[])

        def clone(i, argument=False):
            tensor = copy(self.tensor(i))
            tensor.name = None
            if argument:
                tensor.buffer = 0
            body.tensors.append(tensor)
            return len(body.tensors) - 1

        indices = {}
        body.inputs = []
        for i in inputs:
            argument = clone(i, True)
            body.inputs.append(argument)
            indices.setdefault(i, argument)

        def local(i):
            if i not in indices:
                indices[i] = clone(i)
            return indices[i]

        body.outputs = list(build(body, local))
        # Equal fixed bodies can be called from every layer of a signature.
        builder = flatbuffers.Builder(1024)
        builder.Finish(body.Pack(builder))
        identity = bytes(builder.Output())
        bodies = self.shared["bodies"]
        if identity not in bodies:
            bodies[identity] = len(self.model.subgraphs)
            self.model.subgraphs.append(body)
        op = operation(self.model, OP.STABLEHLO_COMPOSITE, inputs, outputs)
        op.builtinOptions2Type = schema.BuiltinOptions2.StableHLOCompositeOptions
        op.builtinOptions2 = schema.StableHLOCompositeOptionsT(
            name=label.encode(), decompositionSubgraphIndex=bodies[identity],
            compositeAttributes=np.frombuffer(flexbuffers.Dumps(attrs), np.uint8),
        )
        return op

    def split(self, body, source, outputs):
        sizes = [shape(body.tensors[i])[-1] for i in outputs]
        node = operation(self.model, OP.SPLIT_V,
                         [source, self.parameter(body, sizes), self.parameter(body, [-1])], outputs,
                         schema.SplitVOptionsT(numSplits=len(outputs)))
        # SPLIT_V requires a scalar axis input.
        body.tensors[node.inputs[2]].shape = []
        body.operators.append(node)

    def projection(self, ops):
        require(all(self.kind(op) == OP.FULLY_CONNECTED and len(op.outputs) == 1
                    and len(op.inputs) in (2, 3) and (len(op.inputs) == 2 or op.inputs[2] == -1)
                    and min(op.inputs[:2]) >= 0 for op in ops), "projection has bias or unsupported operands")
        first = ops[0]
        x = int(first.inputs[0])
        option = first.builtinOptions
        require(all(op.inputs[0] == x for op in ops), "projections have different inputs")
        require(option is not None and option.weightsFormat == 0 and option.quantSpec is None and
                all(plain(op) and op.opcodeIndex == first.opcodeIndex and op.builtinOptions is not None
                    and vars(op.builtinOptions) == vars(option) for op in ops),
                "projection activation, weight format, or options differ")
        self.float_tensors(x, *(out(op) for op in ops))
        dims = self.dims(x)
        require(len(dims) in (2, 3) and (len(dims) == 2 or dims[0] == 1),
                "projection must have one batch")
        weights = [self.tensor(op.inputs[1]) for op in ops]
        kind, columns = weights[0].type, dims[-1]
        require(kind in (TYPE.FLOAT32, TYPE.INT8, TYPE.INT4) and (kind != TYPE.INT4 or columns % 2 == 0),
                "unsupported weight type or int4 row alignment")
        stride = {TYPE.FLOAT32: columns * 4, TYPE.INT8: columns, TYPE.INT4: columns // 2}[kind]
        rows = [self.dims(out(op))[-1] for op in ops]
        for op, w, count in zip(ops, weights, rows):
            require(op.inputs[1] not in self.public and constant(self.model, w) and w.type == kind
                    and w.sparsity is None and fixed(w) and shape(w) == (count, columns)
                    and payload_size(self.model.buffers[w.buffer].data) == count * stride
                    and self.dims(out(op)) == (*dims[:-1], count), "weights cannot be stacked")

        quant = None
        if kind != TYPE.FLOAT32:
            parameters = [w.quantization for w in weights]
            for q, count in zip(parameters, rows):
                require(q is not None and not q.detailsType and q.quantizedDimension == 0
                        and len(items(q.scale)) in (1, count) and len(items(q.zeroPoint)) == len(q.scale)
                        and np.all(np.isfinite(q.scale)) and np.all(np.asarray(q.scale) > 0)
                        and not np.any(q.zeroPoint), "unsupported weight quantization")
            scales = [q.scale for q in parameters]
            if all(len(s) == n for s, n in zip(scales, rows)):
                scale = np.concatenate(scales)
            else:
                require(all(len(s) == 1 and s[0] == scales[0][0] for s in scales),
                        "incompatible weight scales")
                scale = scales[0]
            quant = schema.QuantizationParametersT(scale=scale, zeroPoint=np.zeros(len(scale), np.int64))
        elif any(w.quantization and (len(items(w.quantization.scale)) or w.quantization.detailsType)
                 for w in weights):
            raise NoMatch("float weights carry quantization")

        key = tuple(w.buffer for w in weights)
        buffers = self.shared["weights"]
        if key not in buffers:
            buffers[key] = append_buffer(self.model, np.concatenate([self.model.buffers[i].data for i in key]))
        w = append_tensor(self.graph, "fuse/weights", kind, (sum(rows), columns), buffers[key])
        self.tensor(w).quantization = quant
        y = self.new((*dims[:-1], sum(rows)))
        merged = copy(first)
        merged.inputs, merged.outputs = [x, w, -1], [y]
        return merged, y

    def attention_sites(self, flash=False):
        for second in self.graph.operators:
            if self.kind(second) != OP.BATCH_MATMUL or len(second.inputs) != 2 or len(second.outputs) != 1:
                continue
            probabilities = self.producer(second.inputs[0], OP.RESHAPE) if flash else None
            prob_tensor = probabilities.inputs[0] if probabilities is not None else second.inputs[0]
            soft = self.producer(prob_tensor, OP.SOFTMAX)
            if soft is None or len(soft.inputs) != 1:
                continue
            add = self.producer(soft.inputs[0], OP.ADD)
            if add is None or len(add.inputs) != 2:
                if flash:
                    scores = self.producer(soft.inputs[0], OP.RESHAPE)
                    logits = scores.inputs[0] if scores is not None else soft.inputs[0]
                    first = self.producer(logits, OP.BATCH_MATMUL)
                    if first is not None and len(first.inputs) == 2 and len(first.outputs) == 1:
                        yield first, None, soft, second, 0
                continue
            for side, i in enumerate(add.inputs):
                first = self.producer(i, OP.BATCH_MATMUL)
                if first is not None and len(first.inputs) == 2 and len(first.outputs) == 1:
                    yield first, add, soft, second, side
                    break

    def mask_bounds(self, tensor, memo):
        """Estimate mask values at ADD from known operands, including constant padding."""
        if tensor in memo:
            return memo[tensor]
        data = self.floats(tensor)
        if data is None and self.tensor(tensor).type == TYPE.FLOAT16:
            data = self.const(tensor, "<f2", TYPE.FLOAT16)
        op = self.producer(tensor)
        kind = self.kind(op)
        bounds = None
        if data is not None and data.size:
            bounds = float(np.min(data)), float(np.max(data))
        elif self.tensor(tensor).type == TYPE.BOOL:
            bounds = 0.0, 1.0
        elif kind in (OP.RESHAPE, OP.TRANSPOSE, OP.BROADCAST_TO, OP.CAST, OP.SLICE, OP.STRIDED_SLICE):
            bounds = self.mask_bounds(op.inputs[0], memo)
        elif kind == OP.DEQUANTIZE and self.tensor(op.inputs[0]).type == TYPE.FLOAT16:
            bounds = self.mask_bounds(op.inputs[0], memo)
        elif kind in (OP.CONCATENATION, OP.SELECT, OP.SELECT_V2):
            values = [self.mask_bounds(i, memo) for i in
                      (op.inputs if kind == OP.CONCATENATION else op.inputs[1:])]
            known = [b for b in values if b is not None]
            if known:
                bounds = min(b[0] for b in known), max(b[1] for b in known)
        elif kind in (OP.MUL, OP.ADD, OP.SUB, OP.DIV) and len(op.inputs) == 2 and plain(op):
            a, b = [self.mask_bounds(i, memo) for i in op.inputs]
            if a is not None and b is not None:
                if kind == OP.ADD:
                    bounds = a[0] + b[0], a[1] + b[1]
                elif kind == OP.SUB:
                    bounds = a[0] - b[1], a[1] - b[0]
                elif kind == OP.MUL or not b[0] <= 0 <= b[1]:
                    values = [x * y if kind == OP.MUL else x / y for x in a for y in b]
                    bounds = min(values), max(values)
            elif kind in (OP.MUL, OP.ADD):
                bounds = a if b is None else b
            elif kind == OP.SUB:
                bounds = a if b is None else (-b[1], -b[0])
        memo[tensor] = bounds
        return bounds

    def flash_shape(self, t, h):
        require(t > 1, "flash attention requires more than one query")
        require(0 < h <= 128 and h % 4 == 0,
                "flash attention requires a head size divisible by 4 and at most 128")

    def mask(self, mask, t, s, logits):
        """Prove that the source broadcasts complete query/key tiles in head order."""
        original = mask
        dims = self.dims(mask)
        require(len(dims) <= 4 and all(a in (1, b) for a, b in zip(reversed(dims), reversed(logits))),
                "unsupported mask broadcast")
        # Before undoing any views, check the axes that ADD actually
        # broadcasts. A head axis can have the same size as the query axis.
        require(dims and dims[-1] == s and (prod(dims) == s or dims[-2] == logits[-2]),
                "mask must share key scores across heads or repeat complete query rows")
        chain = []
        while True:
            dims = self.dims(mask)
            tile = prod(dims)
            if dims and dims[-1] == s and tile in (s, t * s):
                # Multiple query rows only fit a folded ADD as a repeated tile,
                # except when there is one query head per group.
                return mask, (1, 1, tile // s, s), chain
            op = self.producer(mask)
            require(op is not None, "mask rows cannot be expressed as a shared additive mask")
            if self.kind(op) == OP.RESHAPE:
                self.reshape(mask, dims)
            else:
                require(self.kind(op) == OP.CONCATENATION and len(op.inputs) > 1 and plain(op)
                        and len(set(op.inputs)) == 1 and op.builtinOptions is not None,
                        "mask expansion is not a repetition")
                before = self.dims(op.inputs[0])
                axis = op.builtinOptions.axis
                require(-len(before) <= axis < len(before) and len(dims) == len(before))
                axis %= len(before)
                require(prod(before[axis:]) % (t * s) == 0
                        and dims == (*before[:axis], before[axis] * len(op.inputs), *before[axis + 1:]),
                        "mask expansion interleaves query rows")
            chain.append(op)
            mask = int(op.inputs[0])
            self.float_tensors(mask)
            require(mask != original)

    def fuse_attention(self, site, flash):
        first, add, soft, second, side = site
        if add is None:
            return self.fuse_unmasked_attention(first, soft, second)
        for bmm in (first, second):
            opts = bmm.builtinOptions
            require(opts is not None and not opts.adjX and opts.adjY and not opts.asymmetricQuantizeInputs,
                    "unsupported matrix product options")
        require(plain(add) and soft.builtinOptions is not None and soft.builtinOptions.beta == 1.0,
                "unsupported attention activation or softmax scale")
        packed, k = map(int, first.inputs)
        v = int(second.inputs[1])
        mask = int(add.inputs[1 - side])
        if flash:
            bounds = self.mask_bounds(mask, self.shared["mask_bounds"].setdefault(self.graph, {}))
            require(bounds is None or bounds[0] >= FLASH_MASK_MIN,
                    "flash additive mask may fall below -3.0e4 after mask scaling. "
                    "To avoid FP16 overflow, try --parts attention")
        require(not any(self.is_composite(self.producer(i), "odml.cache_update") for i in (k, v)),
                "attention reads from a cache update")
        self.float_tensors(packed, k, v, mask, out(first), out(add), out(soft), out(second))
        require(all(len(self.dims(i)) == 4 for i in (packed, k, v)))
        b, heads, length, h = self.dims(packed)
        require(self.dims(k)[:2] == (b, heads) and b == 1 and self.dims(k)[-1] == h)
        s = self.dims(k)[2]
        require(self.dims(v) == (b, heads, h, s) and self.dims(out(second)) == self.dims(packed))
        q_reshape = self.producer(packed, OP.RESHAPE)
        q = packed if q_reshape is None else int(q_reshape.inputs[0])
        self.float_tensors(q)
        require(len(self.dims(q)) == 4)
        bq, n, t, hq = self.dims(q)
        require((bq, hq) == (b, h) and n % heads == 0 and length == (n // heads) * t)
        if flash:
            self.flash_shape(t, h)
        if q_reshape is not None:
            self.reshape(packed, (b, heads, length, h))
        logits = (b, heads, length, s)
        require(all(self.dims(out(op)) == logits for op in (first, add, soft)))
        mask_base, mask_dims, mask_chain = self.mask(mask, t, s, logits)
        folded = out(second)
        names = [first, add, soft, second]
        if q_reshape is not None:
            names.insert(0, q_reshape)
        target = folded
        for use in self.users[folded]:
            if self.kind(use) == OP.RESHAPE and self.dims(out(use)) == (b, n, t, h):
                self.reshape(out(use), (b, n, t, h))
                names.append(use)
                target = out(use)
                break
        if flash and self.dims(target) == (b, n, t, h):
            for use in self.users[target]:
                if self.kind(use) == OP.TRANSPOSE and self.ints(use.inputs[1]) == SWAP_HEADS:
                    self.transpose(out(use), SWAP_HEADS)
                    names.append(use)
                    target = out(use)
                    break
        region = self.region(names, [target])

        # Move a scalar query multiplier into the flash attribute when it can
        # disappear from the caller. Leave any shared multiplier in place.
        scale = 1.0
        q_mul = self.producer(q, OP.MUL) if flash else None
        raw_q = q
        if (q_mul is not None and plain(q_mul) and len(q_mul.inputs) == 2
                and q not in self.public and q not in (k, v, mask_base)):
            for i, operand in enumerate(q_mul.inputs):
                factor = self.const(operand, "<f4", TYPE.FLOAT32)
                other = int(q_mul.inputs[1 - i])
                if (factor is not None and factor.size == 1 and np.isfinite(factor[0])
                        and self.dims(other) == self.dims(q) and self.users[q] <= region[0]):
                    self.float_tensors(other)
                    scale, raw_q = float(factor[0]), other
                    names.insert(0, q_mul)
                    region = self.region(names, [target])
                    break

        adapters = []
        mask_input = mask_base
        if self.dims(mask_base) != mask_dims:
            # Reuse the compact mask across layers rather than materializing an
            # expanded copy for each CPU decomposition.
            cache = self.shared["mask_views"]
            key = (self.graph, mask_base, mask_dims)
            if key not in cache or self.positions[self.producer(cache[key])] >= region[1]:
                cache[key] = self.new(mask_dims)
                adapters.append(self.reshape_node(self.graph, mask_base, cache[key]))
            mask_input = cache[key]

        sizes = [(b, t, n, h), (b, s, heads, h), (b, s, heads, h)]
        perms = [SWAP_HEADS, SWAP_HEADS, (0, 3, 1, 2)]
        boundary = [raw_q, k, v]
        if flash:
            boundary = [self.new(dims) for dims in sizes]
            adapters.extend(self.transpose_node(self.graph, i, j, perm)
                            for i, j, perm in zip((raw_q, k, v), boundary, perms))

        output = target
        after = []
        target_is_btnh = flash and self.kind(names[-1]) == OP.TRANSPOSE
        if flash and not target_is_btnh:
            output = self.new((b, t, n, h))
            swap = target if self.dims(target) == (b, n, t, h) else self.new((b, n, t, h))
            after.append(self.transpose_node(self.graph, output, swap, SWAP_HEADS))
            if swap != target:
                after.append(self.reshape_node(self.graph, swap, target))

        def build(body, local):
            if flash:
                for i, j, perm in zip(boundary, (raw_q, k, v), (SWAP_HEADS, SWAP_HEADS, (0, 2, 3, 1))):
                    body.operators.append(self.transpose_node(body, local(i), local(j), perm))
            for op in names:
                if op is not add or self.dims(mask) == mask_dims and mask == mask_input:
                    body.operators.append(remap_op(op, local))
                    continue
                # Add the same pairs of floats in the original operand order.
                # A head-major view makes the compact mask broadcast over heads.
                unfolded = append_tensor(body, "", TYPE.FLOAT32, (b, n, t, s))
                added = append_tensor(body, "", TYPE.FLOAT32, (b, n, t, s))
                body.operators.append(self.reshape_node(body, local(out(first)), unfolded))
                add_copy = copy(add)
                add_copy.inputs = [unfolded, local(mask_input)]
                if side:
                    add_copy.inputs.reverse()
                add_copy.outputs = [added]
                body.operators.extend((add_copy, self.reshape_node(body, added, local(out(add)))))
            if not flash or target_is_btnh:
                return [local(target)]
            unfolded = local(target)
            if self.dims(target) != (b, n, t, h):
                unfolded = append_tensor(body, "", TYPE.FLOAT32, (b, n, t, h))
                body.operators.append(self.reshape_node(body, local(target), unfolded))
            body.operators.append(self.transpose_node(body, unfolded, local(output), SWAP_HEADS))
            return [local(output)]

        label = "odml.scaled_dot_product_attention" if flash else "odml.sdpa_transposed"
        attrs = {"scale": scale} if flash else {}
        fused = self.decomposition(label, attrs, [*boundary, mask_input], [output], build)
        self.replace(region, [*adapters, fused, *after])
        return mask_chain

    def fuse_unmasked_attention(self, first, soft, second):
        require(soft.builtinOptions is not None and soft.builtinOptions.beta == 1.0,
                "unsupported softmax scale")
        for product in (first, second):
            opts = product.builtinOptions
            require(opts is not None and not opts.adjX and not opts.asymmetricQuantizeInputs,
                    "unsupported matrix product options")
        require(not second.builtinOptions.adjY, "value must be the right, untransposed product operand")
        q, k = map(int, first.inputs)
        p, v = map(int, second.inputs)
        y = out(second)
        nodes = [first, soft, second]
        logits = self.dims(out(soft))
        require(len(logits) == 4, "expected rank-4 attention probabilities")
        b, n, t, s = logits

        def unfold(i):
            dims = self.dims(i)
            require(b == 1 and len(dims) == 3 and dims[0] == n,
                    "rank-3 product must fold a singleton batch into heads")
            op = self.producer(i, OP.RESHAPE)
            require(op is not None, "missing rank-3 attention reshape")
            self.reshape(i, dims)
            source = int(op.inputs[0])
            require(self.dims(source) == (1, *dims), "reshape changes attention layout")
            nodes.append(op)
            return source

        if len(self.dims(q)) == 3:
            q, k, v = [unfold(i) for i in (q, k, v)]
            score_view = self.reshape(soft.inputs[0], logits)
            nodes.append(score_view)
            require(unfold(p) == out(soft) and score_view.inputs[0] == out(first),
                    "incorrect attention score or probability layout")
            restore = next((use for use in self.users[y] if self.kind(use) == OP.RESHAPE
                            and self.dims(out(use)) == (b, *self.dims(y))), None)
            require(restore is not None, "missing output batch reshape")
            self.reshape(out(restore), (b, *self.dims(y)))
            nodes.append(restore)
            y = out(restore)
        else:
            require(p == out(soft) and soft.inputs[0] == out(first),
                    "incorrect attention score or probability layout")
        require(len(self.dims(q)) == 4)
        h = self.dims(q)[-1]
        self.flash_shape(t, h)
        require(self.dims(q) == (b, n, t, h) and self.dims(y) == (b, n, t, h)
                and self.dims(v) == (b, n, s, h)
                and self.dims(out(first)) == self.dims(p) == logits[-len(self.dims(p)):],
                "query, key and value shapes do not describe the same attention")
        k_permutation = SWAP_HEADS
        if not first.builtinOptions.adjY:
            require(self.dims(k) == (b, n, h, s), "key must be transposed over its last two axes")
            key_transpose = self.producer(k, OP.TRANSPOSE)
            if key_transpose is not None and self.ints(key_transpose.inputs[1]) == SWAP_LAST:
                nodes.append(self.transpose(k, SWAP_LAST))
                k = int(key_transpose.inputs[0])
            else:
                k_permutation = (0, 3, 1, 2)
        else:
            require(self.dims(k) == (b, n, s, h), "key dimensions differ from value")

        output = next((use for use in self.users[y] if self.kind(use) == OP.TRANSPOSE
                       and self.ints(use.inputs[1]) == SWAP_HEADS), None)
        require(output is not None, "missing attention output transpose")
        nodes.append(self.transpose(out(output), SWAP_HEADS))

        scale = 1.0
        query_scaled = False
        boundaries, input_views = [], []
        for role, line, perm, dims in (
            ("query", q, SWAP_HEADS, (b, t, n, h)),
            ("key", k, k_permutation, (b, s, n, h)),
            ("value", v, SWAP_HEADS, (b, s, n, h)),
        ):
            inverse = tuple(perm.index(d) for d in range(4))
            while True:
                self.float_tensors(line)
                producer = self.producer(line)
                if role == "query" and self.kind(producer) == OP.MUL:
                    multiply = self.binary(line, OP.MUL)
                    for j, operand in enumerate(multiply.inputs):
                        factor = self.scalar(operand)
                        if factor is not None:
                            other = int(multiply.inputs[1 - j])
                            require(np.isfinite(factor) and 0 < factor <= np.finfo(np.float32).max / np.log2(np.e)
                                    and self.dims(other) == self.dims(line),
                                    "unsupported attention query scale")
                            require(not query_scaled, "multiple attention query scales")
                            query_scaled = True
                            scale, line = factor, other
                            nodes.append(multiply)
                            break
                    else:
                        raise NoMatch("attention query scale must be a scalar float constant")
                elif perm is not None and self.kind(producer) == OP.TRANSPOSE:
                    nodes.append(self.transpose(line, inverse))
                    line = int(producer.inputs[0])
                    perm = None
                else:
                    break
            require(not self.is_composite(self.producer(line), "odml.cache_update"),
                    "attention reads from a cache update")
            if perm is None:
                require(self.dims(line) == dims)
            boundaries.append((line, perm, inverse, dims))

        self.float_tensors(q, k, v, p, y, out(first), out(soft), out(output),
                           *(out(op) for op in nodes))
        region = self.region(nodes, [out(output)])
        inputs = []
        for line, perm, inverse, dims in boundaries:
            if perm is None:
                inputs.append(line)
            else:
                argument = self.new(dims)
                inputs.append(argument)
                input_views.append((line, argument, perm, inverse))

        def build(body, local):
            for line, argument, _, inverse in input_views:
                body.operators.append(self.transpose_node(body, local(argument), local(line), inverse))
            body.operators.extend(remap_op(op, local) for op in sorted(nodes, key=self.positions.__getitem__))
            return [local(out(output))]

        adapters = [self.transpose_node(self.graph, line, argument, perm)
                    for line, argument, perm, _ in input_views]
        fused = self.decomposition("odml.scaled_dot_product_attention", {"scale": scale},
                                   inputs, [out(output)], build)
        self.replace(region, [*adapters, fused])

    def drop_masks(self, candidates):
        # The original expanded mask may still feed a layer that was skipped.
        dead = set()
        for op in sorted(set(candidates), key=self.positions.__getitem__, reverse=True):
            i = out(op)
            if i not in self.public and self.users[i] <= dead:
                dead.add(op)
        if dead:
            self.graph.operators = [op for op in self.graph.operators if op not in dead]
            self.refresh()

    def layernorm_sites(self):
        return (op for op in self.graph.operators if self.kind(op) == OP.RSQRT)

    def last_axis_mean(self, tensor, source):
        op = self.producer(tensor, OP.MEAN)
        require(op is not None and len(op.inputs) == 2 and op.inputs[0] == source
                and len(op.outputs) == 1 and op.builtinOptions is not None)
        dims = self.dims(source)
        axes = self.ints(op.inputs[1])
        require(axes and all(-len(dims) <= a < len(dims) for a in axes), "invalid LayerNorm reduction axes")
        axes = {a % len(dims) for a in axes}
        require(len(dims) - 1 in axes and all(a == len(dims) - 1 or dims[a] == 1 for a in axes),
                "LayerNorm must reduce only the last axis and singleton axes")
        expected = tuple(1 if i in axes else d for i, d in enumerate(dims)
                         if op.builtinOptions.keepDims or i not in axes)
        require(self.dims(tensor) == expected)
        return op

    def norm_user(self, tensor, kind, other):
        candidates = [op for op in self.users[tensor] if self.kind(op) == kind and plain(op)
                      and len(op.inputs) == 2 and set(op.inputs) == {tensor, other}
                      and len(op.outputs) == 1]
        require(len(candidates) == 1)
        return candidates[0]

    def norm_view(self, tensor, dims, nodes):
        if self.dims(tensor) == dims:
            return tensor
        candidates = [op for op in self.users[tensor] if self.kind(op) == OP.RESHAPE
                      and op.inputs[0] == tensor and self.dims(out(op)) == dims]
        require(len(candidates) == 1)
        view = self.reshape(out(candidates[0]), dims)
        nodes.append(view)
        return out(view)

    def norm_affine(self, kind, tensor, nodes):
        if tensor not in self.public and len(self.users[tensor]) == 1:
            op = next(iter(self.users[tensor]))
            if self.kind(op) == kind and plain(op) and len(op.inputs) == 2 and len(op.outputs) == 1:
                other = int(op.inputs[1] if op.inputs[0] == tensor else op.inputs[0])
                data = self.floats(other)
                dims = self.dims(other)
                width = self.dims(tensor)[-1]
                if (data is not None and np.isfinite(data).all() and dims and dims[-1] == width
                        and len(dims) <= len(self.dims(tensor)) and prod(dims) == width
                        and self.dims(out(op)) == self.dims(tensor) and fixed(self.tensor(other))):
                    nodes.append(op)
                    return out(op), other
        return tensor, None

    def fuse_layernorm(self, inverse):
        require(len(inverse.inputs) == 1 and len(inverse.outputs) == 1)
        epsilon_add = self.binary(inverse.inputs[0], OP.ADD)
        epsilons = [(self.scalar(i), int(epsilon_add.inputs[1 - j]))
                    for j, i in enumerate(epsilon_add.inputs) if self.scalar(i) is not None]
        require(len(epsilons) == 1, "LayerNorm needs a constant epsilon inside the square root")
        (epsilon, variance), = epsilons
        require(np.isfinite(epsilon) and epsilon >= 0, "invalid LayerNorm epsilon")
        mean = self.producer(variance, OP.MEAN)
        require(mean is not None and len(mean.inputs) == 2)
        squared = int(mean.inputs[0])
        squared_op = self.producer(squared)
        kind = self.kind(squared_op)
        require(kind in (OP.SQUARE, OP.SQUARED_DIFFERENCE))
        centered = None
        nodes = [self.last_axis_mean(variance, squared), squared_op, epsilon_add, inverse]
        if kind == OP.SQUARE:
            require(len(squared_op.inputs) == 1)
            centered = int(squared_op.inputs[0])
            sub = self.binary(centered, OP.SUB)
            nodes.append(sub)
            x, average_view = map(int, sub.inputs)
        else:
            require(len(squared_op.inputs) == 2 and plain(squared_op))
            x, average_view = map(int, squared_op.inputs)
            if self.dims(x) != self.dims(squared):
                x, average_view = average_view, x

        dims = self.dims(x)
        require(1 <= len(dims) <= 4, "LayerNorm input rank must be between 1 and 4")
        row = (*dims[:-1], 1)
        require(self.dims(average_view) == row and self.dims(squared) == dims)
        average = average_view
        if self.producer(average_view, OP.RESHAPE) is not None:
            view = self.reshape(average_view, row)
            nodes.append(view)
            average = int(view.inputs[0])
        nodes.append(self.last_axis_mean(average, x))
        reciprocal = out(inverse)
        require(self.dims(variance) == self.dims(reciprocal) == self.dims(out(epsilon_add)))
        broadcast = self.norm_view(reciprocal, row, nodes)
        if centered is not None:
            normalized = self.norm_user(broadcast, OP.MUL, centered)
        else:
            # DA3 computes x*r + (0 - mean*r), where r = rsqrt(var + eps).
            product = self.norm_user(reciprocal, OP.MUL, average)
            require(self.dims(average) == self.dims(reciprocal) == self.dims(out(product)))
            negative = [op for op in self.users[out(product)] if self.kind(op) == OP.SUB
                        and len(op.inputs) == 2 and plain(op) and op.inputs[1] == out(product)
                        and self.scalar(op.inputs[0]) == 0.0]
            require(len(negative) == 1 and self.dims(out(negative[0])) == self.dims(reciprocal))
            nodes.extend((product, negative[0]))
            offset = self.norm_view(out(negative[0]), row, nodes)
            linear = self.norm_user(broadcast, OP.MUL, x)
            require(self.dims(out(linear)) == dims)
            nodes.append(linear)
            normalized = self.norm_user(out(linear), OP.ADD, offset)
        nodes.append(normalized)
        require(self.dims(out(normalized)) == dims)
        affine, scale = self.norm_affine(OP.MUL, out(normalized), nodes)
        target, bias = self.norm_affine(OP.ADD, affine, nodes)
        self.float_tensors(x, *(out(op) for op in nodes))

        # A second normalization can reuse the same mean and variance with a
        # different epsilon. Copy the statistics into this CPU decomposition
        # and remove them from the caller once their last user is fused.
        ordered = sorted(nodes, key=self.positions.__getitem__)
        removable = set()
        for op in reversed(ordered):
            i = out(op)
            if i == target or (i not in self.public and self.users[i] <= removable):
                removable.add(op)
        region = self.region(removable, [target])
        inputs, views = [x], {}
        width = dims[-1]
        for param, default in ((scale, 1), (bias, 0)):
            if param is None:
                buffers = self.shared["layernorm_defaults"]
                key = (width, default)
                if key not in buffers:
                    buffers[key] = append_buffer(self.model, np.full(width, default, "<f4"))
                vector = append_tensor(self.graph, "", TYPE.FLOAT32, (width,), buffers[key])
            elif self.dims(param) == (width,):
                vector = param
            else:
                if param not in views:
                    views[param] = append_tensor(self.graph, "", TYPE.FLOAT32, (width,), self.tensor(param).buffer)
                vector = views[param]
            inputs.append(vector)

        def build(body, local):
            for original, vector in views.items():
                body.operators.append(self.reshape_node(body, local(vector), local(original)))
                body.tensors[local(original)].buffer = 0
            body.operators.extend(remap_op(op, local) for op in ordered)
            return [local(target)]

        fused = self.decomposition("odml.group_norm", {"sub_type": 1, "epsilon": epsilon},
                                   inputs, [target], build)
        self.replace(region, [fused])

    def glu_sites(self):
        for multiply in self.graph.operators:
            if self.kind(multiply) != OP.MUL or len(multiply.inputs) != 2 or len(multiply.outputs) != 1:
                continue
            for side, i in enumerate(multiply.inputs):
                activation = self.producer(i)
                up = self.producer(multiply.inputs[1 - side], OP.FULLY_CONNECTED)
                if up is None or activation is None:
                    continue
                kind = self.kind(activation)
                if kind == OP.GELU and len(activation.inputs) == 1:
                    gate = self.producer(activation.inputs[0], OP.FULLY_CONNECTED)
                    if gate is not None:
                        yield gate, up, [activation, multiply], "gelu_tanh"
                        break
                if kind == OP.MUL and len(activation.inputs) == 2:
                    for side2, value in enumerate(activation.inputs):
                        gate = self.producer(value, OP.FULLY_CONNECTED)
                        logistic = self.producer(activation.inputs[1 - side2], OP.LOGISTIC)
                        if gate is not None and logistic is not None and list(logistic.inputs) == [value]:
                            yield gate, up, [logistic, activation, multiply], "silu"
                            break
                    else:
                        continue
                    break

    def fuse_glu(self, site):
        gate, up, nodes, activation = site
        target = out(nodes[-1])
        require(all(plain(op) for op in nodes), "gated unit has a fused activation")
        require(activation != "gelu_tanh" or getattr(nodes[0].builtinOptions, "approximate", False),
                "exact GELU is not supported by the GPU kernel")
        self.float_tensors(out(gate), out(up), *(out(op) for op in nodes))
        dims = self.dims(target)
        require(self.dims(out(gate)) == self.dims(out(up)) == dims and dims[-1] % 4 == 0,
                "gate and up must have equal, four-channel-aligned widths")
        region = self.region([gate, up, *nodes], [target])
        fc, joined = self.projection([gate, up])

        def build(body, local):
            self.split(body, local(joined), [local(out(gate)), local(out(up))])
            body.operators.extend(remap_op(op, local) for op in nodes)
            return [local(target)]

        attrs = {"gate_size": dims[-1]}
        if activation == "gelu_tanh":
            attrs["activation"] = activation
            self.needs_new_gpu_runtime = True
        glu = self.decomposition("odml.swiglu", attrs, [joined], [target], build)
        self.replace(region, [fc, glu])

    def is_composite(self, op, label):
        return (self.kind(op) == OP.STABLEHLO_COMPOSITE and op.builtinOptions2 is not None
                and name(op.builtinOptions2.name) == label)

    def branch(self, end, rotary):
        trans = self.producer(end.inputs[0]) if rotary else end
        if self.kind(trans) not in (OP.TRANSPOSE, OP.RESHAPE) or not len(items(trans.inputs)):
            return None
        norm = self.producer(trans.inputs[0])
        if not self.is_composite(norm, "odml.rms_norm"):
            if rotary:
                return None
            norm = None
        if norm is not None and not len(norm.inputs):
            return None
        view = self.producer(norm.inputs[0] if norm else trans.inputs[0], OP.RESHAPE)
        if view is None or not len(view.inputs):
            return None
        fc = self.producer(view.inputs[0], OP.FULLY_CONNECTED)
        if fc is None or not len(fc.inputs):
            return None
        return fc, view, norm, trans, end if rotary else None

    def qkv_sites(self):
        rotary, values = {}, {}
        for op in self.graph.operators:
            if len(items(op.outputs)) != 1:
                continue
            if self.is_composite(op, "odml.rope") and len(op.inputs) >= 1:
                branch = self.branch(op, True)
                if branch:
                    rotary[out(op)] = branch
            elif self.kind(op) == OP.TRANSPOSE and len(op.inputs) == 2:
                if any(self.is_composite(use, "odml.rope") for use in self.users[out(op)]):
                    continue
                branch = self.branch(op, False)
                if branch and self.ints(op.inputs[1]) in (SWAP_HEADS, (0, 2, 3, 1)):
                    values[out(op)] = branch

        seen = set()
        for first, _, _, second, _ in self.attention_sites():
            source = int(first.inputs[0])
            packed = self.producer(source, OP.RESHAPE)
            q, k, v = (int(packed.inputs[0]) if packed is not None else source,
                       int(first.inputs[1]), int(second.inputs[1]))
            if q != k and q in rotary and k in rotary and v in values:
                key = (frozenset((q, k)), v)
                if key not in seen:
                    seen.add(key)
                    yield rotary[q], rotary[k], values[v]

        # A standalone projection can identify Q by its larger head count.
        # Equal heads use the same math, with separate scales and output slots.
        groups = defaultdict(list)
        for i, branch in rotary.items():
            groups[int(branch[0].inputs[0])].append(i)
        for v, branch in values.items():
            group = groups[int(branch[0].inputs[0])]
            if len(group) != 2 or any(len(self.dims(i)) != 4 for i in [*group, v]):
                continue
            q, k = sorted(group, key=lambda i: self.dims(i)[1], reverse=True)
            if (frozenset(group), v) not in seen and self.dims(q)[1] >= self.dims(k)[1] == self.dims(v)[1]:
                yield rotary[q], rotary[k], branch

    def value_norm(self, norm, source, target, epsilon):
        original = self.model.subgraphs[norm.builtinOptions2.decompositionSubgraphIndex]
        gamma = int(norm.inputs[1])

        def build(body, local):
            # Run the source arithmetic in its original token-major order.
            # Only the standalone composite boundary is head-major.
            values, scale = map(int, original.inputs)
            indices = {scale: local(gamma)}
            for i, original_tensor in enumerate(original.tensors):
                if i == scale:
                    continue
                tensor = copy(original_tensor)
                tensor.name = None
                if tensor.buffer:
                    data = self.model.buffers[tensor.buffer].data
                    if payload_size(data):
                        tensor.buffer = self.shared["norm_constants"].add(data, tensor.buffer)
                indices[i] = len(body.tensors)
                body.tensors.append(tensor)
            body.operators.append(self.transpose_node(body, local(source), indices[values], SWAP_HEADS))
            body.operators.extend(remap_op(op, indices.__getitem__) for op in original.operators)
            body.operators.append(self.transpose_node(body, indices[int(original.outputs[0])],
                                                      local(target), SWAP_HEADS))
            return [local(target)]

        return self.decomposition("odml.rms_norm", {"epsilon": epsilon}, [source, gamma], [target], build)

    def fuse_qkv(self, site, fuse_v_norm):
        q, k, v = site
        q_out, k_out, old_v = out(q[-1]), out(k[-1]), out(v[-2])
        self.float_tensors(q_out, k_out, old_v)
        require(len(self.dims(q_out)) == 4 and len(self.dims(k_out)) == 4)
        b, n, t, h = self.dims(q_out)
        kv = self.dims(k_out)[1]
        require(b == 1 and n % kv == 0 and self.dims(k_out) == (b, kv, t, h)
                and h >= 8 and (h & (h - 1)) == 0,
                "QKV requires one batch and a power-of-two head width of at least eight")
        scales, epsilons, rope_attrs = [], [], []
        for (fc, view, norm, trans, rope), heads in zip(site, (n, kv, kv)):
            require(len(fc.outputs) == 1 and len(view.outputs) == 1)
            self.float_tensors(out(fc), out(view), out(trans))
            dims = (b, t, heads, h)
            self.reshape(out(view), dims)
            require(self.dims(out(fc)) in ((b, t, heads * h), (t, heads * h)))
            if norm is not None:
                attrs = self.attributes(norm, "odml.rms_norm", 2)
                epsilon = attrs.get("epsilon")
                require(set(attrs) == {"epsilon"} and type(epsilon) in (float, int)
                        and np.isfinite(epsilon) and 0 <= epsilon <= np.finfo(np.float32).max,
                        "unsupported RMSNorm epsilon or attributes")
                epsilons.append(float(np.float32(epsilon)))
                gamma = norm.inputs[1]
                require(self.dims(gamma) == (h,) and self.dims(out(norm)) == dims,
                        "RMSNorm scale is not shared across heads")
                self.float_tensors(out(norm), gamma)
                if rope is None:
                    scale = self.const(gamma, "<f4", TYPE.FLOAT32)
                    require(scale is not None and np.all(scale == 1), "V RMSNorm has a nonunit scale")
                else:
                    scales.append(int(gamma))
            if rope is not None:
                if self.kind(trans) == OP.TRANSPOSE:
                    self.transpose(out(trans), SWAP_HEADS)
                else:
                    # Swapping a singleton head or token axis is a reshape.
                    require(heads == 1 or t == 1, "RoPE head transpose cannot be a reshape")
                    self.reshape(out(trans), (b, heads, t, h))
                require(self.dims(out(rope)) == self.dims(out(trans)))
                attrs = self.attributes(rope, "odml.rope", 2)
                require(set(attrs) <= {"min_timescale", "max_timescale", "base", "theta", "rope_theta",
                                       "proportion", "partial_rotary_factor"}, "unsupported RoPE variant")
                maximum = next((attrs[a] for a in ("max_timescale", "base", "rope_theta", "theta")
                                if a in attrs), None)
                minimum = attrs.get("min_timescale", 1.0)
                proportion = attrs.get("proportion", attrs.get("partial_rotary_factor", 1.0))
                require(all(type(a) in (int, float) and np.isfinite(a) and abs(a) <= np.finfo(np.float32).max
                            for a in (minimum, maximum, proportion)), "invalid RoPE timescales or proportion")
                minimum, maximum, proportion = (float(np.float32(a)) for a in (minimum, maximum, proportion))
                require(0 < minimum <= maximum and maximum / minimum <= np.finfo(np.float32).max
                        and 0 <= proportion <= 1 and int(proportion * (h // 2)) % 4 == 0,
                        "RoPE proportion or timescales cannot be represented by the kernel")
                pos = int(rope.inputs[1])
                require(fixed(self.tensor(pos)) and self.tensor(pos).type in (TYPE.INT32, TYPE.FLOAT32)
                        and self.dims(pos) in ((t,), (1, t)), "unsupported RoPE position input")
                rope_attrs.append((pos, minimum, maximum, proportion))
        require(len(set(epsilons)) == 1, "Q/K/V RMSNorm epsilons differ")
        require(rope_attrs[0] == rope_attrs[1], "Q/K RoPE settings or positions differ")
        pos, minimum, maximum, proportion = rope_attrs[0]
        # Older fused kernels rotate the entire head even when they read a
        # partial proportion. Leave those projections in their original form.
        partial_rope = proportion < 1.0
        require(fuse_v_norm or not partial_rope, "partial RoPE requires qkv-vnorm")
        v_trans = v[-2]
        v_perm = self.ints(v_trans.inputs[1])
        require(v_perm in (SWAP_HEADS, (0, 2, 3, 1)))
        self.transpose(old_v, v_perm)
        all_nodes = [op for branch in site for op in branch if op is not None]
        region = self.region(all_nodes, [q_out, k_out, old_v])
        fc, joined = self.projection([q[0], k[0], v[0]])
        value_dims = (b, kv, t, h)
        v_norm = v[2]
        separate_norm = v_norm is not None and not fuse_v_norm
        v_ready = old_v if v_perm == SWAP_HEADS else self.new(value_dims)
        v_out = self.new(value_dims) if separate_norm else v_ready

        def build(body, local):
            self.split(body, local(joined), [local(out(branch[0])) for branch in site])
            for branch in site:
                for op in branch[1:]:
                    if op is None or (op is v_norm and separate_norm):
                        continue
                    if op is v_trans and v_out != old_v:
                        source = out(v[1]) if separate_norm else int(op.inputs[0])
                        body.operators.append(self.transpose_node(body, local(source), local(v_out), SWAP_HEADS))
                    else:
                        body.operators.append(remap_op(op, local))
            return [local(q_out), local(k_out), local(v_out)]

        attrs = dict(num_heads=n, num_kv_heads=kv, head_dim=h, min_timescale=minimum,
                     max_timescale=maximum, proportion=proportion, epsilon=epsilons[0])
        attrs = {key: value for key, value in attrs.items() if value != QKV_DEFAULTS[key]}
        if v_norm is not None and fuse_v_norm:
            attrs["has_v_norm"] = True
        self.needs_new_gpu_runtime = True
        fused = self.decomposition("odml.qkv_norm_rope", attrs, [joined, pos, *scales],
                                   [q_out, k_out, v_out], build)
        after = []
        if separate_norm:
            after.append(self.value_norm(v_norm, v_out, v_ready, epsilons[-1]))
        if v_ready != old_v:
            after.append(self.transpose_node(self.graph, v_ready, old_v, SWAP_LAST))
        self.replace(region, [fc, fused, *after])


def candidate_parts(model, graph):
    """Find patterns that look can suggest trying without rewriting the graph."""
    sites = Graph(model, graph, {})
    if next(sites.qkv_sites(), None) is not None:
        yield "qkv"
    if next(sites.attention_sites(), None) is not None:
        yield "attention"
    elif next(sites.attention_sites(flash=True), None) is not None:
        yield FLASH
    if next(sites.glu_sites(), None) is not None:
        yield "glu"


def _verify_answers(source, output, keys, cases):
    picked = matched(source, cases, keys) if cases else {}
    for key in keys:
        left, right = source.signatures[key], output.signatures[key]
        if not left.outputs or left.outputs.keys() != right.outputs.keys() or left.inputs.keys() != right.inputs.keys():
            raise Error(f"Keep the source because fuse could not verify the inputs and outputs for signature {key}")
        selected = ([(case.path.name, values) for case, values in picked[key]] if cases else
                    [(f"random inputs {seed + 1}", random_values(source, left, seed=seed)) for seed in range(2)])
        if not selected:
            raise Error(f"Supply a matching case with --inputs for signature {key}")
        try:
            before, after = CpuRunner(source, left, reference=True), CpuRunner(output, right, reference=True)
            for case_name, values in selected:
                original, rewritten = before.call(values), after.call(values)
                for label, answer in original.items():
                    db, *_ = output_metrics(answer, rewritten[label])
                    if not db >= 60:
                        raise Error(f"Keep the source because fuse changed output {label!r} of signature {key} "
                                    f"on {case_name} below 60 dB")
        except Error:
            raise
        except (RuntimeError, ValueError) as error:
            action = "Keep the source" if cases else "Supply representative cases with --inputs"
            raise Error(f"{action} because fuse could not compare CPU answers for signature {key} ({error})") from error


def fuse(src, dst, parts=DEFAULT_PARTS, selected=None, *, cases=()):
    if isinstance(parts, str):
        parts = tuple(part.strip() for part in parts.split(","))
    parts = tuple(parts)
    if (not parts or set(parts) - set(PARTS) or len(set(parts)) != len(parts)
            or {"attention", FLASH} <= set(parts)):
        raise Error("Choose distinct parts from " + ", ".join(PARTS) + " with at most one attention form")
    if {"qkv", QKV_VNORM} <= set(parts):
        raise Error("Choose one QKV form from qkv and qkv-vnorm")
    source = Model(src)
    model = source.model
    _check_sidecars(model)
    keys = list(source.signatures if selected is None else dict.fromkeys(selected))
    if not keys or set(keys) - source.signatures.keys():
        raise Error(f"Choose signatures from {', '.join(source.signatures)}")
    chosen = set(keys)
    for sig in source.signatures.values():
        if sig.key not in chosen and any(source.signatures[key].graph == sig.graph for key in keys):
            raise Error("Select all signatures sharing the same entry subgraph")
    shared = {key: {} for key in ("params", "weights", "bodies", "mask_views", "mask_bounds",
                                  "layernorm_defaults")}
    shared["norm_constants"] = Buffers()
    results = {}
    changed_graphs = set()
    needs_new_gpu_runtime = False
    with staging(dst, [src, *(case.path for case in cases)]) as temporary:
        for key in keys:
            number = source.signatures[key].graph
            if number in results:
                continue
            graph = Graph(model, model.subgraphs[number], shared)
            before = len(graph.graph.operators)
            counts = {}
            for part in PARTS:
                if part not in parts:
                    continue
                find, rewrite = {
                    "qkv": (graph.qkv_sites, lambda site: graph.fuse_qkv(site, False)),
                    QKV_VNORM: (graph.qkv_sites, lambda site: graph.fuse_qkv(site, True)),
                    "attention": (graph.attention_sites, lambda site: graph.fuse_attention(site, False)),
                    FLASH: (lambda: graph.attention_sites(flash=True), lambda site: graph.fuse_attention(site, True)),
                    "glu": (graph.glu_sites, graph.fuse_glu),
                    LAYERNORM: (graph.layernorm_sites, graph.fuse_layernorm),
                }[part]
                candidates = list(find())
                matched, reasons, masks = 0, Counter(), []
                for site in candidates:
                    try:
                        masks.extend(rewrite(site) or ())
                        matched += 1
                    except NoMatch as error:
                        reasons[str(error)] += 1
                graph.drop_masks(masks)
                counts[part] = (matched, len(candidates), reasons)
            results[number] = dict(before=before, after=len(graph.graph.operators), parts=counts)
            if any(count for count, _, _ in counts.values()):
                changed_graphs.add(number)
            needs_new_gpu_runtime |= graph.needs_new_gpu_runtime
        roots = sorted({sig.graph for sig in source.signatures.values()})
        place = _retain_subgraphs(model, roots)
        for sig in items(model.signatureDefs):
            sig.subgraphIndex = place[sig.subgraphIndex]
        for number, graph in enumerate(model.subgraphs):
            compact(model, graph, number, keep_indices=number == 0 and not len(items(model.signatureDefs)))
        storage(model, set(range(1, len(model.buffers))))
        output = write_verified(temporary, model, source.archive())
        changed = [key for key in keys if source.signatures[key].graph in changed_graphs]
        if changed:
            _verify_answers(Model(src), output, changed, cases)
    return {"signatures": {key: results[source.signatures[key].graph] for key in keys},
            "before": len(source.data), "after": len(output.data), "checked": changed,
            "needs_new_gpu_runtime": needs_new_gpu_runtime}


def print_result(result):
    for key, row in result["signatures"].items():
        print(f"{key} operations {row['before']} -> {row['after']}")
        for part, (matched, candidates, reasons) in row["parts"].items():
            print(f"  {part} matched {matched} of {candidates}")
            for reason, count in sorted(reasons.items()):
                print(f"    {count} skipped for {reason}")
    if result["needs_new_gpu_runtime"]:
        print("This file needs LiteRT-LM 0.19.0 or later on the GPU. Older versions can give wrong answers without an error.")

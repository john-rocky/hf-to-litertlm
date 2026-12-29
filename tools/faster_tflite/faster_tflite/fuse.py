"""Pack fixed transformer projections and attention into GPU composites."""

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from math import prod
from struct import error as StructError

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers

from .model import (
    OP, TYPE, Buffers, Error, Model, append_buffer, append_tensor, code, fixed, items, name,
    opcode_index, operation, payload_size, schema, shape, staging, storage, write_verified,
)
from .accept import compatible, require_copy, verify
from .runtime import matched as matched_cases
from .stable import half_constants
from .transforms import _check_sidecars, _retain_subgraphs, constant, isolate_signatures, reachable_subgraphs


DEFAULT_PARTS = ("qkv", "attention")
DEFAULT_MAX_KEYS = 2048
KEY_BLOCK = 1024
QKV_VNORM = "qkv-vnorm"
FLASH = "attention-flash"
ATTENTION_BLOCKS = "attention-blocks"
LAYERNORM = "layernorm"
PARTS = ("qkv", QKV_VNORM, "attention", FLASH, ATTENTION_BLOCKS, "glu", LAYERNORM)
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


def blocks(length, step):
    starts = list(range(0, length, step))
    if len(starts) > 1 and length - starts[-1] <= 64:
        starts.pop()
    return [(a, b - a) for a, b in zip(starts, starts[1:] + [length])]


def score_row_limit(batch, heads, keys):
    limit = (1 << 28) // (batch * heads * keys)
    require(limit, "one FP32 score row exceeds 1 GiB")
    return limit


def transposed_key_axis(options):
    if not payload_size(options.compositeAttributes):
        return 2
    if options.compositeAttributesFormat != 0:
        return None
    try:
        attrs = flexbuffers.Loads(bytes(options.compositeAttributes))
    except (ValueError, TypeError, IndexError, KeyError, RuntimeError, StructError):
        return None
    if isinstance(attrs, dict):
        axis = attrs.get("k_ts_idx", 2)
        if type(axis) is int and axis in (2, 3):
            return axis


def long_attentions(source, keys, max_keys=DEFAULT_MAX_KEYS):
    model = source.model
    roots = [source.signatures[key].graph for key in keys]
    layouts = defaultdict(dict)
    for number in reachable_subgraphs(model, roots):
        graph = model.subgraphs[number]
        for op in graph.operators:
            if code(model.operatorCodes[op.opcodeIndex]) != OP.STABLEHLO_COMPOSITE:
                continue
            opts = op.builtinOptions2
            if (not isinstance(opts, schema.StableHLOCompositeOptionsT)
                    or len(items(op.inputs)) < 2 or op.inputs[1] < 0):
                continue
            label = name(opts.name)
            if label == "odml.scaled_dot_product_attention":
                axis = 1
            elif label == "odml.sdpa_transposed":
                axis = transposed_key_axis(opts)
            else:
                continue
            tensor = graph.tensors[op.inputs[1]]
            dims = tuple(items(tensor.shapeSignature)) or shape(tensor)
            length = int(dims[axis]) if len(dims) == 4 and axis is not None else -1
            if length <= 0 or length > max_keys:
                size = "unknown length" if length <= 0 else f"{length} keys"
                layouts[label, axis].setdefault(size, []).append(number)
    return layouts


def _places(size, numbers):
    graphs = list(dict.fromkeys(numbers))
    count = f" at {len(numbers)} places" if len(numbers) > 1 else ""
    return f"{size}{count} in subgraph{'s' if len(graphs) > 1 else ''} {', '.join(map(str, graphs))}"


def print_attention_advice(layouts):
    for (label, axis), sizes in layouts.items():
        layout = f"key axis {axis}" if axis is not None else "unknown key axis"
        sites = "; ".join(_places(size, numbers) for size, numbers in sizes.items())
        print(f"Already fused {label} ({layout}, {sites}). GPU FP16 sums can lose accuracy.")
    if layouts:
        print("Run fuse again on the original file, or compare --backend gpu16 with --backend gpu32.")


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
    blocks = [q.details for i in used if (q := graph.tensors[i].quantization)
              and isinstance(q.details, schema.BlockwiseQuantizationT)]
    used.update(i for block in blocks for i in (block.scales, block.zeroPoints) if i >= 0)
    if keep_indices:
        # An unnamed signature can expose tensor indices as input and output names.
        graph.tensors = [tensor if i in used else schema.TensorT()
                         for i, tensor in enumerate(graph.tensors)]
        return
    indices = {index: new for new, index in enumerate(sorted(used))}
    for block in blocks:
        block.scales = indices[block.scales]
        if block.zeroPoints >= 0:
            block.zeroPoints = indices[block.zeroPoints]
    graph.tensors = [graph.tensors[i] for i in indices]
    graph.inputs = [indices[i] for i in items(graph.inputs)]
    graph.outputs = [indices[i] for i in items(graph.outputs)]
    graph.operators = [remap_op(op, indices.__getitem__) for op in items(graph.operators)]
    for entry in entries:
        entry.tensorIndex = indices[entry.tensorIndex]


@dataclass
class Attention:
    nodes: set
    q: int
    key: int
    value: int
    adj: bool
    target: int
    head_major: bool
    sum_nodes: set
    sums: dict  # Sum output to softmax output, one pair per query block.
    longest: int


class Graph:
    def __init__(self, model, graph, shared, *, max_keys=DEFAULT_MAX_KEYS):
        self.model, self.graph, self.shared = model, graph, shared
        self.max_keys = max_keys
        self.key_skips = Counter()
        self.blocked = Counter()
        self.needs_new_gpu_runtime = False
        self.large_attention = False
        self.mask_memos = [{}]
        self.refresh()
        self.halves = half_constants(model, graph, self.producers)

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
        if i in self.halves:
            data = self.model.buffers[self.tensor(self.halves[i]).buffer].data
            return np.frombuffer(data, "<f2").astype("<f4")
        return self.const(i, "<f4", TYPE.FLOAT32)

    def float_buffer(self, i):
        # A captured constant cannot depend on a DEQUANTIZE in the caller.
        if i not in self.halves:
            return self.tensor(i).buffer
        raw = self.tensor(self.halves[i]).buffer
        buffers = self.shared["decoded"]
        if raw not in buffers:
            buffers[raw] = append_buffer(self.model, self.floats(i))
        return buffers[raw]

    def scalar(self, i):
        if i < 0 or prod(self.dims(i)) != 1:
            return None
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
                and self.ints(op.inputs[1]) == permutation, f"expected transpose {permutation}")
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
        if self.halves:
            defined = set(body.inputs) | {i for op in body.operators for i in op.outputs}
            for i, j in indices.items():
                if i in self.halves and j not in defined:
                    body.tensors[j].buffer = self.float_buffer(i)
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
        weights = [self.tensor(self.halves.get(op.inputs[1], op.inputs[1])) for op in ops]
        kind, columns = weights[0].type, dims[-1]
        strides = {TYPE.FLOAT32: columns * 4, TYPE.FLOAT16: columns * 2, TYPE.INT8: columns, TYPE.INT4: columns // 2}
        require(kind in strides and (kind != TYPE.INT4 or columns % 2 == 0),
                "unsupported weight type or int4 row alignment")
        rows = [self.dims(out(op))[-1] for op in ops]
        for op, w, count in zip(ops, weights, rows):
            require(op.inputs[1] not in self.public and constant(self.model, w) and w.type == kind
                    and (kind != TYPE.FLOAT16 or op.inputs[1] in self.halves)
                    and w.sparsity is None and fixed(w) and shape(w) == (count, columns)
                    and payload_size(self.model.buffers[w.buffer].data) == count * strides[kind]
                    and self.dims(out(op)) == (*dims[:-1], count), "weights cannot be stacked")

        quant = None
        if kind in (TYPE.INT8, TYPE.INT4):
            parameters = [w.quantization for w in weights]
            for q, count in zip(parameters, rows):
                require(q is not None and not q.detailsType and q.quantizedDimension == 0
                        and len(items(q.scale)) in (1, count) and len(items(q.zeroPoint)) == len(q.scale)
                        and np.all(np.isfinite(q.scale)) and np.all(np.asarray(q.scale) > 0)
                        and not np.any(q.zeroPoint), "unsupported weight quantization")
            scales = [q.scale for q in parameters]
            if all(len(s) == 1 and s[0] == scales[0][0] for s in scales):
                scale = scales[0]
            else:
                scale = np.concatenate([np.broadcast_to(s, (n,)) for s, n in zip(scales, rows)])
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
        nodes = []
        if kind == TYPE.FLOAT16:
            raw, w = w, self.new(self.dims(w))
            nodes.append(operation(self.model, OP.DEQUANTIZE, [raw], [w], version=3))
        y = self.new((*dims[:-1], sum(rows)))
        merged = copy(first)
        if kind == TYPE.INT8 and len(quant.scale) > 1 and self.model.operatorCodes[first.opcodeIndex].version < 12:
            merged.opcodeIndex = opcode_index(self.model, OP.FULLY_CONNECTED, 12)
        merged.inputs, merged.outputs = [x, w, -1], [y]
        return [*nodes, merged], y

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
                # Only flash has a scale attribute for a post-product multiplier.
                mul = self.producer(i, OP.MUL) if flash else None
                if mul and len(mul.inputs) == 2:
                    first = (self.producer(mul.inputs[0], OP.BATCH_MATMUL) or
                             self.producer(mul.inputs[1], OP.BATCH_MATMUL))
                if first is not None and len(first.inputs) == 2 and len(first.outputs) == 1:
                    yield first, add, soft, second, side
                    break

    def attention_groups(self, flash=False):
        # Never submit individual rank-4 blocks to the single-product matcher.
        for site in self.attention_sites(flash):
            if site[1] is not None or self.producer(site[2].inputs[0], OP.RESHAPE):
                yield site
        yield from self.unmasked_groups()

    def unmasked_groups(self):
        groups = defaultdict(list)
        for soft in self.graph.operators:
            if self.kind(soft) != OP.SOFTMAX or len(soft.inputs) != 1:
                continue
            first = self.producer(soft.inputs[0], OP.BATCH_MATMUL)
            if first is None or len(first.inputs) != 2:
                continue
            q = first.inputs[0]
            cut = self.producer(q, OP.SLICE)
            groups[cut.inputs[0] if cut and len(cut.inputs) else soft].append((first, soft))
        yield from groups.values()

    def interval(self, i, axis, nodes):
        """Resolve a complete tensor or a static slice on just one axis."""
        cut = self.producer(i, OP.SLICE)
        if cut is None:
            return i, 0
        require(len(cut.inputs) == 3 and len(cut.outputs) == 1, "invalid slice")
        source = cut.inputs[0]
        begin, size = map(self.ints, cut.inputs[1:])
        dims = self.dims(source)
        require(len(dims) == len(size) == len(begin) == 4, "expected constant rank-4 slice bounds")
        widths = tuple(d - int(x) if n == -1 else int(n) for d, x, n in zip(dims, begin, size))
        require(widths == self.dims(i) and all(
            0 <= x < x + n <= d if a == axis else x == 0 and n == d
            for a, (x, n, d) in enumerate(zip(map(int, begin), widths, dims))),
            "slice changes another axis or exceeds its bounds")
        nodes.add(cut)
        return source, int(begin[axis])

    def attention_product(self, op, nodes, *, scores=False):
        opts = op.builtinOptions
        require(len(op.inputs) == 2 and min(op.inputs) >= 0 and len(op.outputs) == 1 and opts is not None
                and not opts.adjX and (scores or not opts.adjY) and not opts.asymmetricQuantizeInputs,
                "unsupported attention matrix product")
        self.float_tensors(*op.inputs, out(op))
        nodes.add(op)
        return op.inputs

    def only_user(self, i):
        require(len(self.users[i]) == 1, "missing or shared attention intermediate")
        return next(iter(self.users[i]))

    def weighted_sum(self, p, dims, s, nodes):
        b, n, length, _ = dims
        parts = []
        for use in self.users[p]:
            if self.kind(use) == OP.SLICE and len(use.outputs) == 1:
                prob = out(use)
                base, start = self.interval(prob, 3, nodes)
                require(base == p)
                use = self.only_user(prob)
            else:
                prob, start = p, 0
            require(self.kind(use) == OP.BATCH_MATMUL, "expected probability times value")
            lhs, rhs = self.attention_product(use, nodes)
            require(len(self.dims(rhs)) == 4, "expected rank-4 V")
            h = self.dims(rhs)[-1]
            dims = (b, n, length, h)
            require(lhs == prob and self.dims(out(use)) == dims, "wrong probability product layout")
            v, offset = self.interval(rhs, 2, nodes)
            width = self.dims(prob)[-1]
            require(offset == start and self.dims(rhs) == (b, n, width, h)
                    and self.dims(v) == (b, n, s, h), "probability and value slices differ")
            parts.append((start, width, v, out(use)))

        require(len({part[2] for part in parts}) == 1, "missing or inconsistent values")
        end = 0
        terms = set()
        for start, width, v, term in sorted(parts):
            require(start == end, "overlap or gap in key blocks")
            end += width
            terms.add(term)
        require(end == s, "incomplete key coverage")
        # Accept any binary addition tree, but count each partial product once.
        while len(terms) > 1:
            add = min(map(self.only_user, terms), key=self.positions.__getitem__)
            require(self.kind(add) == OP.ADD and len(add.outputs) == 1 and plain(add)
                    and len(add.inputs) == len(set(add.inputs)) == 2 and set(add.inputs) <= terms
                    and self.dims(out(add)) == dims, "incomplete or nonlinear key sum")
            terms.difference_update(add.inputs)
            terms.add(out(add))
            nodes.add(add)
        return v, terms.pop(), max(part[1] for part in parts)

    def restore_mean(self, v, y, nodes):
        sub = self.producer(v, OP.SUB)
        if sub is not None:
            dims = self.dims(y)
            b, n, _, h = dims
            raw, mean = self.binary(v, OP.SUB).inputs
            avg = self.producer(mean, OP.MEAN)
            require(avg is not None and len(avg.inputs) == 2 and len(avg.outputs) == 1
                    and avg.inputs[0] == raw and self.ints(avg.inputs[1]) in ((2,), (-2,))
                    and getattr(avg.builtinOptions, "keepDims", False)
                    and self.dims(raw) == self.dims(v) and self.dims(mean) == (b, n, 1, h),
                    "expected mean of V over keys")
            restore = self.only_user(y)
            require(self.kind(restore) == OP.ADD and len(restore.outputs) == 1 and plain(restore)
                    and len(restore.inputs) == 2 and set(restore.inputs) == {y, mean}
                    and self.dims(out(restore)) == dims, "V mean not restored")
            nodes.update((avg, sub, restore))
            y = out(restore)
        return y

    def match_blocks(self, group):
        nodes, rows = set(), []
        sum_nodes, sums = set(), {}
        longest = 0
        for first, soft in group:
            block, key = self.attention_product(first, nodes, scores=True)
            require(len(soft.outputs) == 1 and getattr(soft.builtinOptions, "beta", None) == 1.,
                    "unsupported softmax scale")
            nodes.add(soft)
            q, start = self.interval(block, 2, nodes)
            dims = self.dims(block)
            require(len(dims) == len(self.dims(key)) == 4, "expected rank-4 Q and K")
            b, n, length, h = dims
            adj = first.builtinOptions.adjY
            s = self.dims(key)[2 if adj else 3]
            require(self.dims(key) == ((b, n, s, h) if adj else (b, n, h, s))
                    and self.dims(out(first)) == self.dims(out(soft)) == (b, n, length, s),
                    "Q, K and score dimensions disagree")
            value, total, width = self.weighted_sum(out(soft), dims, s, sum_nodes)
            sums[total] = out(soft)
            y = self.restore_mean(value, total, nodes)
            longest = max(longest, width)
            rows.append((start, length, y, q, key, value, adj))
        require(len({r[3:] for r in rows}) == 1, "blocks use different Q, K or V")
        rows.sort()
        t = sum(r[1] for r in rows)
        require(self.dims(q) == (b, n, t, h), "incomplete query coverage")
        h = self.dims(value)[-1]
        outputs = []
        end = 0
        for start, length, y, *_ in rows:
            require(start == end, "overlap or gap in query blocks")
            end += length
            outputs.append(y)

        def swapped(i):
            trans = self.only_user(i)
            require(self.kind(trans) == OP.TRANSPOSE and len(trans.outputs) == 1,
                    "missing attention output transpose")
            nodes.add(self.transpose(out(trans), SWAP_HEADS))
            return out(trans)

        # Exporters may transpose each row block, or transpose the joined result.
        head_major = (len(outputs) > 1 and self.kind(self.only_user(outputs[0])) == OP.CONCATENATION
                      or len(outputs) == 1 and outputs[0] in self.public)
        if not head_major:
            outputs = list(map(swapped, outputs))
        target = outputs[0]
        if len(outputs) > 1:
            join = self.only_user(target)
            axis = 2 if head_major else 1
            require(self.kind(join) == OP.CONCATENATION and len(join.outputs) == 1 and plain(join)
                    and getattr(join.builtinOptions, "axis", None) in (axis, axis - 4)
                    and list(join.inputs) == outputs
                    and self.dims(out(join)) == ((b, n, t, h) if head_major else (b, t, n, h)),
                    "expected complete query concatenation in order")
            nodes.add(join)
            target = out(join)
            if head_major and target not in self.public:
                target, head_major = swapped(target), False

        # A slice shared by Q and V must stay in the graph.
        return Attention(nodes | sum_nodes, q, key, value, adj, target, head_major, sum_nodes - nodes, sums, longest)

    def fuse_blocks(self, group, flash):
        a = self.match_blocks(group)
        require(self.dims(a.value)[-1] == self.dims(a.q)[-1], "fused Q and V head sizes differ")
        centered = self.producer(a.value, OP.SUB)
        v = centered.inputs[0] if centered else a.value
        uncut = not any(self.kind(op) == OP.SLICE for op in a.nodes)
        self.emit_sdpa(a.nodes, a.q, a.key, v, a.adj, a.target, centered=bool(centered), head_major=a.head_major,
                       flash_query=flash and uncut and not centered)

    def block_plan(self, group):
        a = self.match_blocks(group)
        require(a.longest > self.max_keys,
                f"the file sums at most {a.longest} keys at a time (--max-keys {self.max_keys})")
        s = self.dims(a.value)[2]
        keys = blocks(s, KEY_BLOCK)
        require(max(width for _, width in keys) < a.longest,
                "blocking would not shorten the longest sum")
        self.float_tensors(a.q, a.key, a.value, *(out(op) for op in a.nodes))
        centered = self.producer(a.value, OP.SUB)
        if centered:
            a.nodes.remove(centered)
            a.nodes.remove(self.producer(centered.inputs[1]))
        require(all(self.producer(i) not in a.nodes for i in (a.q, a.key, a.value)),
                "attention inputs overlap intermediates")
        self.region(a.nodes, [a.target])
        return a, keys

    def reblock(self, group):
        a, keys = self.block_plan(group)
        ops = []

        def emit(kind, inputs, dims, opts=None, dst=None):
            y = self.new(dims) if dst is None else dst
            ops.append(operation(self.model, kind, inputs, [y], opts))
            return y

        def cut(i, axis, start, length):
            dims = list(self.dims(i))
            begin = [0] * 4
            begin[axis], dims[axis] = start, length
            return emit(OP.SLICE, [i, self.parameter(self.graph, begin), self.parameter(self.graph, dims)], dims)

        # Replace each sum in place. All query blocks share the V slices.
        parts = []
        for op in self.graph.operators:
            if op not in a.sum_nodes:
                ops.append(op)
                continue
            target = out(op)
            if target not in a.sums:
                continue
            if not parts:
                parts = [(start, width, cut(a.value, 2, start, width)) for start, width in keys]
            p = a.sums[target]
            dims = self.dims(target)
            total = None
            for offset, width, v in parts:
                prob = cut(p, 3, offset, width)
                term = emit(OP.BATCH_MATMUL, [prob, v], dims, schema.BatchMatMulOptionsT())
                dst = target if offset == keys[-1][0] else None
                total = term if total is None else emit(OP.ADD, [total, term], dims, schema.AddOptionsT(), dst)
        self.graph.operators = ops
        self.refresh()
        self.blocked[self.dims(a.value)[2]] += 1
        self.large_attention = True

    def emit_sdpa(self, nodes, q, key, v, adj, target, *, centered=False, head_major=False, flash_query=False):
        b, n, t, h = self.dims(q)
        s = self.dims(v)[2]
        self.float_tensors(q, key, v)
        self.flash_shape(t, h)
        limit = score_row_limit(b, n, s)
        step = t if t < limit else min(1024, limit)
        key_perm = SWAP_HEADS if adj else (0, 2, 3, 1)
        kt = self.producer(key, OP.TRANSPOSE)
        if not adj and kt and len(kt.inputs) == 2 and self.ints(kt.inputs[1]) == SWAP_LAST:
            nodes.add(self.transpose(key, SWAP_LAST))
            key, key_perm = kt.inputs[0], SWAP_HEADS
        inputs, scales = [], []
        for role, i, perm in (("Q", q, SWAP_HEADS), ("K", key, key_perm), ("V", v, SWAP_HEADS)):
            # Keep contracting factors outside, except for the existing
            # explicit flash query convention. Replay moved factors in the body.
            for before in (True, False):
                mul = self.producer(i, OP.MUL)
                if role != "V" and mul and len(mul.inputs) == 2 and plain(mul):
                    for side, operand in enumerate(mul.inputs):
                        scale = self.scalar(operand)
                        if scale is None:
                            continue
                        raw = mul.inputs[1 - side]
                        self.float_tensors(raw, operand)
                        require(np.isfinite(scale) and self.dims(raw) == self.dims(i), "invalid Q/K scale")
                        if abs(scale) > 1 or (flash_query and role == "Q" and scale > 0):
                            scales.append((len(inputs), scale, operand))
                            nodes.add(mul)
                            i = raw
                        break
                    else:
                        if flash_query and role == "Q":
                            require(all(self.floats(j) is None for j in mul.inputs),
                                    "attention query scale must be scalar")
                if before and self.producer(i, OP.TRANSPOSE):
                    trans = self.transpose(i, perm)
                    nodes.add(trans)
                    i, perm = trans.inputs[0], None
                else:
                    break
            require(not self.is_composite(self.producer(i), "odml.cache_update"), "attention reads from cache")
            inputs.append((i, perm))

        scale = prod((x for _, x, _ in scales), start=1.)
        require(abs(scale) <= np.finfo(np.float32).max / np.log2(np.e), "combined scale overflows")
        self.float_tensors(*(i for i, _ in inputs), *(out(op) for op in nodes))
        require(any(not constant(self.model, self.tensor(i)) for i, _ in inputs), "all Q/K/V are constant")
        require(all(self.producer(i) not in nodes for i, _ in inputs), "attention inputs overlap intermediates")
        region = self.region(nodes, [target])
        adapters, args = [], []
        for i, perm in inputs:
            if perm:
                inverse = tuple(perm.index(a) for a in range(4))
                dst = self.new(tuple(self.dims(i)[a] for a in inverse))
                adapters.append(self.transpose_node(self.graph, i, dst, inverse))
                i = dst
            args.append(i)
        if centered:
            mean, diff = self.new((b, 1, n, h)), self.new((b, s, n, h))
            adapters.extend([
                operation(self.model, OP.MEAN, [args[2], self.parameter(self.graph, [1])], [mean],
                          schema.ReducerOptionsT(keepDims=True)),
                operation(self.model, OP.SUB, [args[2], mean], [diff], schema.SubOptionsT())])
            args[2] = diff
        output = self.new((b, t, n, h)) if head_major else target
        result = self.new((b, t, n, h)) if centered else output

        def build(body, local):
            def emit(kind, operands, dims, opts=None):
                dst = append_tensor(body, "", TYPE.FLOAT32, dims)
                body.operators.append(operation(self.model, kind, operands, [dst], opts))
                return dst

            def transpose(i, perm):
                dims = shape(body.tensors[i])
                return emit(OP.TRANSPOSE, [i, self.parameter(body, perm)], [dims[a] for a in perm])

            lines = list(body.inputs)
            for index, _, operand in reversed(scales):
                lines[index] = emit(OP.MUL, [lines[index], local(operand)], self.dims(args[index]),
                                    schema.MulOptionsT())
            query, key, val = map(transpose, lines, (SWAP_HEADS, (0, 2, 3, 1), SWAP_HEADS))
            parts = []
            for start in range(0, t, step):
                width = min(step, t - start)
                dims = (b, n, width, h)
                piece = query
                if width < t:
                    piece = emit(OP.SLICE, [query, self.parameter(body, [0, 0, start, 0]),
                                            self.parameter(body, dims)], dims)
                scores = (b, n, width, s)
                logits = emit(OP.BATCH_MATMUL, [piece, key], scores, schema.BatchMatMulOptionsT())
                p = emit(OP.SOFTMAX, [logits], scores, schema.SoftmaxOptionsT(beta=1.))
                y = emit(OP.BATCH_MATMUL, [p, val], dims, schema.BatchMatMulOptionsT())
                parts.append(transpose(y, SWAP_HEADS))
            return parts if len(parts) == 1 else [emit(OP.CONCATENATION, parts, (b, t, n, h),
                                                       schema.ConcatenationOptionsT(axis=1))]

        fused = self.decomposition("odml.scaled_dot_product_attention", {"scale": scale}, args, [result], build)
        adapters.append(fused)
        if centered:
            adapters.append(operation(self.model, OP.ADD, [result, mean], [output], schema.AddOptionsT()))
        if head_major:
            adapters.append(self.transpose_node(self.graph, output, target, SWAP_HEADS))
        self.replace(region, adapters)
        self.large_attention |= step < t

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
        elif kind in (OP.RESHAPE, OP.EXPAND_DIMS, OP.SQUEEZE, OP.TRANSPOSE, OP.BROADCAST_TO,
                      OP.CAST, OP.SLICE, OP.STRIDED_SLICE):
            bounds = self.mask_bounds(op.inputs[0], memo)
        elif kind == OP.DEQUANTIZE and self.tensor(op.inputs[0]).type == TYPE.FLOAT16:
            bounds = self.mask_bounds(op.inputs[0], memo)
        elif kind in (OP.CONCATENATION, OP.SELECT, OP.SELECT_V2):
            values = [self.mask_bounds(i, memo) for i in
                      (op.inputs if kind == OP.CONCATENATION else op.inputs[1:])]
            known = [b for b in values if b is not None]
            if known:
                bounds = min(b[0] for b in known), max(b[1] for b in known)
        elif kind in (OP.MINIMUM, OP.MAXIMUM):
            pick = min if kind == OP.MINIMUM else max
            known = [b for b in (self.mask_bounds(i, memo) for i in op.inputs) if b is not None]
            if known:
                bounds = tuple(map(pick, zip(*known)))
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
            elif kind == OP.ADD:
                bounds = a if b is None else b
            elif kind == OP.MUL and (known := a or b):  # by a zero or one of the app
                bounds = min(0., known[0]), max(0., known[1])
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

    def attention_length(self, site):
        # SOFTMAX sees all keys before the probability times V products
        # are split. Its last axis also covers masked and rank-3 products.
        softmaxes = (soft for _, soft in site) if isinstance(site, list) else (site[2],)
        length = 0
        for soft in softmaxes:
            dims = self.dims(soft.inputs[0])
            require(dims, "missing attention score dimensions")
            length = max(length, dims[-1])
        return length

    def fuse_attention(self, site, flash):
        length = self.attention_length(site)
        if length > self.max_keys:
            reason = (f"{length} keys exceed --max-keys {self.max_keys}. "
                      "GPU FP16 accumulation can lose accuracy with broad attention weights.")
            self.key_skips[length, reason] += 1
            raise NoMatch(reason)
        if isinstance(site, list):
            return self.fuse_blocks(site, flash)
        first, add, soft, second, side = site
        if add is None:
            return self.fuse_rank3_attention(first, soft, second)
        for bmm in (first, second):
            opts = bmm.builtinOptions
            require(opts is not None and not opts.adjX and not opts.asymmetricQuantizeInputs,
                    "unsupported matrix product options")
        require(plain(add) and soft.builtinOptions is not None and soft.builtinOptions.beta == 1.0,
                "unsupported attention activation or softmax scale")
        packed, k = map(int, first.inputs)
        v = int(second.inputs[1])
        mask = int(add.inputs[1 - side])
        if flash:
            for memo in self.mask_memos:
                bounds = self.mask_bounds(mask, memo)
                require(bounds is None or FLASH_MASK_MIN <= bounds[0] <= bounds[1] <= -FLASH_MASK_MIN,
                        "flash additive mask may fall below -3.0e4 after mask scaling or exceed 3.0e4. "
                        "To avoid FP16 overflow, try --parts attention")
        require(not any(self.is_composite(self.producer(i), "odml.cache_update") for i in (k, v)),
                "attention reads from a cache update")
        self.float_tensors(packed, k, v, mask, out(first), out(add), out(soft), out(second))
        require(all(len(self.dims(i)) == 4 for i in (packed, k, v)))
        b, heads, length, h = self.dims(packed)
        # Exports put K and V into the products as (heads, entries, width) or with the last two axes swapped.
        s = self.dims(k)[2 if first.builtinOptions.adjY else 3]
        entries_last = [not first.builtinOptions.adjY, second.builtinOptions.adjY]
        require(b == 1 and all(self.dims(i) == ((b, heads, h, s) if last else (b, heads, s, h))
                               for i, last in zip((k, v), entries_last))
                and self.dims(out(second)) == self.dims(packed))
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
        scale = 1.0
        scores = int(add.inputs[side])
        if scores != out(first):
            mul = self.binary(scores, OP.MUL)
            factor = mul.inputs[int(mul.inputs[0] == out(first))]
            self.float_tensors(scores, factor)
            scale = self.scalar(factor)
            require(scale is not None and np.isfinite(scale) and self.dims(scores) == logits,
                    "expected a finite scalar attention score multiplier")
            names.insert(1, mul)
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
        q_mul = self.producer(q, OP.MUL) if flash else None
        raw_q = q
        if (q_mul is not None and plain(q_mul) and len(q_mul.inputs) == 2
                and q not in self.public and q not in (k, v, mask_base)):
            for i, operand in enumerate(q_mul.inputs):
                factor = self.scalar(operand)
                other = int(q_mul.inputs[1 - i])
                if (factor is not None and np.isfinite(factor)
                        and self.dims(other) == self.dims(q) and self.users[q] <= region[0]):
                    self.float_tensors(other)
                    scale, raw_q = scale * factor, other
                    names.insert(0, q_mul)
                    region = self.region(names, [target])
                    break

        require(abs(scale) <= np.finfo(np.float32).max / np.log2(np.e), "combined scale overflows")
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
        perms = [SWAP_HEADS, *((0, 3, 1, 2) if last else SWAP_HEADS for last in entries_last)]
        boundary = [raw_q, k, v]
        if flash:
            for at, (i, dims, perm) in enumerate(zip((raw_q, k, v), sizes, perms)):
                boundary[at] = self.new(dims)
                adapters.append(self.transpose_node(self.graph, i, boundary[at], perm))
        else:
            for at, (op, i, dims) in enumerate(((first, k, (b, heads, s, h)), (second, v, (b, heads, h, s))), 1):
                if op.builtinOptions.adjY:
                    continue
                boundary[at] = self.new(dims)
                adapters.append(self.transpose_node(self.graph, i, boundary[at], SWAP_LAST))
                product = copy(op)
                product.inputs = [op.inputs[0], boundary[at]]
                product.builtinOptions = copy(op.builtinOptions)
                product.builtinOptions.adjY = True
                names[names.index(op)] = product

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
                for i, j, perm in zip(boundary, (raw_q, k, v), perms):
                    inverse = tuple(perm.index(a) for a in range(4))
                    body.operators.append(self.transpose_node(body, local(i), local(j), inverse))
            for op in names:
                if op is not add or self.dims(mask) == mask_dims and mask == mask_input:
                    body.operators.append(remap_op(op, local))
                    continue
                # Add the same pairs of floats in the original operand order.
                # A head-major view makes the compact mask broadcast over heads.
                unfolded = append_tensor(body, "", TYPE.FLOAT32, (b, n, t, s))
                added = append_tensor(body, "", TYPE.FLOAT32, (b, n, t, s))
                body.operators.append(self.reshape_node(body, local(scores), unfolded))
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

    def fuse_rank3_attention(self, first, soft, second):
        require(len(soft.outputs) == 1 and getattr(soft.builtinOptions, "beta", None) == 1.,
                "unsupported softmax scale")
        nodes = {soft}
        q, k = self.attention_product(first, nodes, scores=True)
        p, v = self.attention_product(second, nodes)
        logits = self.dims(out(soft))
        require(len(logits) == 4 and logits[0] == 1, "expected singleton batch for rank-3 attention")
        _, n, t, s = logits

        def unfold(i):
            dims = self.dims(i)
            require(len(dims) == 3 and dims[0] == n, "rank-3 product must preserve heads")
            view = self.reshape(i, dims)
            source = view.inputs[0]
            require(self.dims(source) == (1, *dims), "reshape changes attention layout")
            nodes.add(view)
            return source

        q, k, v = map(unfold, (q, k, v))
        scores = self.reshape(soft.inputs[0], logits)
        nodes.add(scores)
        require(unfold(p) == out(soft) and scores.inputs[0] == out(first)
                and self.dims(out(first)) == logits[1:], "incorrect score layout")
        h = self.dims(q)[-1]
        adj = first.builtinOptions.adjY
        require(self.dims(q) == (1, n, t, h) and self.dims(out(second)) == (n, t, h)
                and self.dims(v) == (1, n, s, h)
                and self.dims(k) == ((1, n, s, h) if adj else (1, n, h, s)),
                "incompatible query, key or value dimensions")
        restore = self.only_user(out(second))
        require(len(restore.outputs) == 1)
        nodes.add(self.reshape(out(restore), (1, n, t, h)))
        trans = self.only_user(out(restore))
        require(len(trans.outputs) == 1)
        nodes.add(self.transpose(out(trans), SWAP_HEADS))
        self.emit_sdpa(nodes, q, k, v, adj, out(trans), flash_query=True)

    def lora_sites(self):
        def linear(i):
            op = self.producer(i)
            if self.kind(op) in (OP.FULLY_CONNECTED, OP.BATCH_MATMUL) and len(op.inputs) >= 2:
                return op

        for add in self.graph.operators:
            if self.kind(add) != OP.ADD or len(add.inputs) != 2 or add.inputs[0] == add.inputs[1]:
                continue
            for side, i in enumerate(add.inputs):
                up = linear(i)
                mul = self.producer(up.inputs[0], OP.MUL) if up else None
                if not mul or len(mul.inputs) != 2:
                    continue
                other = add.inputs[1 - side]
                bias = self.producer(other, OP.ADD)
                base = next(filter(None, map(linear, bias.inputs)), None) if bias else linear(other)
                down = next(filter(None, map(linear, mul.inputs)), None)
                if base and down:
                    yield add, base, bias, down, mul, up
                    break

    def merge_lora(self, site):
        add, base, bias, down, mul, up = site
        old = {op for op in site if op}
        require(all(len(op.outputs) == 1 and plain(op) and not len(items(op.intermediates))
                    and not any(items(op.mutatingVariableInputs)) for op in old),
                "LoRA contains activation or state")
        gate = mul.inputs[0] if mul.inputs[1] == out(down) else mul.inputs[1]

        def source(i):
            if self.producer(i, OP.RESHAPE):
                view = self.reshape(i, self.dims(i))
                old.add(view)
                return view.inputs[0]
            return i

        matrices = [source(op.inputs[1]) for op in (base, down, up)]
        gain = source(gate)
        dynamic = [label for label, ids in (("weights", matrices), ("gate", [gain]))
                   if any(i in items(self.graph.inputs) for i in ids)]
        require(not dynamic, "model inputs supply LoRA " + " and ".join(dynamic))
        weights = list(map(self.floats, matrices))
        g = self.floats(gain)
        require(g is not None and all(w is not None for w in weights)
                and all(self.tensor(i).sparsity is None for i in (*matrices, gain)),
                "LoRA needs dense constant float32 weights and gate")
        self.float_tensors(gate, *(out(op) for op in old))

        def matrix(op, values):
            x, w = op.inputs[:2]
            self.float_tensors(x, w)
            opts = op.builtinOptions
            dims = self.dims(w)
            require(len(dims) >= 2 and prod(dims[:-2]) == 1 and opts is not None,
                    "expected a single LoRA weight matrix")
            fc = self.kind(op) == OP.FULLY_CONNECTED
            if fc:
                require(len(dims) == 2 and opts.weightsFormat == 0 and opts.quantSpec is None
                        and (len(op.inputs) == 2 or len(op.inputs) == 3 and
                             (op.inputs[2] == -1 or op is base)), "unsupported LoRA bias or FC format")
            else:
                require(len(op.inputs) == 2 and not opts.adjX and not opts.asymmetricQuantizeInputs,
                        "unsupported LoRA matrix product")
            transpose = fc or opts.adjY
            mat = values.reshape(dims[-2:])
            if transpose:
                mat = mat.T
            src, dst = self.dims(x), self.dims(out(op))
            require(src and dst and (src[-1], dst[-1]) == mat.shape
                    and prod(src[:-1]) == prod(dst[:-1]), "incompatible LoRA dimensions")
            return mat, transpose

        (w, transposed), (a, _), (b, _) = map(matrix, (base, down, up), weights)
        x, z = base.inputs[0], down.inputs[0]
        if x != z:
            x, z = source(x), source(z)
        require(x == z and a.shape[0] == w.shape[0] and b.shape == (a.shape[1], w.shape[1]),
                "LoRA projections must share the same input and compatible ranks")
        require(self.dims(out(mul)) == self.dims(out(down)) and
                (g.size == 1 or g.size == a.shape[1] == self.dims(gate)[-1]),
                "LoRA gate must be scalar or shared across rows")
        require(prod(self.dims(out(add))) == prod(self.dims(out(base))) and
                (not bias or len(bias.inputs) == 2 and self.dims(out(bias)) == self.dims(out(base))),
                "LoRA addition broadcasts rows")
        region = self.region([add], [out(add)])
        with np.errstate(over="ignore", invalid="ignore"):
            merged = w + (a * g) @ b
        require(np.isfinite(merged).all(), "nonfinite merged LoRA weights")
        buffer = append_buffer(self.model, merged.T if transposed else merged)
        fc = copy(base)
        fc.inputs = list(base.inputs)
        fc.inputs[1] = append_tensor(self.graph, "", TYPE.FLOAT32, self.dims(base.inputs[1]), buffer)
        nodes = [fc]
        if bias:
            y = self.new(self.dims(out(base)))
            fc.outputs = [y]
            nodes.append(remap_op(bias, lambda i: y if i == out(base) else i))
        dims = self.dims(out(base))
        if self.dims(out(add)) != dims:
            y = self.new(dims)
            nodes[-1].outputs = [y]
            nodes.append(self.reshape_node(self.graph, y, out(add)))
        else:
            nodes[-1].outputs = [out(add)]
        self.replace(region, nodes)
        self.drop_unused(old - {add})

    def drop_unused(self, candidates):
        # Shared masks and LoRA branches may still feed other layers.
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
                    views[param] = append_tensor(self.graph, "", TYPE.FLOAT32, (width,), self.float_buffer(param))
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
        projection, joined = self.projection([gate, up])

        def build(body, local):
            self.split(body, local(joined), [local(out(gate)), local(out(up))])
            body.operators.extend(remap_op(op, local) for op in nodes)
            return [local(target)]

        attrs = {"gate_size": dims[-1]}
        if activation == "gelu_tanh":
            attrs["activation"] = activation
            self.needs_new_gpu_runtime = True
        glu = self.decomposition("odml.swiglu", attrs, [joined], [target], build)
        self.replace(region, [*projection, glu])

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
                if rope is not None:
                    scales.append(int(gamma))
                elif fuse_v_norm:
                    scale = self.floats(gamma)
                    require(scale is not None and np.all(scale == 1), "V RMSNorm has a nonunit scale")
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
        projection, joined = self.projection([q[0], k[0], v[0]])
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
        self.replace(region, [*projection, fused, *after])


def fusion_candidates(model, graph):
    """Find possible speedups and the longest sum that attention-blocks can shorten."""
    sites = Graph(model, graph, {})
    parts = []
    longest = 0
    if next(sites.qkv_sites(), None) is not None:
        parts.append("qkv")
    short = False
    for site in sites.unmasked_groups():
        try:
            if sites.attention_length(site) <= sites.max_keys:
                short = True
            else:
                attention, _ = sites.block_plan(site)
                longest = max(longest, attention.longest)
        except NoMatch:
            continue

    def has_short_site(flash):
        for site in sites.attention_sites(flash):
            try:
                if sites.attention_length(site) <= sites.max_keys:
                    return True
            except NoMatch:
                continue
        return False

    if short or has_short_site(False):
        parts.append("attention")
    elif has_short_site(True):
        parts.append(FLASH)
    if next(sites.glu_sites(), None) is not None:
        parts.append("glu")
    return parts, longest


def fuse(src, dst, parts=DEFAULT_PARTS, selected=None, *, cases=(), merge_lora=False,
         max_keys=DEFAULT_MAX_KEYS):
    if max_keys < 1:
        raise Error("Choose a positive --max-keys limit")
    if isinstance(parts, str):
        parts = tuple(part.strip() for part in parts.split(","))
    parts = tuple(parts)
    if (not parts or set(parts) - set(PARTS) or len(set(parts)) != len(parts)
            or {"attention", FLASH} <= set(parts)):
        raise Error("Choose distinct parts from " + ", ".join(PARTS)
                    + " with at most one attention form for packing (attention or attention-flash)")
    if {"qkv", QKV_VNORM} <= set(parts):
        raise Error("Choose one QKV form from qkv and qkv-vnorm")
    source = Model(src)
    model = source.model
    _check_sidecars(model)
    keys = list(source.signatures if selected is None else dict.fromkeys(selected))
    if not keys or set(keys) - source.signatures.keys():
        raise Error(f"Choose signatures from {', '.join(source.signatures)}")
    existing = long_attentions(source, source.signatures, max_keys)
    isolate_signatures(source, set(keys))
    shared = {key: {} for key in ("params", "weights", "decoded", "bodies", "mask_views", "layernorm_defaults")}
    shared["norm_constants"] = Buffers()
    input_bounds = defaultdict(dict)
    if FLASH in parts and cases:
        for key, samples in matched_cases(source, cases, keys, partial=True).items():
            sig = source.signatures[key]
            bounds = input_bounds[sig.graph]
            for _, values in samples:
                for label, data in values.items():
                    if data.dtype.kind in "fiu" and data.size:
                        i = sig.inputs[label]
                        lo, hi = bounds.get(i, (np.inf, -np.inf))
                        bounds[i] = np.minimum(lo, float(data.min())), np.maximum(hi, float(data.max()))
    results = {}
    changed_graphs, large_graphs = set(), set()
    key_skips = Counter()
    needs_new_gpu_runtime = False
    with staging(dst, [src, *(case.path for case in cases)]) as temporary:
        for key in keys:
            number = source.signatures[key].graph
            if number in results:
                continue
            graph = Graph(model, model.subgraphs[number], shared, max_keys=max_keys)
            if number in input_bounds:
                # Samples can expose unsafe inputs but cannot rule out a known padding penalty.
                graph.mask_memos.append(input_bounds[number])
            before = len(graph.graph.operators)
            counts = {}
            passes = [part for part in PARTS if part in parts]
            if merge_lora:
                passes.insert(0, "lora")
            for part in passes:
                find, rewrite = {
                    "lora": (graph.lora_sites, graph.merge_lora),
                    "qkv": (graph.qkv_sites, lambda site: graph.fuse_qkv(site, False)),
                    QKV_VNORM: (graph.qkv_sites, lambda site: graph.fuse_qkv(site, True)),
                    "attention": (graph.attention_groups, lambda site: graph.fuse_attention(site, False)),
                    FLASH: (lambda: graph.attention_groups(flash=True), lambda site: graph.fuse_attention(site, True)),
                    ATTENTION_BLOCKS: (graph.unmasked_groups, graph.reblock),
                    "glu": (graph.glu_sites, graph.fuse_glu),
                    LAYERNORM: (graph.layernorm_sites, graph.fuse_layernorm),
                }[part]
                # Resolve each successive adapter against the newly merged base.
                candidates = find() if part == "lora" else list(find())
                matched, reasons, masks = 0, Counter(), []
                for site in candidates:
                    try:
                        masks.extend(rewrite(site) or ())
                        matched += 1
                    except NoMatch as error:
                        reasons[str(error)] += 1
                graph.drop_unused(masks)
                counts[part] = (matched, matched + reasons.total(), reasons)
            if any(count for count, _, _ in counts.values()):
                changed_graphs.add(number)
                graph.drop_unused(graph.producer(i) for i in graph.halves)
            key_skips.update(graph.key_skips)
            results[number] = dict(before=before, after=len(graph.graph.operators), parts=counts, blocked=graph.blocked)
            if graph.large_attention:
                large_graphs.add(number)
            needs_new_gpu_runtime |= graph.needs_new_gpu_runtime
        if not changed_graphs:
            import shutil
            compatible(model)
            shutil.copyfile(src, temporary)
            require_copy(src, temporary)
            output = Model(temporary)
        else:
            roots = sorted({sig.graph for sig in source.signatures.values()})
            place = _retain_subgraphs(model, roots)
            for sig in items(model.signatureDefs):
                sig.subgraphIndex = place[sig.subgraphIndex]
            for number, graph in enumerate(model.subgraphs):
                compact(model, graph, number, keep_indices=number == 0 and not len(items(model.signatureDefs)))
            storage(model, set(range(1, len(model.buffers))))
            output = write_verified(temporary, model, source.archive())
        changed = [key for key in keys if source.signatures[key].graph in changed_graphs]
        comparisons = []
        if changed or cases:
            comparisons = verify(Model(src), output, cases, command="fuse", reference=True,
                                 large=large_graphs, required=changed)
    return {"signatures": {key: results[source.signatures[key].graph] for key in keys},
            "compared": bool(comparisons),
            "before": len(source.data), "after": len(output.data), "checked": changed,
            "needs_new_gpu_runtime": needs_new_gpu_runtime, "key_skips": key_skips,
            "existing_attentions": existing}


def print_result(result):
    for key, row in result["signatures"].items():
        print(f"{key} operations {row['before']} -> {row['after']}")
        for part, (matched, candidates, reasons) in row["parts"].items():
            print(f"  {part} matched {matched} of {candidates} ({candidates - matched} skipped)")
            for reason, count in sorted(reasons.items()):
                print(f"    {count} skipped for {reason}")
        for keys, count in row["blocked"].items():
            print(f"  {count} attention group(s) with {keys} keys summed in blocks of about {KEY_BLOCK} keys for GPU FP16 accuracy. Time both files.")
    print_attention_advice(result["existing_attentions"])
    if result["needs_new_gpu_runtime"]:
        print("This file needs LiteRT-LM 0.19.0 or later on the GPU. Older versions can give wrong answers without an error.")

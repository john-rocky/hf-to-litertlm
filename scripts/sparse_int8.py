"""Fine-grained weight-only INT8 for ModernBERT attention and feed-forward matrices."""
from copy import deepcopy
from functools import lru_cache
import mmap

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.tools import flatbuffer_utils

# One signed byte per coefficient. Within three adjacent columns, fit a common
# scale and offset. Different fixed column scales give the three integer codes
# more distinct relative spacings than a uniform lattice (p/q with q <= 254).
COLUMN_SCALES = np.sqrt(np.array([1, 2, 3], np.float32))
BODY_TAGS = (b"ModernBertAttention_attn", b"ModernBertMLP_mlp")


@lru_cache(maxsize=3)
def ratio_grid(middle):
    """Sort representable (middle - first) / (last - first) ratios and their codes."""
    first, last = [i for i in range(3) if i != middle]
    levels = np.arange(-127, 128, dtype=np.float32)[:, None] * COLUMN_SCALES
    ratios, triples = [], []
    for i, start in enumerate(levels[:, first]):
        width = levels[:, last] - start
        # A negative fitted scale covers the reverse ordering. Avoid narrow
        # intervals to keep the affine reconstruction numerically stable.
        ends = np.flatnonzero(width >= 32)
        ratio = (levels[:, middle, None] - start) / width[ends]
        j, k = np.nonzero((ratio >= 0) & (ratio <= 1))
        ratios.append(ratio[j, k])
        indices = np.column_stack((np.full_like(j, i), j, ends[k]))
        triples.append((indices - 127).astype(np.int8))
    ratios = np.concatenate(ratios)
    order = np.argsort(ratios, kind="stable")
    return ratios[order], np.concatenate(triples)[order]


def encode_weights(weights):
    """Fit the two endpoint weights, minimizing the error in the middle weight.

    The normalized middle position is invariant to a common scale and offset.
    Find its nearest representable ratio, then solve for the two parameters
    using the original endpoints. A constant triplet has zero scale.
    """
    groups = weights.reshape(-1, 3)
    codes = np.empty(groups.shape, dtype=np.int8)
    scales = np.empty((len(groups), 1), dtype=np.float32)
    offsets = np.empty_like(scales)
    middles = np.argsort(groups, axis=1, kind="stable")[:, 1]
    for mid in range(3):
        first, last = [i for i in range(3) if i != mid]
        take = middles == mid
        values = groups[take]
        span = values[:, last] - values[:, first]
        ratio = np.divide(values[:, mid] - values[:, first], span,
                          out=np.zeros_like(span), where=span != 0)
        grid, triples = ratio_grid(mid)
        hi = np.searchsorted(grid, ratio).clip(1, len(grid) - 1)
        best = np.where(ratio - grid[hi - 1] <= grid[hi] - ratio, hi - 1, hi)
        codes[np.ix_(take, [first, mid, last])] = triples[best]
        lo = codes[take, first] * COLUMN_SCALES[first]
        width = codes[take, last] * COLUMN_SCALES[last] - lo
        scale = span / width
        scales[take, 0] = scale
        offsets[take, 0] = values[:, first] - lo * scale
    return codes, scales, offsets


def store(model, array):
    buffer = fb.BufferT()
    buffer.data = array.view(np.uint8).reshape(-1)
    model.buffers.append(buffer)
    return len(model.buffers) - 1


def restore_ops(graph, opcode, weight_id, buffers):
    """Reconstruct one FC matrix as (int8 * column_scale) * group_scale + offset."""
    weight = graph.tensors[weight_id]
    groups = int(np.prod(weight.shape)) // 3

    def tensor(name, width, buffer=0, dtype=fb.TensorType.FLOAT32):
        t = fb.TensorT()
        t.name = f"sparse_fc_{weight_id}/{name}"
        t.shape = [groups, width]
        t.type, t.buffer, t.hasRank = dtype, buffer, True
        graph.tensors.append(t)
        return len(graph.tensors) - 1

    def operator(code, inputs, output, options=None):
        op = fb.OperatorT()
        op.opcodeIndex, op.inputs, op.outputs = opcode[code], inputs, [output]
        if options is not None:
            op.builtinOptions = options
            op.builtinOptionsType = getattr(fb.BuiltinOptions, type(options).__name__[:-1])
        return op

    codebuf, scalebuf, offsetbuf = buffers
    q = tensor("codes", 3, codebuf, fb.TensorType.INT8)
    params = fb.QuantizationParametersT()
    params.scale, params.zeroPoint, params.quantizedDimension = COLUMN_SCALES, [0, 0, 0], 1
    graph.tensors[q].quantization = params
    scale = tensor("scale", 1, scalebuf)
    offset = tensor("offset", 1, offsetbuf)
    decoded, scaled, shifted = [tensor(name, 3) for name in ("dequantized", "scaled", "shifted")]
    shape = fb.ReshapeOptionsT()
    shape.newShape = weight.shape
    weight.buffer = 0
    op = fb.BuiltinOperator
    return [operator(op.DEQUANTIZE, [q], decoded),
            operator(op.MUL, [decoded, scale], scaled, fb.MulOptionsT()),
            operator(op.ADD, [scaled, offset], shifted, fb.AddOptionsT()),
            operator(op.RESHAPE, [shifted], weight_id, shape)]


def fc_roles(graph, codes, vocab, location):
    """Find the vocabulary projections and their input transforms by graph edges."""
    fc = {i: op for i, op in enumerate(graph.operators)
          if codes[op.opcodeIndex] == fb.BuiltinOperator.FULLY_CONNECTED}
    decoders = {i for i, op in fc.items() if graph.tensors[op.inputs[1]].shape[0] == vocab}
    if not decoders:
        raise ValueError(f"{location}: missing SPLADE vocabulary projection")
    producers = {t: i for i, op in enumerate(graph.operators) for t in op.outputs}
    head = set()
    for i in decoders:
        # The vocabulary projection consumes a dense transform followed by
        # activation and normalization. Stop at that FC's output.
        todo, seen, transforms = [fc[i].inputs[0]], set(), set()
        while todo:
            tensor = todo.pop()
            if tensor in seen or tensor not in producers:
                continue
            seen.add(tensor)
            j = producers[tensor]
            if j in fc:
                transforms.add(j)
            else:
                todo.extend(graph.operators[j].inputs)
        if len(transforms) != 1 or transforms & decoders:
            raise ValueError(f"{location}: cannot identify the SPLADE head transform for FC {i}")
        head.update(transforms)
    body = set(fc) - head - decoders
    if not body:
        raise ValueError(f"{location}: no SPLADE body FCs found")
    for i, op in fc.items():
        weight = graph.tensors[op.inputs[1]]
        if not weight.name:
            raise ValueError(f"{location}: SPLADE FC {i} weight has no name")
        if i not in body and any(tag in weight.name for tag in BODY_TAGS):
            raise ValueError(f"{location}: SPLADE head FC {i} uses a body weight {weight.name!r}")
    return body, decoders


def pack_sparse_weights(src, dst, vocab):
    model = flatbuffer_utils.read_model(src)
    builtin = fb.BuiltinOperator
    codes = [flatbuffer_utils.get_builtin_code_from_operator_code(code) for code in model.operatorCodes]
    opcode = {code: i for i, code in enumerate(codes)}
    if builtin.DEQUANTIZE not in opcode:
        code = fb.OperatorCodeT()
        code.builtinCode = code.deprecatedBuiltinCode = builtin.DEQUANTIZE
        code.version = 2  # signed INT8
        opcode[builtin.DEQUANTIZE] = len(model.operatorCodes)
        model.operatorCodes.append(code)

    # A generated name may share a buffer with a named body matrix in another
    # signature. Require one recognizable name per distinct body buffer.
    plans, named = [], set()
    for i, graph in enumerate(model.subgraphs):
        location = f"subgraph {i} ({graph.name!r})"
        body, _ = fc_roles(graph, codes, vocab, location)
        weights = {j: graph.operators[j].inputs[1] for j in sorted(body)}
        named.update(graph.tensors[t].buffer for t in weights.values()
                     if any(tag in graph.tensors[t].name for tag in BODY_TAGS))
        plans.append((location, weights))

    packed = {}
    for graph, (location, weights) in zip(model.subgraphs, plans, strict=True):
        for j, tensor in weights.items():
            w = graph.tensors[tensor]
            if w.buffer not in named:
                raise ValueError(f"{location}: SPLADE body FC {j} of {len(weights)} expected body FCs "
                                 f"has unrecognized weight name {w.name!r} (buffer {w.buffer})")
            if w.type != fb.TensorType.FLOAT32 or len(w.shape) != 2 or w.shape[1] % 3 or not w.buffer:
                raise ValueError(f"{location}: SPLADE body FC {j} needs a constant float32 matrix "
                                 "with width divisible by three")
            if w.buffer not in packed:
                values = np.frombuffer(model.buffers[w.buffer].data, "<f4").reshape(w.shape)
                packed[w.buffer] = [store(model, a) for a in encode_weights(values)]

    for graph, (_, weights) in zip(model.subgraphs, plans, strict=True):
        ops = []
        restored = set()
        for j, op in enumerate(graph.operators):
            if (weight := weights.get(j)) is not None and weight not in restored:
                ops.extend(restore_ops(graph, opcode, weight, packed[graph.tensors[weight].buffer]))
                restored.add(weight)
            ops.append(op)
        graph.operators = ops
    live = {t.buffer for graph in model.subgraphs for t in graph.tensors}
    if not packed or live.intersection(packed):
        raise ValueError("missing or unexpectedly shared sparse encoder weights")
    for buffer in packed:
        model.buffers[buffer].data = None
    flatbuffer_utils.write_model(model, dst)


def stored_fc_weight(model, graph, producers, weight_id):
    """Audit the actual buffers feeding the FC, including both affine parameters."""
    weight = graph.Tensors(weight_id)
    if weight.Buffer() or weight.Type() != fb.TensorType.FLOAT32:
        raise ValueError("expected a reconstructed float32 matrix with no stored weight buffer")
    size = int(np.prod(weight.ShapeAsNumpy()))
    source = weight_id
    op = fb.BuiltinOperator
    for expected in (op.RESHAPE, op.ADD, op.MUL, op.DEQUANTIZE):
        actual, producer = producers.get(source, (None, None))
        if actual != expected:
            raise ValueError("unexpected sparse FC weight producer")
        if actual in (op.ADD, op.MUL):
            parameter = graph.Tensors(producer.Inputs(1))
            if (parameter.Type() != fb.TensorType.FLOAT32 or
                    model.Buffers(parameter.Buffer()).DataLength() != 4 * size // 3):
                raise ValueError("expected one float32 affine parameter per weight triplet")
        source = producer.Inputs(0)
    codes = graph.Tensors(source)
    if codes.Type() != fb.TensorType.INT8 or model.Buffers(codes.Buffer()).DataLength() != size:
        raise ValueError("expected one signed byte per sparse FC weight")
    return codes


def audit_sparse_weights(path, vocab):
    """Check every expected body FC and count stored coefficients once per buffer."""
    counts = dict(int8_fc=0, float_fc=0, int8_lookup=0, float_lookup=0, float_decoder=0)
    matrix_sizes = {}
    counts["body_fc_by_subgraph"] = []
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = fb.Model.GetRootAsModel(buf, 0)
        codes = [max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
                 for code in (model.OperatorCodes(i) for i in range(model.OperatorCodesLength()))]
        for i in range(model.SubgraphsLength()):
            graph = model.Subgraphs(i)
            # The object API exposes numpy views. Keep their lifetime inside
            # this expression so audit failures can still close the mmap.
            layout = deepcopy(fb.SubGraphT.InitFromObj(graph))
            location = f"subgraph {i} ({graph.Name()!r})"
            body, decoders = fc_roles(layout, codes, vocab, location)
            producers = {}
            for j, node in enumerate(layout.operators):
                code = codes[node.opcodeIndex]
                for output in node.outputs:
                    producers[output] = (code, graph.Operators(j))
                if code not in (fb.BuiltinOperator.FULLY_CONNECTED, fb.BuiltinOperator.EMBEDDING_LOOKUP):
                    continue
                weight = graph.Tensors(node.inputs[1])
                if j in body:
                    try:
                        weight = stored_fc_weight(model, graph, producers, node.inputs[1])
                    except ValueError as exc:
                        raise ValueError(f"{location}: SPLADE body FC {j} of {len(body)} expected body FCs "
                                         f"was not converted: {exc}") from exc
                    counts["int8_fc"] += 1
                else:
                    lookup = code == fb.BuiltinOperator.EMBEDDING_LOOKUP
                    buffer = model.Buffers(weight.Buffer())
                    if weight.Type() != fb.TensorType.FLOAT32 or not (buffer.DataLength() or buffer.Size()):
                        raise ValueError(f"{location}: SPLADE {'lookup' if lookup else 'head'} must remain float32")
                    counts["float_lookup" if lookup else "float_fc"] += 1
                matrix_sizes[weight.Buffer()] = (j in body, int(np.prod(weight.ShapeAsNumpy())))
            counts["body_fc_by_subgraph"].append(len(body))
            counts["float_decoder"] += len(decoders)
    counts["int8_coefficients"] = sum(n for integer, n in matrix_sizes.values() if integer)
    counts["float_coefficients"] = sum(n for integer, n in matrix_sizes.values() if not integer)
    if counts["int8_coefficients"] <= counts["float_coefficients"]:
        raise ValueError("expected a majority of sparse matrix coefficients in int8")
    return counts

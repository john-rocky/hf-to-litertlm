"""Weight transforms, signature joining, and matrix product rewrites."""

from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
import math
import mmap
import tempfile

import numpy as np

from .model import (
    OP, OP_NAMES, TYPE, Buffers, Error, Model, append_buffer, append_tensor, code, digest,
    fixed, has_cpu16, items, name, op_name, opcode_index, operation, payload_size, schema, shape,
    signatures, small_weights, staging, storage, write_verified,
)
from .accept import ComparisonFailed, compatible, verify
from .runtime import FP16_MAX


# Parameter positions with a defined role in the TFLite operator schema.
WEIGHTS = {
    OP.FULLY_CONNECTED: (1,), OP.CONV_2D: (1,), OP.DEPTHWISE_CONV_2D: (1,),
    OP.TRANSPOSE_CONV: (1,), OP.CONV_3D: (1,), OP.CONV_3D_TRANSPOSE: (1,),
    OP.BATCH_MATMUL: (0, 1), OP.EMBEDDING_LOOKUP: (1,), OP.GATHER: (0,),
    OP.PRELU: (1,), OP.DENSIFY: (0,),
}
INT8_PARAMETERS = {
    "FULLY_CONNECTED": (0, 12), "CONV_2D": (0, 5), "DEPTHWISE_CONV_2D": (3, 6),
    "TRANSPOSE_CONV": (0, 5),
}


def constant(model, tensor):
    return not tensor.isVariable and payload_size(model.buffers[tensor.buffer].data) > 0


def weight_sites(model, graph, *, through_dequantize=False):
    dequantized = {}
    if through_dequantize:
        dequantized = {int(op.outputs[0]): int(op.inputs[0]) for op in graph.operators
                       if code(model.operatorCodes[op.opcodeIndex]) == OP.DEQUANTIZE
                       and len(op.inputs) == len(op.outputs) == 1}
    for op in graph.operators:
        builtin = code(model.operatorCodes[op.opcodeIndex])
        for position in WEIGHTS.get(builtin, ()):
            if position >= len(op.inputs) or op.inputs[position] < 0:
                continue
            index = int(op.inputs[position])
            tensor = graph.tensors[dequantized.get(index, index)]
            if constant(model, tensor):
                yield op, position, index, tensor


def _check_sidecars(model):
    if model.externalBuffers or model.externalBufferGroups:
        raise Error("Export weights into the TFLite file before rewriting a model that uses separate buffer files")


def _huge_array(write):
    """Spool one converted weight in chunks and map the result as read-only bytes."""
    with tempfile.TemporaryFile() as stream:
        write(stream)
        stream.flush()
        return np.frombuffer(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ), np.uint8)


def _half_bytes(original):
    def write(stream):
        for start in range(0, original.size, 1 << 20):
            values = original[start:start + (1 << 20)]
            if not np.isfinite(values).all() or np.abs(values).max(initial=0) > FP16_MAX:
                raise Error("Keep the original weights because a selected tensor exceeds finite float16 range")
            stream.write(values.astype("<f2"))
    return _huge_array(write)


def _int8_bytes(original, dimensions, axis):
    # Keep temporary arrays bounded on large dense weights and on wide convolutions.
    channels = dimensions[axis]
    inner = math.prod(dimensions[axis + 1:])
    chunk_size = 1 << 20

    def chunks():
        for start in range(0, original.size, chunk_size):
            stop = min(start + chunk_size, original.size)
            channel = np.arange(start, stop, dtype=np.int64) // inner % channels
            yield original[start:stop].astype(np.float32, copy=False), channel

    maxima = np.zeros(channels, dtype=np.float32)
    for block, channel in chunks():
        if not np.isfinite(block).all():
            raise Error("Export finite weights before quantizing to int8")
        np.maximum.at(maxima, channel, np.abs(block))
    scales = maxima / np.float32(127)
    # A zero channel is exact and still needs a nonzero scale.
    scales[maxima == 0] = 1
    if np.any(scales <= 0):
        raise Error("Keep the original weights because an int8 scale would underflow")

    def write(stream):
        for block, channel in chunks():
            quantized = np.rint(block / scales[channel]).clip(-127, 127).astype(np.int8)
            stream.write(quantized)
    return _huge_array(write), scales


def _hybrid(graph, op, label):
    tensors = graph.tensors
    if len(op.outputs) != 1 or len(op.inputs) < 2:
        raise Error(f"Export a standard {label} before using int8")
    transpose = label == "TRANSPOSE_CONV"
    if transpose and (len(op.inputs) < 3 or tensors[op.inputs[0]].type != TYPE.INT32):
        raise Error("Export TRANSPOSE_CONV with an INT32 output shape")
    activations = [*op.outputs, *op.inputs[2:]]
    if not transpose:
        activations.append(op.inputs[0])
    if any(tensors[i].type != TYPE.FLOAT32 for i in activations if i >= 0):
        raise Error(f"Export float32 activations and bias before using int8 on {label}")
    if label == "FULLY_CONNECTED":
        options = copy(op.builtinOptions) if op.builtinOptions is not None else schema.FullyConnectedOptionsT()
        if options.weightsFormat != schema.FullyConnectedOptionsWeightsFormat.DEFAULT:
            raise Error("Export default FULLY_CONNECTED weight layout before using int8")
        options.asymmetricQuantizeInputs = True
        op.builtinOptions = options
        op.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions


def _rewire_weights(model, half, selected, only=None, trials=None):
    counters = Counter()
    converted = {}
    originals = set()
    for gi, graph in enumerate(model.subgraphs):
        numbers = {id(op): j for j, op in enumerate(graph.operators)}
        graph_inputs = set(items(graph.inputs))
        graph_outputs = set(items(graph.outputs))
        uses = Counter(i for op in graph.operators for i in items(op.inputs))
        uses.update(i for op in graph.operators for i in items(op.intermediates))
        decoded_half = {}
        if not half:
            for op in graph.operators:
                if (code(model.operatorCodes[op.opcodeIndex]) != OP.DEQUANTIZE
                        or len(op.inputs) != 1 or len(op.outputs) != 1):
                    continue
                raw, decoded = int(op.inputs[0]), int(op.outputs[0])
                stored = graph.tensors[raw]
                if (stored.type == TYPE.FLOAT16 and raw not in graph_inputs and constant(model, stored)
                        and graph.tensors[decoded].type == TYPE.FLOAT32
                        and shape(stored) == shape(graph.tensors[decoded])):
                    decoded_half[decoded] = op
        sites = defaultdict(list)
        for op, position, index, tensor in weight_sites(model, graph, through_dequantize=not half):
            if only is not None and (gi, numbers[id(op)]) not in only:
                continue
            label = op_name(model, op)
            if index in graph_inputs or label not in selected:
                continue
            if index not in decoded_half and (tensor is not graph.tensors[index] or tensor.type != TYPE.FLOAT32):
                continue
            if tensor.sparsity is not None or not fixed(tensor):
                raise Error(f"Export dense fixed float weights before converting {label}")
            sites[index].append((op, position, label))

        before = defaultdict(list)
        remove = set()
        # XNNPACK cannot combine a folded half bias with a dynamic-range
        # filter. Materialize the exact float32 bias once, even when shared.
        if not half:
            for consumers in sites.values():
                for op, _, label in consumers:
                    pos = 3 if label == "TRANSPOSE_CONV" else 2
                    if len(op.inputs) <= pos:
                        continue
                    bias = int(op.inputs[pos])
                    decode = decoded_half.get(bias)
                    if decode is None or id(decode) in remove or bias in sites:
                        continue
                    raw = int(decode.inputs[0])
                    stored = graph.tensors[raw]
                    data = model.buffers[stored.buffer].data
                    values = np.frombuffer(data, "<f2").astype("<f4")
                    graph.tensors[bias].buffer = append_buffer(model, values)
                    remove.add(id(decode))
                    uses[raw] -= 1
                    if not uses[raw] and raw not in graph_outputs:
                        originals.add(stored.buffer)
                        stored.buffer = 0
        for index, consumers in sites.items():
            decode = decoded_half.get(index)
            raw_index = int(decode.inputs[0]) if decode else index
            tensor = graph.tensors[raw_index]
            dimensions = shape(tensor)
            original = np.frombuffer(model.buffers[tensor.buffer].data, dtype="<f2" if decode else "<f4")
            if math.prod(dimensions) != original.size or original.size == 0:
                raise Error("Export weight tensors with a valid shape and payload")
            originals.add(tensor.buffer)
            tag = name(tensor.name) or f"weight_{index}"
            replacement = {}
            use_original = uses[index] == len(consumers) and index not in graph_outputs
            if trials is not None:
                # The scratch model can switch between two constant inputs.
                # Keep the original value in the form consumed by CPU kernels.
                full = index
                if decode and use_original:
                    full = append_tensor(graph, tag + "/trial", TYPE.FLOAT32, dimensions,
                                         append_buffer(model, original.astype("<f4")))
            for op, position, label in consumers:
                axis, version = INT8_PARAMETERS[label] if not half else (None, None)
                if axis is not None and (len(dimensions) != (2 if label == "FULLY_CONNECTED" else 4)
                                         or dimensions[axis] < 1):
                    raise Error(f"Export a standard {label} weight layout before using int8")
                if axis not in replacement:
                    key = (tensor.buffer, tensor.type, dimensions if not half else (), axis)
                    if key not in converted:
                        if half:
                            raw, scales = _half_bytes(original), None
                        else:
                            raw, scales = _int8_bytes(original, dimensions, axis)
                        converted[key] = (append_buffer(model, raw), scales)
                    buffer, scales = converted[key]
                    stored = append_tensor(graph, tag + ("/fp16" if half else "/int8"),
                                           TYPE.FLOAT16 if half else TYPE.INT8, dimensions, buffer)
                    if half:
                        decoded = index if use_original else append_tensor(graph, tag + "/decoded", TYPE.FLOAT32, dimensions)
                        before[id(op)].append(operation(model, OP.DEQUANTIZE, [stored], [decoded], version=3))
                        replacement[axis] = decoded
                    else:
                        graph.tensors[stored].quantization = schema.QuantizationParametersT(
                            scale=scales, zeroPoint=np.zeros(scales.size, dtype=np.int64),
                            quantizedDimension=axis,
                        )
                        replacement[axis] = stored
                op.inputs = list(op.inputs)
                op.inputs[position] = replacement[axis]
                if trials is not None:
                    trials[gi, numbers[id(op)]] = (op, full, replacement[axis])
                if not half:
                    _hybrid(graph, op, label)
                    version = max(version, model.operatorCodes[op.opcodeIndex].version)
                    op.opcodeIndex = opcode_index(model, getattr(OP, label), version)
                counters[label] += 1
            if use_original and (decode or trials is None):
                if decode:
                    remove.add(id(decode))
                    uses[raw_index] -= 1
                if not decode or (not uses[raw_index] and raw_index not in graph_outputs):
                    tensor.buffer = 0
            elif decode and index in graph_outputs:
                # A public weight must still be materialized. XNNPACK can
                # discard a constant DEQUANTIZE or fail if its FC is gone.
                decode.opcodeIndex = opcode_index(model, OP.CAST, 1)
                decode.builtinOptionsType = schema.BuiltinOptions.CastOptions
                decode.builtinOptions = schema.CastOptionsT(inDataType=TYPE.FLOAT16, outDataType=TYPE.FLOAT32)
        graph.operators = [node for op in graph.operators if id(op) not in remove for node in (*before[id(op)], op)]
    storage(model, originals)
    return counters


def convert_weights(src, dst, kind, requested=None, *, only=None):
    source = Model(src)
    half = kind == "half"
    _check_sidecars(source.model)
    selected = set(OP_NAMES[x] for x in WEIGHTS) if half else set(requested or ("FULLY_CONNECTED",))
    if not half and selected - INT8_PARAMETERS.keys():
        raise Error(f"Choose int8 operators from {', '.join(INT8_PARAMETERS)}")
    archive = source.archive()
    with staging(dst, [src]) as temporary:
        changed = _rewire_weights(source.model, half, selected, only)
        if not changed:
            types = "FLOAT32" if half else "FLOAT32 or dequantized FLOAT16"
            raise Error(f"Choose a model with dense {types} weights for {', '.join(sorted(selected))}")
        output = write_verified(temporary, source.model, archive)
        far = False
        if only is None:
            original = Model(src)
            try:
                verify(original, output, minimum=30, command=kind)
            except ComparisonFailed as failed:
                if half or failed.broken or small_weights(original.model):
                    raise
                far = True  # noise says little about 8 bits: the answers to real inputs decide
        found = Counter(op_name(output.model, op) for graph in output.model.subgraphs
                        for op, _, _, tensor in weight_sites(output.model, graph, through_dequantize=half)
                        if tensor.type == (TYPE.FLOAT16 if half else TYPE.INT8))
        if any(found[label] < count for label, count in changed.items()):
            raise Error("Keep the source because the converted weights did not verify")
        size = len(output.data)
    return {"operators": dict(sorted(changed.items())), "bytes": size, "far": far}


def split_model_argument(value):
    """Split FILE[:signature] while allowing paths that already exist with a colon."""
    if Path(value).is_file() or ":" not in value:
        return value, None
    path, key = value.rsplit(":", 1)
    if Path(path).is_file() or path.lower().endswith(".tflite"):
        return path, key
    return value, None


def _signature_entry(signature, label, offset):
    def mapping(entries):
        return [schema.TensorMapT(name=key.encode(), tensorIndex=index) for key, index in entries.items()]
    return schema.SignatureDefT(signatureKey=label.encode(), subgraphIndex=offset + signature.graph,
                                inputs=mapping(signature.inputs), outputs=mapping(signature.outputs))


def _subgraph_fields(options):
    for field, value in vars(options).items() if options is not None else ():
        if field in ("branchSubgraphIndices", "calledComputations"):
            yield field, list(map(int, items(value)))
        elif field == "subgraph" or field.endswith("SubgraphIndex"):
            yield field, int(value)


def subgraph_references(op):
    return {i for options in (op.builtinOptions, op.builtinOptions2)
            for _, value in _subgraph_fields(options)
            for i in (value if isinstance(value, list) else [value])}


def _map_subgraphs(options, change):
    """Pass every subgraph index in an operator's options through change."""
    for field, value in _subgraph_fields(options):
        setattr(options, field, [change(i) for i in value] if isinstance(value, list) else change(value))


def isolate_signatures(source, keys):
    """Detach selected entries from unselected signatures, keeping weight buffers shared."""
    model = source.model
    shared = {sig.graph for sig in source.signatures.values() if sig.key not in keys}
    pending = list(shared)
    for index in pending:
        for op in model.subgraphs[index].operators:
            for body in subgraph_references(op) - shared:
                shared.add(body)
                pending.append(body)
    copies = {}
    for entry in items(model.signatureDefs):
        number = entry.subgraphIndex
        if name(entry.signatureKey) not in keys or number not in shared:
            continue
        if number not in copies:
            copies[number] = len(model.subgraphs)
            model.subgraphs.append(deepcopy(model.subgraphs[number]))
        entry.subgraphIndex = copies[number]
    if copies:
        source.signatures = signatures(model)


def reachable_subgraphs(model, roots):
    """Map entry graphs and their callees to traversal order."""
    order = list(dict.fromkeys(roots))

    def visit(index):
        if not 0 <= index < len(model.subgraphs):
            raise Error("Export valid operator subgraph indices before rewriting")
        if index not in place:
            place[index] = len(order)
            order.append(index)

    place = {number: i for i, number in enumerate(order)}
    for index in order:  # grows while it is read
        for op in items(model.subgraphs[index].operators):
            for child in sorted(subgraph_references(op)):
                visit(child)
    return place


def _retain_subgraphs(model, roots):
    """Keep entry graphs and all the subgraphs their operators call."""
    place = reachable_subgraphs(model, roots)
    if list(place) != list(range(len(model.subgraphs))):
        model.subgraphs = [model.subgraphs[index] for index in place]
        for graph in model.subgraphs:
            for op in items(graph.operators):
                for options in (op.builtinOptions, op.builtinOptions2):
                    _map_subgraphs(options, place.__getitem__)
    return place


def _prune(source, key):
    """Keep the subgraphs that one signature reaches, and return that signature with its new place."""
    signature = source.signatures[key]
    place = _retain_subgraphs(source.model, [signature.graph])
    storage(source.model, set(range(1, len(source.model.buffers))))
    return replace(signature, graph=place[signature.graph])


def _runtime_version(buffer):
    value = bytes(items(buffer.data)).partition(b"\0")[0]
    return tuple(map(int, value.split(b"."))) if value else ()


def join(dest, specifications):
    inputs = []
    used_names = set()
    for entry in specifications:
        label, separator, value = entry.partition("=")
        if not separator or not label or not value or "/" in label or ":" in label or label in used_names:
            raise Error("Supply a unique NAME=FILE for each graph using names without slashes or colons")
        path, signature = split_model_argument(value)
        inputs.append((label, path, signature))
        used_names.add(label)
    sources = [Model(path) for _, path, _ in inputs]
    marks = {has_cpu16(source.model) for source in sources}
    variables = set()
    merged = schema.ModelT(version=3, description=sources[0].model.description, operatorCodes=[],
                           subgraphs=[], signatureDefs=[], buffers=[schema.BufferT()], metadata=[])
    codes, buffers, metadata = {}, Buffers(), {}
    total = shared = 0
    metadata_conflicts = set()
    archive = sources[0].archive()
    seen_archives = {digest(archive)} if payload_size(archive) else set()
    shared_ops = set()
    tensor_bytes = 0
    cross_graph_bytes = 0
    constant_owner = {}
    buffer_sizes = {}
    for (label, _, key), source in zip(inputs, sources):
        model = source.model
        _check_sidecars(model)
        if key is None:
            if len(source.signatures) != 1:
                raise Error(f"Select the signature in {source.path} using {label}=FILE:signature")
            key = next(iter(source.signatures))
        if key not in source.signatures:
            raise Error(f"Choose a signature in {source.path} from {', '.join(source.signatures)}")
        signature = _prune(source, key)
        handles = {(op.builtinOptions.container or b"", op.builtinOptions.sharedName or b"")
                   for graph in model.subgraphs for op in graph.operators if op_name(model, op) == "VAR_HANDLE"}
        for _, shared in handles & variables:
            raise Error(f"Joined signatures would share mutable variable {name(shared)!r}. Export distinct variable names")
        variables.update(handles)
        graph_offset = len(merged.subgraphs)
        index_map = []
        for opcode in model.operatorCodes:
            identity = (code(opcode), opcode.customCode, opcode.version)
            if identity not in codes:
                codes[identity] = len(merged.operatorCodes)
                merged.operatorCodes.append(opcode)
            index_map.append(codes[identity])

        remap = {}
        for index, buffer in enumerate(model.buffers):
            data = buffer.data
            if not payload_size(data):
                remap[index] = 0
                continue
            remap[index] = buffers.add(data, len(merged.buffers))
            total += len(data)
            if remap[index] == len(merged.buffers):
                merged.buffers.append(buffer)
                buffer_sizes[remap[index]] = len(data)
            else:
                shared += len(data)

        counted = set()
        for graph in model.subgraphs:
            weight_ops = defaultdict(set)
            for op, _, _, tensor in weight_sites(model, graph, through_dequantize=True):
                weight_ops[tensor.buffer].add(op_name(model, op))
            for tensor in graph.tensors:
                original = tensor.buffer
                tensor.buffer = remap[original]
                if original in weight_ops and original not in counted:
                    counted.add(original)
                    tensor_bytes += buffer_sizes[tensor.buffer]
                    if constant_owner.get(tensor.buffer, label) != label:
                        cross_graph_bytes += buffer_sizes[tensor.buffer]
                        shared_ops.update(weight_ops[original])
                    constant_owner.setdefault(tensor.buffer, label)
            for op in graph.operators:
                op.opcodeIndex = index_map[op.opcodeIndex]
                for options in (op.builtinOptions, op.builtinOptions2):
                    _map_subgraphs(options, lambda index: index + graph_offset)
            merged.subgraphs.append(graph)
        merged.signatureDefs.append(_signature_entry(signature, label, graph_offset))
        for entry in items(model.metadata):
            label_data = entry.name
            index = remap[entry.buffer]
            if label_data not in metadata:
                metadata[label_data] = schema.MetadataT(name=label_data, buffer=index)
                merged.metadata.append(metadata[label_data])
            elif name(label_data) == "min_runtime_version":
                previous = metadata[label_data]
                if _runtime_version(merged.buffers[index]) > _runtime_version(merged.buffers[previous.buffer]):
                    previous.buffer = index
            elif metadata[label_data].buffer != index:
                metadata_conflicts.add(name(label_data))
        associated = source.archive()
        if payload_size(associated) and digest(associated) not in seen_archives:
            if not payload_size(archive):
                archive = associated
                seen_archives.add(digest(archive))
            else:
                metadata_conflicts.add("associated files")
    if len(marks) > 1:
        compatible(merged)
        raise Error("The cpu16 mark affects every signature. Join unmarked files first, then run cpu16 on the joined file")
    merged.metadataBuffer = list(dict.fromkeys([
        entry.buffer for entry in merged.metadata
    ]))
    with staging(dest, [path for _, path, _ in inputs]) as temporary:
        result = write_verified(temporary, merged, archive)
        for label, path, key in inputs:
            original = Model(path)
            verify(original, result, mapping={label: key or next(iter(original.signatures))},
                   command="join", reference=True)
        size = len(result.data)
    return {"signatures": [label for label, _, _ in inputs], "bytes": size, "payload_bytes_before": total,
            "shared_bytes": shared, "weight_bytes_before": tensor_bytes, "cross_graph_weight_bytes": cross_graph_bytes,
            "shared_weight_operators": sorted(shared_ops), "metadata_conflicts": sorted(metadata_conflicts)}


def rank3_sites(model, graph):
    for op in graph.operators:
        if code(model.operatorCodes[op.opcodeIndex]) != OP.BATCH_MATMUL:
            continue
        if len(op.inputs) != 2 or len(op.outputs) != 1 or min(*op.inputs, *op.outputs) < 0:
            continue
        tensors = [graph.tensors[i] for i in (*op.inputs, *op.outputs)]
        if all(len(shape(t)) == 3 and not constant(model, t) for t in tensors):
            yield op


def _reshape(model, graph, tag, tensor, output, dims):
    buffer = append_buffer(model, np.array(dims, dtype="<i4"))
    index = append_tensor(graph, f"{tag}/shape_{output}", TYPE.INT32, (len(dims),), buffer)
    return operation(model, OP.RESHAPE, [tensor, index], [output], schema.ReshapeOptionsT(newShape=list(dims)))


def lift(src, dst):
    source = Model(src)
    model = source.model
    _check_sidecars(model)
    with staging(dst, [src]) as temporary:
        count = 0
        for graph in model.subgraphs:
            selected = {id(op) for op in rank3_sites(model, graph)}
            operators = []
            for op in graph.operators:
                if id(op) not in selected:
                    operators.append(op)
                    continue
                a, b = map(int, op.inputs)
                y = int(op.outputs[0])
                tensors = [graph.tensors[i] for i in (a, b, y)]
                if any(not fixed(t) or t.type not in (TYPE.FLOAT32, TYPE.FLOAT16) for t in tensors):
                    raise Error("Export fixed floating-point rank-3 matrix products before using lift")
                tag = name(tensors[2].name) or f"tensor_{y}"
                a4, b4, y4 = [append_tensor(graph, f"{tag}/r4_{suffix}", tensor.type, (1, *shape(tensor)))
                              for suffix, tensor in zip(("lhs", "rhs", "out"), tensors)]

                operators.extend([_reshape(model, graph, tag, a, a4, (1, *shape(tensors[0]))),
                                  _reshape(model, graph, tag, b, b4, (1, *shape(tensors[1])))])
                op.inputs, op.outputs = [a4, b4], [y4]
                operators.extend([op, _reshape(model, graph, tag, y4, y, shape(tensors[2]))])
                count += 1
            graph.operators = operators
        if not count:
            raise Error("Choose a model with a rank-3 BATCH_MATMUL whose operands are runtime tensors")
        result = write_verified(temporary, model, source.archive())
        verify(Model(src), result, reference=True)
        if any(list(rank3_sites(result.model, graph)) for graph in result.model.subgraphs):
            raise Error("Keep the source because rank-3 BATCH_MATMUL operators remain after lift")
    return {"lifted": count, "bytes": len(result.data)}


def split_sites(model, graph):
    weighted = {id(op) for op, _, _, _ in weight_sites(model, graph, through_dequantize=True)}
    for index, op in enumerate(graph.operators):
        if code(model.operatorCodes[op.opcodeIndex]) != OP.BATCH_MATMUL or id(op) in weighted:
            continue
        if len(items(op.inputs)) != 2 or len(items(op.outputs)) != 1 or min(*op.inputs, *op.outputs) < 0:
            continue
        tensors = [graph.tensors[i] for i in (*op.inputs, *op.outputs)]
        if any(not fixed(t) or t.type not in (TYPE.FLOAT32, TYPE.FLOAT16) for t in tensors):
            continue
        dims = tuple(map(shape, tensors))
        lhs, rhs, out = dims
        if min(len(lhs), len(rhs)) >= 2 and len(out) >= 3 and math.prod(out[:-2]) >= 2 and 37 <= out[-1] <= 40:
            yield index, dims


def _split_matmul(model, graph, op, rhs_dims, out_dims):
    lhs, rhs = map(int, op.inputs)
    output = int(op.outputs[0])
    rhs_type, out_type = graph.tensors[rhs].type, graph.tensors[output].type
    tag = name(graph.tensors[output].name) or f"tensor_{output}"
    slices, products = [], []
    # The GPU SLICE parser accepts ranks 3 and 4. A leading 1 leaves RHS broadcasting unchanged.
    if len(rhs_dims) == 2:
        rhs_dims = (1, *rhs_dims)
        batched_rhs = append_tensor(graph, f"{tag}/split_rhs", rhs_type, rhs_dims)
        slices.append(_reshape(model, graph, tag, rhs, batched_rhs, rhs_dims))
        rhs = batched_rhs
    axis = -2 if getattr(op.builtinOptions, "adjY", False) else -1
    for start, width in ((0, 20), (20, out_dims[-1] - 20)):
        begin = [0] * len(rhs_dims)
        begin[axis] = start
        size = list(rhs_dims)
        size[axis] = width
        prefix = f"{tag}/split_{start}"
        parameters = [append_tensor(graph, f"{prefix}/{label}", TYPE.INT32, (len(values),),
                                    append_buffer(model, np.array(values, dtype="<i4")))
                      for label, values in (("begin", begin), ("size", size))]
        rhs_part = append_tensor(graph, f"{prefix}/rhs", rhs_type, size)
        out_part = append_tensor(graph, f"{prefix}/out", out_type, (*out_dims[:-1], width))
        slices.append(operation(model, OP.SLICE, [rhs, *parameters], [rhs_part], schema.SliceOptionsT()))
        product = copy(op)
        product.inputs, product.outputs = [lhs, rhs_part], [out_part]
        products.append(product)
    concat = operation(model, OP.CONCATENATION, [op.outputs[0] for op in products], [output],
                       schema.ConcatenationOptionsT(axis=-1))
    return [*slices, *products, concat]


def split(src, dst):
    source = Model(src)
    model = source.model
    sites = [dict(split_sites(model, graph)) for graph in model.subgraphs]
    count = sum(map(len, sites))
    if not count:
        raise Error("Choose a model with a fixed floating-point BATCH_MATMUL of two runtime tensors, "
                    "batch size at least 2, and 37 to 40 output columns")
    _check_sidecars(model)
    with staging(dst, [src]) as temporary:
        for graph, selected in zip(model.subgraphs, sites):
            operators = []
            for index, op in enumerate(graph.operators):
                if index in selected:
                    _, rhs_dims, out_dims = selected[index]
                    operators.extend(_split_matmul(model, graph, op, rhs_dims, out_dims))
                else:
                    operators.append(op)
            graph.operators = operators
        result = write_verified(temporary, model, source.archive())
        verify(Model(src), result, command="split")
    return {"split": count, "bytes": len(result.data)}


def constant_matmuls(model, graph):
    runtime = set(items(graph.inputs))
    runtime.update(i for op in graph.operators for i in items(op.outputs))
    for index, op in enumerate(graph.operators):
        if (code(model.operatorCodes[op.opcodeIndex]) == OP.BATCH_MATMUL and
                len(items(op.inputs)) == 2 and len(items(op.outputs)) == 1 and
                min(*op.inputs, *op.outputs) >= 0):
            rhs = op.inputs[1]
            if rhs not in runtime and constant(model, graph.tensors[rhs]):
                yield index, op


def _fc_nodes(model, graph, op, tag, weight_buffers):
    lhs, rhs = map(int, op.inputs)
    out = int(op.outputs[0])
    a, b, y = (graph.tensors[i] for i in (lhs, rhs, out))
    a_dims, b_dims, y_dims = map(shape, (a, b, y))
    if any(t.type != TYPE.FLOAT32 or not fixed(t) or t.sparsity is not None
           or len(dims) < 2 or min(dims) < 1 for t, dims in zip((a, b, y), (a_dims, b_dims, y_dims))):
        raise Error(f"Export fixed dense FLOAT32 matrices before using fc at {tag}")
    adj_x = getattr(op.builtinOptions, "adjX", False)
    adj_y = getattr(op.builtinOptions, "adjY", False)
    batch = np.broadcast_shapes(a_dims[:-2], b_dims[:-2])
    rows, depth = a_dims[-2:][::-1] if adj_x else a_dims[-2:]
    cols, weight_depth = b_dims[-2:] if adj_y else b_dims[-2:][::-1]
    weights = np.frombuffer(model.buffers[b.buffer].data, "<f4").reshape(b_dims)
    if depth != weight_depth or y_dims != (*batch, rows, cols):
        raise Error(f"Export compatible BATCH_MATMUL shapes before using fc at {tag}")

    nodes = []

    def tensor(suffix, dims):
        return append_tensor(graph, f"{tag}/{suffix}", TYPE.FLOAT32, dims)

    def integers(suffix, values):
        values = np.asarray(values, dtype="<i4")
        return append_tensor(graph, f"{tag}/{suffix}", TYPE.INT32, values.shape, append_buffer(model, values))

    def dense(value, result, index):
        key = (b.buffer, b_dims, adj_y, index)
        if key not in weight_buffers:
            matrix = weights.reshape(-1, *b_dims[-2:])[index]
            if adj_y and math.prod(b_dims[:-2]) == 1:
                weight_buffers[key] = b.buffer
            else:
                weight_buffers[key] = append_buffer(model, matrix if adj_y else matrix.T)
        weight = append_tensor(graph, f"{tag}/weights_{index}", TYPE.FLOAT32, (cols, depth), weight_buffers[key])
        nodes.append(operation(model, OP.FULLY_CONNECTED, [value, weight, -1], [result],
                               schema.FullyConnectedOptionsT(keepNumDims=True), version=5))

    if adj_x:
        original = lhs
        rank = len(a_dims)
        a_dims = (*a_dims[:-2], rows, depth)
        lhs = tensor("adjoint", a_dims)
        permutation = integers("permutation", [*range(rank - 2), rank - 1, rank - 2])
        nodes.append(operation(model, OP.TRANSPOSE, [original, permutation], [lhs]))

    count = math.prod(b_dims[:-2])
    if count == 1:
        result = out if a_dims[:-2] == batch else tensor("dense", (*a_dims[:-2], rows, cols))
        dense(lhs, result, 0)
        if result != out:
            nodes.append(_reshape(model, graph, tag, result, out, y_dims))
        return nodes, count

    # Group output batches by RHS matrix. Each FC can process all LHS
    # matrices in its group in one call, including broadcast LHS batches.
    right_batch = (1,) * (len(batch) - len(b_dims) + 2) + b_dims[:-2]
    order = sorted(range(len(batch)), key=lambda axis: right_batch[axis] == 1)
    a_count = math.prod(a_dims[:-2])
    grouped = np.broadcast_to(np.arange(a_count).reshape(a_dims[:-2]), batch).transpose(order).reshape(count, -1)
    flat_dims = (a_count, rows, depth)
    if a_dims != flat_dims:
        flattened = tensor("lhs_batches", flat_dims)
        nodes.append(_reshape(model, graph, tag, lhs, flattened, flat_dims))
        lhs = flattened
    outputs = []
    for index, indices in enumerate(grouped):
        part = tensor(f"lhs_{index}", (indices.size, rows, depth))
        selected = integers(f"indices_{index}", indices)
        nodes.append(operation(model, OP.GATHER, [lhs, selected], [part], schema.GatherOptionsT(axis=0)))
        result = tensor(f"dense_{index}", (indices.size, rows, cols))
        dense(part, result, index)
        outputs.append(result)
    total = math.prod(batch)
    reverse = np.argsort(np.arange(total).reshape(batch).transpose(order).reshape(-1))
    reorder = not np.array_equal(reverse, np.arange(total))
    joined_dims = (total, rows, cols)
    joined = out if joined_dims == y_dims and not reorder else tensor("joined", joined_dims)
    nodes.append(operation(model, OP.CONCATENATION, outputs, [joined], schema.ConcatenationOptionsT(axis=0)))
    if reorder:
        ordered = out if joined_dims == y_dims else tensor("ordered", joined_dims)
        nodes.append(operation(model, OP.GATHER, [joined, integers("batch_order", reverse)], [ordered],
                               schema.GatherOptionsT(axis=0)))
        joined = ordered
    if joined != out:
        nodes.append(_reshape(model, graph, tag, joined, out, y_dims))
    return nodes, count


def fully_connect(src, dst):
    source = Model(src)
    model = source.model
    _check_sidecars(model)
    matmuls = dense = 0
    weight_buffers, discarded = {}, set()
    with staging(dst, [src]) as temporary:
        for gi, graph in enumerate(model.subgraphs):
            selected = dict(constant_matmuls(model, graph))
            operators, originals = [], set()
            for oi, op in enumerate(graph.operators):
                if oi not in selected:
                    operators.append(op)
                    continue
                tag = name(graph.tensors[op.outputs[0]].name) or f"graph_{gi}_node_{oi}"
                nodes, count = _fc_nodes(model, graph, op, tag, weight_buffers)
                operators.extend(nodes)
                originals.add(int(op.inputs[1]))
                matmuls += 1
                dense += count
            graph.operators = operators
            used = set(items(graph.outputs))
            used.update(i for op in operators for i in (*items(op.inputs), *items(op.intermediates)))
            for index in originals - used:
                tensor = graph.tensors[index]
                discarded.add(tensor.buffer)
                tensor.buffer = 0
        if not matmuls:
            raise Error("Choose a model with a BATCH_MATMUL whose RHS is constant")
        storage(model, discarded)
        output = write_verified(temporary, model, source.archive())
        verify(Model(src), output, command="fc", reference=True)
    return {"matmuls": matmuls, "dense": dense, "bytes": len(output.data)}


def sum_means(model, graph):
    """Yield (sum, scale) index pairs where SUM(x, axes) * constant is the mean of x, as in an exported GroupNorm."""
    readers = defaultdict(list)
    for index, op in enumerate(graph.operators):
        for tensor in items(op.inputs):
            readers[tensor].append(index)
    for index, op in enumerate(graph.operators):
        if op_name(model, op) != "SUM" or len(op.inputs) != 2 or op.outputs[0] in items(graph.outputs):
            continue
        after = readers[op.outputs[0]]
        source, axes = graph.tensors[op.inputs[0]], constant(model, graph.tensors[op.inputs[1]])
        if len(after) != 1 or not axes or not fixed(source) or source.type != TYPE.FLOAT32:
            continue
        scale = graph.operators[after[0]]
        if op_name(model, scale) != "MUL" or getattr(scale.builtinOptions, "fusedActivationFunction", 0):
            continue
        other = [i for i in items(scale.inputs) if i != op.outputs[0]]
        if len(other) != 1 or graph.tensors[other[0]].type != TYPE.FLOAT32 or not constant(model, graph.tensors[other[0]]):
            continue
        factor = np.frombuffer(bytes(model.buffers[graph.tensors[other[0]].buffer].data), "<f4")
        count = math.prod(shape(source)[i] for i in _sum_axes(model, graph, op))
        if factor.size == 1 and abs(float(factor[0]) * count - 1) < 1e-5:
            yield index, after[0]


def _sum_axes(model, graph, op):
    tensor = graph.tensors[op.inputs[1]]
    values = np.frombuffer(bytes(model.buffers[tensor.buffer].data), "<i4" if tensor.type == TYPE.INT32 else "<i8")
    return {int(i) % len(shape(graph.tensors[op.inputs[0]])) for i in values}


def mean(src, dst):
    """Replace a SUM scaled by one over its count with a MEAN.

    A sum over a whole feature map passes 65,504 long before its mean does, and one over the count can fall below
    the smallest normal float16 (6.1e-5). Neither value exists after this rewrite.
    """
    source = Model(src)
    model = source.model
    _check_sidecars(model)
    with staging(dst, [src]) as temporary:
        count = 0
        for graph in model.subgraphs:
            selected = dict(sum_means(model, graph))
            dropped, operators = set(selected.values()), []
            for index, op in enumerate(graph.operators):
                if index in dropped:
                    continue
                if index not in selected:
                    operators.append(op)
                    continue
                keep = bool(op.builtinOptions and op.builtinOptions.keepDims)
                final = int(graph.operators[selected[index]].outputs[0])
                operators.append(operation(model, OP.MEAN, list(op.inputs), [final], schema.ReducerOptionsT(keepDims=keep)))
                count += 1
            graph.operators = operators
        if not count:
            raise Error("Choose a model with a SUM that a constant turns into a mean")
        result = write_verified(temporary, model, source.archive())
        verify(Model(src), result, reference=True)
    return {"means": count, "bytes": len(result.data)}

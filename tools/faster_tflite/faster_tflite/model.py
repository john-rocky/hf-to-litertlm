"""TFLite graph and streaming, verified FlatBuffer output."""

import hashlib
import mmap
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import struct
import tempfile
import zipfile

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils as flatbuffer

OP = schema.BuiltinOperator
TYPE = schema.TensorType
OP_NAMES = {value: name for name, value in vars(OP).items() if name.isupper()}
TYPE_NAMES = {value: name for name, value in vars(TYPE).items() if name.isupper()}
PRECISION_KEY = "reduced_precision_support"
CPU16_VALUE = b"fp16accfp16"
SMALL_TYPES = {getattr(TYPE, k) for k in ("INT8", "UINT8", "INT4", "INT2") if hasattr(TYPE, k)}


class Error(ValueError):
    """An input or transformation that the tool cannot handle safely."""


def items(vector):
    return () if vector is None else vector


def name(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")


def code(opcode):
    return max(opcode.builtinCode, opcode.deprecatedBuiltinCode)


def op_name(model, op):
    opcode = model.operatorCodes[op.opcodeIndex]
    return (name(opcode.customCode) or "CUSTOM") if code(opcode) == OP.CUSTOM else OP_NAMES.get(code(opcode), str(code(opcode)))


def shape(tensor):
    return tuple(int(size) for size in items(tensor.shape))


def fixed(tensor):
    return tensor.shape is not None and all(dim >= 0 for dim in shape(tensor)) and all(
        dim >= 0 for dim in items(tensor.shapeSignature)
    )


def opcode_index(model, builtin, version=1):
    for index, entry in enumerate(model.operatorCodes):
        if code(entry) == builtin and entry.version == version:
            return index
    model.operatorCodes.append(schema.OperatorCodeT(
        builtinCode=builtin, deprecatedBuiltinCode=min(builtin, 127), version=version
    ))
    return len(model.operatorCodes) - 1


def operation(model, builtin, inputs, outputs, options=None, version=1):
    op = schema.OperatorT(opcodeIndex=opcode_index(model, builtin, version), inputs=inputs, outputs=outputs)
    if options is not None:
        op.builtinOptions = options
        op.builtinOptionsType = getattr(schema.BuiltinOptions, type(options).__name__[:-1])
    return op


def append_tensor(graph, tag, tensor_type, dimensions, buffer=0):
    graph.tensors.append(schema.TensorT(
        name=tag.encode(), type=tensor_type, shape=list(dimensions), hasRank=True, buffer=buffer
    ))
    return len(graph.tensors) - 1


def append_buffer(model, value):
    model.buffers.append(schema.BufferT(data=np.asarray(value).reshape(-1).view(np.uint8)))
    return len(model.buffers) - 1


def has_cpu16(model):
    for entry in items(model.metadata):
        if name(entry.name) == PRECISION_KEY and 0 < entry.buffer < len(model.buffers):
            data = model.buffers[entry.buffer].data
            if payload_size(data) == len(CPU16_VALUE) and bytes(data) == CPU16_VALUE:
                return True
    return False


# Activation input port. TRANSPOSE_CONV takes the output shape first.
HYBRID = {OP.FULLY_CONNECTED: 0, OP.CONV_2D: 0, OP.DEPTHWISE_CONV_2D: 0, OP.BATCH_MATMUL: 0, OP.TRANSPOSE_CONV: 2}
NO_PAIR = ("8-bit weights and 16-bit floats do not go together on an ARM CPU. "
           "LiteRT 2.5.0 can then give wrong answers, sometimes others in the next run")
FUSED_ATTENTION = "odml.scaled_dot_product_attention"
NO_FUSED = f"LiteRT 2.5.0 can not open attention in one step ({FUSED_ATTENTION}) in 16-bit floats on an ARM CPU"


_MOVES = {OP.RESHAPE, OP.TRANSPOSE, OP.SQUEEZE, OP.EXPAND_DIMS, OP.SLICE, OP.STRIDED_SLICE,
          OP.SPLIT, OP.SPLIT_V, OP.CONCATENATION, OP.PACK, OP.UNPACK, OP.GATHER, OP.GATHER_ND,
          OP.PAD, OP.PADV2, OP.BROADCAST_TO, OP.TILE}


def fused_attention(model):
    return any(code(model.operatorCodes[op.opcodeIndex]) == OP.STABLEHLO_COMPOSITE and op.builtinOptions2 is not None
               and name(getattr(op.builtinOptions2, "name", None)) == FUSED_ATTENTION
               for graph in model.subgraphs for op in items(graph.operators))


def small_weights(model):
    """Follow small constant values through rearrangements and call boundaries."""
    from .transforms import subgraph_references

    small = [{i for i, t in enumerate(graph.tensors) if t.type in SMALL_TYPES and not t.isVariable
              and i not in items(graph.inputs) and (payload_size(model.buffers[t.buffer].data) or t.externalBuffer)}
             for graph in model.subgraphs]
    if not any(small):
        return False
    # Callees need not follow callers in the file. Propagate until no new
    # tensor carries a weight, including across loop back edges.
    previous = -1
    while previous != (count := sum(map(len, small))):
        previous = count
        for graph, known in zip(model.subgraphs, small):
            for op in graph.operators:
                kind = code(model.operatorCodes[op.opcodeIndex])
                ins, outs = list(items(op.inputs)), items(op.outputs)
                for number in subgraph_references(op):
                    if not 0 <= number < len(model.subgraphs):
                        raise Error("Provide valid operator subgraph indices")
                    body = model.subgraphs[number]
                    args = ins[1:] if kind == OP.IF else ins
                    small[number].update(j for i, j in zip(args, items(body.inputs)) if i in known)
                    if kind in (OP.WHILE, OP.STABLEHLO_WHILE):
                        if number != (op.builtinOptions or op.builtinOptions2).bodySubgraphIndex:
                            continue
                        known.update(i for i, j in zip(args, items(body.outputs)) if j in small[number])
                    known.update(i for i, j in zip(outs, items(body.outputs)) if j in small[number])
                if not known.intersection(ins):
                    continue
                if kind in _MOVES or kind == OP.DEQUANTIZE:
                    # SPLIT has its axis first. Other shape and index operands
                    # do not contribute weight values.
                    data = ins if kind in (OP.CONCATENATION, OP.PACK) else [ins[1 if kind == OP.SPLIT else 0]]
                    if known.intersection(data):
                        known.update(i for i in outs if i >= 0)
                    continue
                port = HYBRID.get(kind)
                if port is not None and graph.tensors[ins[port]].type in (TYPE.FLOAT32, TYPE.FLOAT16):
                    return True
                if (any(graph.tensors[i].type in (TYPE.FLOAT16, TYPE.FLOAT32) for i in known.intersection(ins))
                        and any(graph.tensors[i].type in (TYPE.FLOAT16, TYPE.FLOAT32) for i in outs)):
                    return True
    return False


def mark_cpu16(source, path):
    model = source.model
    old = {e.buffer for e in items(model.metadata) if name(e.name) == PRECISION_KEY}
    model.metadata = [e for e in items(model.metadata) if name(e.name) != PRECISION_KEY]
    # A previous metadata buffer may also hold a tensor or another entry.
    unused = {i for i in old if 0 < i < len(model.buffers)} - _used_buffers(model)
    value = np.frombuffer(CPU16_VALUE, np.uint8)
    if unused:
        index = min(unused)
        model.buffers[index] = schema.BufferT(data=value)
        for i in unused - {index}:
            model.buffers[i] = schema.BufferT()
    else:
        index = append_buffer(model, value)
    packed = schema.Model.GetRootAs(source.data)
    inline = {e.buffer for e in model.metadata if e.buffer < packed.BuffersLength()
              and packed.Buffers(e.buffer).DataLength()}
    model.metadata.append(schema.MetadataT(name=PRECISION_KEY.encode(), buffer=index))
    output = write_verified(path, model, source.archive(), inline_buffers=inline)
    if not has_cpu16(output.model):
        raise Error("The cpu16 metadata did not verify")
    return output


@dataclass(frozen=True)
class Signature:
    key: str
    graph: int
    inputs: dict[str, int]
    outputs: dict[str, int]
    named: bool = True


def signatures(model):
    result = {}
    for entry in items(model.signatureDefs):
        key = name(entry.signatureKey)
        if not key or key in result:
            raise Error("Export the model with unique nonempty signature names")
        result[key] = Signature(
            key, entry.subgraphIndex,
            {name(t.name): t.tensorIndex for t in items(entry.inputs)},
            {name(t.name): t.tensorIndex for t in items(entry.outputs)},
        )
    if not result:
        graph = model.subgraphs[0]

        def tensor_names(indices):
            names = [name(graph.tensors[i].name) for i in indices]
            counts = {label: names.count(label) for label in set(names)}
            return {
                label if label and counts[label] == 1 and label not in {f"#{j}" for j in indices}
                else f"#{index}": int(index)
                for label, index in zip(names, indices)
            }

        result["default"] = Signature("default", 0, tensor_names(items(graph.inputs)),
                                      tensor_names(items(graph.outputs)), named=False)
    return result


class Model:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self.data) < 8 or self.data[4:8] != b"TFL3":
            raise Error(f"Provide a TFLite FlatBuffer for {self.path}")
        try:
            self.model = flatbuffer.convert_bytearray_to_object(self.data)
            if self.model.version != 3 or not self.model.subgraphs or not self.model.buffers:
                raise Error("Export a TFLite version 3 model with at least one subgraph and buffer")
            self.model.operatorCodes = list(items(self.model.operatorCodes))
            for buffer in self.model.buffers:
                buffer.data = self._payload(buffer.data, buffer.offset, buffer.size)
                buffer.offset = buffer.size = 0
            for graph in self.model.subgraphs:
                graph.operators = list(items(graph.operators))
                graph.tensors = list(items(graph.tensors))
                for op in graph.operators:
                    op.customOptions = self._payload(op.customOptions, op.largeCustomOptionsOffset,
                                                     op.largeCustomOptionsSize)
                    op.largeCustomOptionsOffset = op.largeCustomOptionsSize = 0
            self.signatures = signatures(self.model)
            self._validate()
        except (IndexError, TypeError, struct.error, OverflowError) as error:
            raise Error(f"Provide a complete TFLite model for {self.path} ({error})") from error

    def _payload(self, inline, offset, size):
        if offset or size:
            if inline is not None and len(inline) or offset < 8 or not size or offset + size > len(self.data):
                raise Error("Provide a model with valid external buffer offsets and sizes")
            return np.frombuffer(self.data, dtype=np.uint8, count=size, offset=offset)
        return inline

    def _validate(self):
        for graph in self.model.subgraphs:
            count = len(graph.tensors)
            for tensor in graph.tensors:
                if not 0 <= tensor.buffer < len(self.model.buffers):
                    raise Error("Provide a model with valid tensor buffer indices")
            for op in graph.operators:
                if not 0 <= op.opcodeIndex < len(self.model.operatorCodes):
                    raise Error("Provide a model with valid operator codes")
                if any(not -1 <= i < count for side in (op.inputs, op.outputs, op.intermediates)
                       for i in items(side)):
                    raise Error("Provide a model with valid operator tensor indices")
            if any(not 0 <= i < count for i in [*items(graph.inputs), *items(graph.outputs)]):
                raise Error("Provide a model with valid graph inputs and outputs")
        if payload_size(self.model.buffers[0].data):
            raise Error("Provide a model with an empty buffer zero")
        for signature in self.signatures.values():
            if not 0 <= signature.graph < len(self.model.subgraphs):
                raise Error("Provide a model with valid signature subgraph indices")
            graph = self.model.subgraphs[signature.graph]
            for mapping, expected in ((signature.inputs, graph.inputs), (signature.outputs, graph.outputs)):
                if "" in mapping or set(mapping.values()) != set(items(expected)):
                    raise Error(f"Export a complete input and output mapping for signature {signature.key}")

    def archive(self):
        """Return the appended ZIP of TFLite associated files, when present."""
        try:
            with zipfile.ZipFile(self.path) as archive:
                files = archive.infolist()
                if files:
                    return np.frombuffer(self.data, np.uint8, offset=min(f.header_offset for f in files))
        except zipfile.BadZipFile:
            pass
        return None


def payload_size(data):
    return 0 if data is None else len(data)


def digest(data):
    return hashlib.sha256(data).digest()


def equal_payloads(left, right):
    """Compare arbitrary-sized byte buffers with bounded temporary memory."""
    if len(left) != len(right):
        return False
    a, b = np.frombuffer(left, np.uint8), np.frombuffer(right, np.uint8)
    chunk = 1 << 22
    return all(np.array_equal(a[i:i + chunk], b[i:i + chunk]) for i in range(0, a.size, chunk))


class Buffers:
    """Index payloads by size and digest, with byte comparison on a digest match."""

    def __init__(self):
        self.entries = {}

    def add(self, data, index):
        candidates = self.entries.setdefault((len(data), digest(data)), [])
        for previous, value in candidates:
            if equal_payloads(data, previous):
                return value
        candidates.append((data, index))
        return index


def _used_buffers(model):
    used = {tensor.buffer for graph in model.subgraphs for tensor in graph.tensors}
    used.update(entry.buffer for entry in items(model.metadata))
    used.update(items(model.metadataBuffer))
    return used


def storage(model, omit):
    """Clear unreferenced buffers after a rewrite while retaining buffer indices."""
    for index in omit - _used_buffers(model):
        model.buffers[index] = schema.BufferT()


def ensure_destination(destination, sources):
    destination = Path(destination)
    if not destination.parent.is_dir():
        raise Error(f"Create the output directory {destination.parent}")
    for source in sources:
        source = Path(source)
        if destination.resolve() == source.resolve() or (
            destination.exists() and source.exists() and destination.samefile(source)
        ):
            raise Error(f"Choose an output path different from source {source}")
    if destination.exists() or destination.is_symlink():
        raise Error(f"Choose a new output path because {destination} already exists")


def publish(temporary, destination):
    """Give a synced file its final name without replacing an existing file."""
    try:
        os.link(temporary, destination)
    except FileExistsError as error:
        raise Error(f"Choose a new output path because {destination} already exists") from error


def unchecked_path(destination):
    path = Path(destination)
    return path.with_name(f"{path.stem}.unchecked{path.suffix}")


@contextmanager
def staging(destination, sources=(), *, undecided=None):
    """Publish a verified sibling file atomically and without clobbering."""
    destination = Path(destination)
    ensure_destination(destination, sources)
    with tempfile.TemporaryDirectory(prefix=".write-", dir=destination.parent) as directory:
        temporary = Path(directory) / f"output{destination.suffix}"
        temporary.touch(exist_ok=False)
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        if undecided:
            destination = unchecked_path(destination)
            ensure_destination(destination, sources)
        publish(temporary, destination)


def _align(offset):
    return (offset + 15) & ~15


def _header_and_payloads(model, inline_buffers=()):
    # FlatBufferModel::ReadAllMetadata reads Buffer.data, ignoring external offsets.
    inline = set(inline_buffers)
    inline.update(e.buffer for e in items(model.metadata) if name(e.name) == PRECISION_KEY)
    buffers = [(index, buf, buf.data) for index, buf in enumerate(model.buffers)
               if index not in inline and payload_size(buf.data)]
    custom = [(si, oi, op, op.customOptions) for si, graph in enumerate(model.subgraphs)
              for oi, op in enumerate(graph.operators) if payload_size(op.customOptions)]
    try:
        for _, buf, _ in buffers:
            buf.data, buf.offset, buf.size = None, 1, 1
        for _, _, op, _ in custom:
            op.customOptions, op.largeCustomOptionsOffset, op.largeCustomOptionsSize = None, 1, 1
        header = flatbuffer.convert_object_to_bytearray(model)
    finally:
        for _, buf, data in buffers:
            buf.data, buf.offset, buf.size = data, 0, 0
        for _, _, op, data in custom:
            op.customOptions, op.largeCustomOptionsOffset, op.largeCustomOptionsSize = data, 0, 0
    packed = schema.Model.GetRootAs(header)
    offset = _align(len(header))
    payloads = []
    for index, _, data in buffers:
        flatbuffer.update_packed_buffer(packed.Buffers(index), offset=offset, size=len(data))
        payloads.append((offset, data))
        offset = _align(offset + len(data))
    for si, oi, _, data in custom:
        table = packed.Subgraphs(si).Operators(oi)._tab
        struct.pack_into("<Q", header, table.Pos + table.Offset(22), offset)
        struct.pack_into("<Q", header, table.Pos + table.Offset(24), len(data))
        payloads.append((offset, data))
        offset = _align(offset + len(data))
    return header, payloads, offset


def write_verified(path, model, archive=None, *, inline_buffers=()):
    """Write a small header and aligned external payloads, then check every byte."""
    from .accept import compatible
    compatible(model)
    header, payloads, end = _header_and_payloads(model, inline_buffers)
    if payload_size(archive):
        payloads.append((end, archive))
        end += len(archive)
    with path.open("wb") as stream:
        stream.write(header)
        hashes = {}
        for offset, data in payloads:
            stream.write(b"\0" * (offset - stream.tell()))
            if hasattr(data, "chunks"):
                checksum = hashlib.sha256()
                for chunk in data.chunks():
                    stream.write(chunk)
                    checksum.update(chunk)
                hashes[offset] = checksum.digest()
            else:
                stream.write(data)
        stream.write(b"\0" * (end - stream.tell()))
    output = Model(path)
    if len(output.data) != end or output.data[:len(header)] != header:
        raise Error("Retry the write because the output header did not verify")
    for offset, data in payloads:
        actual = memoryview(output.data)[offset:offset + len(data)]
        if not (digest(actual) == hashes[offset] if offset in hashes else equal_payloads(actual, data)):
            raise Error("Retry the write because an output payload did not verify")
    if output.signatures != signatures(model):
        raise Error("Retry the write because output signatures did not verify")
    if payload_size(archive) and not payload_size(output.archive()):
        raise Error("Provide a model whose associated files can be relocated")
    return output

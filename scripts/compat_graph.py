"""Read the operand metadata missing from edge-compat's output-side node signature."""

import struct
from collections import defaultdict
from dataclasses import dataclass

from flatbuffers import number_types as N
from flatbuffers.table import Table
from litert_compat.fix.loader import UnsupportedModelError, _read_options
from litert_compat.parser.reader import _scalar, _string, _table_vector, parse_tflite


@dataclass(frozen=True)
class Operand:
    index: int
    dtype: str
    shape: tuple | None
    storage: str
    scales: int
    quant_axis: int
    small_data: bytes | None

    @property
    def constant(self):
        return self.storage in ("constant", "external")

    @property
    def runtime(self):
        return self.storage == "runtime"

    @property
    def rank(self):
        return None if self.shape is None else len(self.shape)

    @property
    def fixed(self):
        return self.shape is not None and all(d > 0 for d in self.shape)

    def describe(self):
        detail = dict(tensor=self.index, dtype=self.dtype, shape=self.shape, storage=self.storage)
        if self.scales:
            detail.update(scale_count=self.scales, quantized_dimension=self.quant_axis)
        return detail


@dataclass
class Operation:
    node: object
    inputs: tuple
    outputs: tuple
    options: object
    composite: str | None
    producers: dict
    consumers: dict

    def feeds(self, op):
        return any(n.node.op == op for t in self.outputs for n in self.consumers[t.index])


def child(tab, slot):
    offset = tab.Offset(slot)
    if offset:
        return Table(tab.Bytes, tab.Indirect(tab.Pos + offset))
    return None


def small_buffer(tab):
    # Shape, padding and permutation literals only. Never materialize weight arrays.
    o = tab.Offset(4)
    if o and tab.VectorLen(o):
        start, size = tab.Vector(o), tab.VectorLen(o)
    else:
        start = _scalar(tab, 6, N.Uint64Flags, 0)
        size = _scalar(tab, 8, N.Uint64Flags, 0)
        if start <= 1:
            return None
    if 0 < size <= 128 and start + size <= len(tab.Bytes):
        return bytes(tab.Bytes[start:start + size])
    return None


def read_graphs(payload):
    model = parse_tflite(payload)
    root = Table(payload, struct.unpack_from("<I", payload)[0])
    buffers = _table_vector(root, 12)
    groups = _table_vector(root, 20)  # Model.external_buffer_groups
    external = set()
    for ref in _table_vector(root, 22):  # Model.external_buffers, keyed by id
        group = _scalar(ref, 6, N.Uint32Flags, 0)
        if (group < len(groups)
                and _scalar(ref, 10, N.Uint64Flags, 0) > 0):
            external.add(_scalar(ref, 4, N.Uint32Flags, 0))

    # A public SignatureDef key can differ from the internal SubGraph.name.
    signatures = {}
    for sig in _table_vector(root, 18):  # Model.signature_defs
        signatures.setdefault(_scalar(sig, 12, N.Uint32Flags, 0), _string(sig, 8))

    result = []
    for graph, table in zip(model.subgraphs, _table_vector(root, 8)):
        runtime = set(graph.inputs)
        runtime.update(t for node in graph.nodes for t in node.outputs)
        operands = []
        for t, raw in zip(graph.tensors, _table_vector(table, 4)):
            ext = _scalar(raw, 24, N.Uint32Flags, 0)  # Tensor.external_buffer
            storage = "unknown"
            data = None
            if t.index in runtime or _scalar(raw, 14, N.BoolFlags, 0):
                storage = "runtime"
            elif ext:
                storage = "external" if ext in external else "unknown"
            elif t.is_constant:
                storage = "constant"
                data = small_buffer(buffers[_scalar(raw, 8, N.Uint32Flags, 0)])
            quant = child(raw, 12)
            scale = quant.Offset(8) if quant else 0
            shape = t.shape_signature if t.shape_signature is not None else t.shape
            if shape is None and _scalar(raw, 20, N.BoolFlags, 0):
                shape = ()
            operands.append(Operand(t.index, t.dtype, shape, storage,
                                    quant.VectorLen(scale) if scale else 0,
                                    _scalar(quant, 16, N.Int32Flags, 0) if quant else 0, data))
        producers, consumers = {}, defaultdict(list)
        operations = []
        for node, raw in zip(graph.nodes, _table_vector(table, 10)):
            composite = None
            if node.op == "STABLEHLO_COMPOSITE" and _scalar(raw, 26, N.Uint8Flags, 0) == 21:
                options = child(raw, 28)
                if options:
                    composite = _string(options, 4)
            try:
                options = _read_options(raw, node.op, "operator")
            except UnsupportedModelError:
                options = "unrecognized"  # A probe with known options cannot match.
            op = Operation(node, tuple(operands[i] for i in node.inputs),
                           tuple(operands[i] for i in node.outputs), options, composite, producers, consumers)
            operations.append(op)
            for t in node.outputs:
                producers[t] = op
            for t in node.inputs:
                consumers[t].append(op)
        result.append((graph, signatures.get(graph.index), operations))
    return result

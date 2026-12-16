"""Check the exported decoder for lower-rank forms that can affect LiteRT GPU execution.

The checks cover lower-rank binary ops with constants, padding, quantized fully
connected ops, and batched matrix multiplication. The check reads the TFLite
graph and reports the operator sites that need review.
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import flatbuffers
    from flatbuffers import number_types as N
    from flatbuffers.table import Table
except ImportError:  # pragma: no cover
    sys.stderr.write("rank3_prelint: `pip install flatbuffers` (pure python) is required\n")
    raise

# --------------------------------------------------------------------------------------
# TFLite schema vocabulary (public enums, tensorflow/lite/schema/schema.fbs; append-only).
# --------------------------------------------------------------------------------------
BUILTIN_OPERATORS = {
    0: "ADD",
    6: "DEQUANTIZE",
    9: "FULLY_CONNECTED",
    18: "MUL",
    34: "PAD",
    41: "SUB",
    42: "DIV",
    55: "MAXIMUM",
    57: "MINIMUM",
    60: "PADV2",
    99: "SQUARED_DIFFERENCE",
    100: "MIRROR_PAD",
    126: "BATCH_MATMUL",
}
TENSOR_TYPES = {
    2: "INT32",
    3: "UINT8",
    4: "INT64",
    9: "INT8",
    17: "INT4",
    19: "INT2",
    20: "UINT4",
}

FILE_IDENTIFIER = b"TFL3"
# vtable slot n lives at voffset 4 + 2n (schema field order).
_MODEL_OPERATOR_CODES, _MODEL_SUBGRAPHS, _MODEL_BUFFERS = 6, 8, 12
_BUFFER_DATA, _BUFFER_OFFSET, _BUFFER_SIZE = 4, 6, 8
_OPCODE_DEPRECATED_BUILTIN, _OPCODE_BUILTIN = 4, 10
_SUBGRAPH_TENSORS, _SUBGRAPH_OPERATORS = 4, 10
_OPERATOR_OPCODE_INDEX, _OPERATOR_INPUTS, _OPERATOR_OUTPUTS = 4, 6, 8
_TENSOR_SHAPE, _TENSOR_TYPE, _TENSOR_BUFFER, _TENSOR_SHAPE_SIGNATURE = 4, 6, 8, 18


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class Tensor:
    index: int
    dtype: str
    shape: tuple[int, ...] | None
    is_constant: bool
    buffer: int

    @property
    def rank(self) -> int | None:
        return None if self.shape is None else len(self.shape)

    @property
    def numel_known(self) -> bool:
        return self.shape is not None and all(d >= 0 for d in self.shape)

@dataclass(frozen=True)
class Op:
    index: int
    name: str
    inputs: tuple[int, ...]   # -1 (optional, absent) removed
    outputs: tuple[int, ...]


@dataclass(frozen=True)
class Subgraph:
    index: int
    tensors: tuple[Tensor, ...]
    ops: tuple[Op, ...]


@dataclass(frozen=True)
class Model:
    subgraphs: tuple[Subgraph, ...]
    buffers: tuple[bytes | None, ...]  # bytes for data-bearing buffers we could read, else None


def _i32v(tab: Table, vo: int) -> tuple[int, ...] | None:
    o = tab.Offset(vo)
    if o == 0:
        return None
    start = tab.Vector(o)
    return tuple(tab.Get(N.Int32Flags, start + 4 * i) for i in range(tab.VectorLen(o)))


def _tables(tab: Table, vo: int) -> list[Table]:
    o = tab.Offset(vo)
    if o == 0:
        return []
    return [Table(tab.Bytes, tab.Indirect(tab.Vector(o) + 4 * i)) for i in range(tab.VectorLen(o))]


def _scalar(tab: Table, vo: int, flags, default: int) -> int:
    o = tab.Offset(vo)
    return default if o == 0 else int(tab.Get(flags, o + tab.Pos))


def _buffer_bytes(tab: Table, data: bytes) -> bytes | None:
    """Inline `data` vector, or the appended (offset, size) region of newer converters."""
    o = tab.Offset(_BUFFER_DATA)
    if o != 0 and tab.VectorLen(o) > 0:
        start = tab.Vector(o)
        return bytes(tab.Bytes[start:start + tab.VectorLen(o)])
    size = _scalar(tab, _BUFFER_SIZE, N.Uint64Flags, 0)
    off = _scalar(tab, _BUFFER_OFFSET, N.Uint64Flags, 0)
    if size > 0 and off > 1 and off + size <= len(data):
        return bytes(data[off:off + size])
    return None


def parse(path: Path) -> Model:
    data = path.read_bytes()
    if len(data) < 8 or data[4:8] != FILE_IDENTIFIER:
        raise ParseError(f"{path}: not a TFLite flatbuffer (identifier {data[4:8]!r})")
    root = flatbuffers.encode.Get(flatbuffers.packer.uoffset, data, 0)
    model = Table(data, root)
    opcodes = []
    for t in _tables(model, _MODEL_OPERATOR_CODES):
        code = max(_scalar(t, _OPCODE_DEPRECATED_BUILTIN, N.Int8Flags, 0),
                   _scalar(t, _OPCODE_BUILTIN, N.Int32Flags, 0))
        opcodes.append(BUILTIN_OPERATORS.get(code, f"BUILTIN_{code}"))
    buffers = tuple(_buffer_bytes(t, data) for t in _tables(model, _MODEL_BUFFERS))
    subgraphs = []
    for si, st in enumerate(_tables(model, _MODEL_SUBGRAPHS)):
        tensors = []
        for ti, tt in enumerate(_tables(st, _SUBGRAPH_TENSORS)):
            buf = _scalar(tt, _TENSOR_BUFFER, N.Uint32Flags, 0)
            shape = _i32v(tt, _TENSOR_SHAPE)
            sig = _i32v(tt, _TENSOR_SHAPE_SIGNATURE)
            if sig is not None and shape is not None and len(sig) == len(shape):
                shape = tuple(-1 if s < 0 else d for s, d in zip(sig, shape))
            tensors.append(Tensor(
                index=ti,
                dtype=TENSOR_TYPES.get(_scalar(tt, _TENSOR_TYPE, N.Int8Flags, 0), "?"),
                shape=shape, is_constant=0 <= buf < len(buffers) and buffers[buf] is not None,
                buffer=buf))
        ops = []
        for oi, ot in enumerate(_tables(st, _SUBGRAPH_OPERATORS)):
            ci = _scalar(ot, _OPERATOR_OPCODE_INDEX, N.Uint32Flags, 0)
            if ci >= len(opcodes):
                raise ParseError(f"subgraph {si} op {oi}: opcode index {ci} out of range")
            ops.append(Op(index=oi, name=opcodes[ci],
                          inputs=tuple(i for i in (_i32v(ot, _OPERATOR_INPUTS) or ()) if i >= 0),
                          outputs=tuple(i for i in (_i32v(ot, _OPERATOR_OUTPUTS) or ()) if i >= 0)))
        subgraphs.append(Subgraph(index=si, tensors=tuple(tensors), ops=tuple(ops)))
    if not subgraphs:
        raise ParseError(f"{path}: no subgraphs")
    return Model(subgraphs=tuple(subgraphs), buffers=buffers)


ELEMENTWISE = {"ADD", "SUB", "MUL", "DIV", "SQUARED_DIFFERENCE", "MINIMUM", "MAXIMUM"}
PAD_OPS = {"PAD", "PADV2", "MIRROR_PAD"}
INT_WEIGHT_TYPES = {"INT8", "INT4", "INT2", "UINT4", "UINT8"}


def _paddings(model: Model, t: Tensor) -> list[tuple[int, int]] | None:
    """Decode a constant paddings tensor [rank,2] (int32 or int64)."""
    if not t.is_constant or t.shape is None or len(t.shape) != 2 or t.shape[1] != 2:
        return None
    raw = model.buffers[t.buffer]
    if raw is None:
        return None
    n = t.shape[0] * 2
    if t.dtype == "INT32" and len(raw) >= 4 * n:
        vals = struct.unpack_from(f"<{n}i", raw)
    elif t.dtype == "INT64" and len(raw) >= 8 * n:
        vals = struct.unpack_from(f"<{n}q", raw)
    else:
        return None
    return [(vals[2 * i], vals[2 * i + 1]) for i in range(t.shape[0])]


def lint_subgraph(model: Model, sg: Subgraph) -> list[tuple[Op, str]]:
    findings = []
    producer = {t: op for op in sg.ops for t in op.outputs}
    tensors = sg.tensors
    for op in sg.ops:
        ins = [tensors[i] for i in op.inputs]
        if any(t.rank is None for t in ins):
            continue

        if op.name in ELEMENTWISE and len(ins) == 2:
            a, b = ins
            ra, rb = a.rank, b.rank
            nonscalar = ra >= 1 and rb >= 1 and a.numel_known and b.numel_known
            any_constant = a.is_constant or b.is_constant
            if nonscalar and any_constant and ra != rb and max(ra, rb) <= 3:
                findings.append((op, "mixed-rank operands with a constant"))
            elif nonscalar and any_constant and ra == rb == 2 and not (a.is_constant and b.is_constant):
                findings.append((op, "rank-2 activation and rank-2 constant"))
        elif op.name in PAD_OPS and len(ins) >= 2:
            x, p = ins[:2]
            if 1 <= x.rank <= 3:
                pads = _paddings(model, p)
                if pads is None or any((lo or hi) and i != x.rank - 1 for i, (lo, hi) in enumerate(pads)):
                    findings.append((op, "rank at most 3 with padding outside the last axis or unknown padding"))
        elif op.name == "FULLY_CONNECTED" and len(ins) >= 2:
            x, w = ins[:2]
            wprod = producer.get(w.index)
            if wprod is not None and wprod.name == "DEQUANTIZE":
                src = tensors[wprod.inputs[0]] if wprod.inputs else None
                if src is not None and src.is_constant and src.dtype in INT_WEIGHT_TYPES:
                    findings.append((op, "explicitly dequantized integer weights"))
            elif w.is_constant and w.dtype in INT_WEIGHT_TYPES and x.rank <= 3:
                findings.append((op, "integer weights with activation rank at most 3"))
        elif op.name == "BATCH_MATMUL" and len(ins) == 2:
            a, b = ins
            if a.rank == 3 and b.rank == 3 and not a.is_constant and not b.is_constant:
                findings.append((op, "two rank-3 runtime operands"))
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--fail-on-findings", action="store_true")
    args = parser.parse_args()
    model = parse(args.model)
    count = 0
    for graph in model.subgraphs:
        for op, reason in lint_subgraph(model, graph):
            print(f"Subgraph {graph.index}, op {op.index} ({op.name}): {reason}")
            count += 1
    print(f"{args.model}: {count} lower-rank findings")
    return 3 if count and args.fail_on_findings else 0


if __name__ == "__main__":
    sys.exit(main())

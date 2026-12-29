"""Simulate half rounding at operator boundaries using float32 CPU kernels."""
from copy import copy
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from .model import (OP, TYPE, PRECISION_KEY, append_buffer, append_tensor, code,
                    items, name, operation, payload_size, schema as S, shape, storage, write_verified)
from .runtime import CpuRunner, NUMPY_TYPES
from .transforms import subgraph_references

NORMAL = 2.0 ** -14

# XNNPACK's f16-vrsqrt kernel for ARM refines an estimate y of 1/sqrt(x) by y * (3 - x*y*y) / 2. From x = 2**14 on,
# y*y is below NORMAL and becomes 0, so the answer is 1.5 times too large. Measured for every float16 on an M4 Max.
RSQRT_LIMIT = 2.0 ** 14
# In the same measurement SIN stayed within 0.002 below 900 and COS within 0.0011 below 440. Above, both can be off by 1 and more.
PERIOD_LIMITS = {OP.SIN: 900., OP.COS: 440.}


def native():
    return platform.machine().lower() in ("arm64", "aarch64")


def rounded(values, arm=True):
    # LiteRT 2.5.0 on M4 Max, measured with every intermediate exposed:
    # marked XNNPACK kernels flush half subnormals, including constant operands.
    with np.errstate(over="ignore", under="ignore"):
        half = np.asarray(values).astype(np.float16)
        if arm:
            half.view(np.uint16)[(half.view(np.uint16) & 0x7fff) < 0x400] = 0
        return half.astype(values.dtype)


# These only move already-rounded values or introduce exact zeros.
_COPY = {OP.RESHAPE, OP.SLICE, OP.STRIDED_SLICE, OP.TRANSPOSE, OP.SPLIT, OP.SPLIT_V,
         OP.CONCATENATION, OP.PAD, OP.TILE, OP.SQUEEZE, OP.EXPAND_DIMS, OP.GATHER,
         OP.PACK, OP.UNPACK, OP.NEG, OP.ABS, OP.MINIMUM, OP.MAXIMUM, OP.RELU}


def simulate(source, path, graph=None, *, reference=False, arm=True):
    """Build a scratch graph. Keep real float32 kernels (including MEAN and
    SUM accumulation), rounding and flushing once at each operator boundary.
    Original tensor numbers still address the rounded results for --tap.
    Reference mode only widens FLOAT16 RSQRT for the undelegated interpreter.
    With arm=False only round: keep half subnormals, and leave out the faults of the ARM kernels.
    """
    # Keep all indices intact for calls, including composite and nested bodies.
    if graph is not None and any(subgraph_references(op) for op in source.model.subgraphs[graph].operators):
        graph = None
    m = copy(source.model)
    m.metadata = [e for e in items(m.metadata) if name(e.name) != PRECISION_KEY]
    m.subgraphs = [copy(g) for g in m.subgraphs]
    m.operatorCodes = list(m.operatorCodes)
    m.buffers = list(m.buffers)
    constants = {}
    for number, g in enumerate(m.subgraphs):
        if graph is not None and graph != number:
            continue
        g.tensors = [copy(t) for t in g.tensors]
        nodes = []
        for t in (() if reference else g.tensors):
            data = m.buffers[t.buffer].data
            if t.type not in (TYPE.FLOAT32, TYPE.FLOAT16) or not payload_size(data):
                continue
            key = t.buffer, t.type
            if key not in constants:
                values = np.frombuffer(data, NUMPY_TYPES[t.type])
                constants[key] = append_buffer(m, rounded(values, arm))
            t.buffer = constants[key]
        if not reference:
            zero = append_tensor(g, "half/zero", TYPE.FLOAT32, (), append_buffer(m, np.float32(0)))
            tiny = append_tensor(g, "half/min", TYPE.FLOAT32, (), append_buffer(m, np.float32(NORMAL)))

        def temp(i, suffix, dtype=TYPE.FLOAT32):
            t = g.tensors[i]
            j = append_tensor(g, f"half/{i}/{suffix}", dtype, shape(t))
            g.tensors[j].shapeSignature = t.shapeSignature
            return j

        def scalar(value):
            return append_tensor(g, f"half/{value}", TYPE.FLOAT32, (), append_buffer(m, np.float32(value)))

        def misread(kind, x, raw):
            """Put the known error of the ARM kernel into the answer for operands beyond its range."""
            size, beyond, wrong = temp(raw, "size"), temp(raw, "beyond", TYPE.BOOL), temp(raw, "wrong")
            limit = RSQRT_LIMIT if kind == OP.RSQRT else PERIOD_LIMITS[kind]
            nodes.extend([operation(m, OP.ABS, [x], [size]), operation(m, OP.GREATER_EQUAL, [size, scalar(limit)], [beyond])])
            if kind == OP.RSQRT:
                bad = temp(raw, "bad")
                nodes.append(operation(m, OP.MUL, [raw, scalar(1.5)], [bad], S.MulOptionsT()))
            else:
                bad = scalar(np.nan)  # no fixed factor, so make the check fail
            nodes.append(operation(m, OP.SELECT_V2, [beyond, bad, raw], [wrong]))
            return wrong

        def cast(a, b):
            nodes.append(operation(m, OP.CAST, [a], [b], S.CastOptionsT(
                inDataType=g.tensors[a].type, outDataType=g.tensors[b].type)))

        for op in g.operators:
            node = copy(op)
            node.outputs = list(items(op.outputs))
            kind = code(m.operatorCodes[op.opcodeIndex])
            unary = kind == OP.RSQRT or kind in PERIOD_LIMITS
            # The plain CPU has no FLOAT16 RSQRT. Widen the scratch operation
            # and round back into the original tensor only after the correction.
            widen = unary and g.tensors[op.inputs[0]].type == TYPE.FLOAT16
            if widen and (not reference or kind == OP.RSQRT):
                wide = temp(op.inputs[0], "wide")
                cast(op.inputs[0], wide)
                node.inputs = [wide]
            nodes.append(node)
            if reference:
                if widen and kind == OP.RSQRT:
                    i, = node.outputs
                    node.outputs = [temp(i, "raw")]
                    cast(node.outputs[0], i)
                continue
            if kind in _COPY and not getattr(op.builtinOptions, "fusedActivationFunction", 0):
                continue
            for port, i in enumerate(node.outputs):
                t = g.tensors[i]
                if t.type not in (TYPE.FLOAT32, TYPE.FLOAT16):
                    continue
                if kind == OP.DEQUANTIZE and g.tensors[op.inputs[0]].type == TYPE.FLOAT16:
                    continue
                if not arm:
                    if t.type == TYPE.FLOAT32 or unary:
                        raw = node.outputs[port] = temp(i, "raw")
                        bits = temp(i, "bits", TYPE.FLOAT16) if t.type == TYPE.FLOAT32 else i
                        cast(raw, bits)
                        if bits != i:
                            cast(bits, i)
                    continue
                raw = node.outputs[port] = temp(i, "raw", TYPE.FLOAT32 if unary else t.type)
                if unary:
                    raw = misread(kind, int(node.inputs[0]), raw)
                f16 = raw if g.tensors[raw].type == TYPE.FLOAT16 else temp(i, "bits", TYPE.FLOAT16)
                if f16 != raw:
                    cast(raw, f16)
                value, absolute, small = temp(i, "value"), temp(i, "abs"), temp(i, "small", TYPE.BOOL)
                cast(f16, value)
                out = i if t.type == TYPE.FLOAT32 else temp(i, "flushed")
                nodes.extend([operation(m, OP.ABS, [value], [absolute]),
                              operation(m, OP.LESS, [absolute, tiny], [small]),
                              operation(m, OP.SELECT_V2, [small, zero, value], [out])])
                if out != i:
                    cast(out, i)
        g.operators = nodes
    # Standalone entry graphs need no other signatures in this temporary
    # interpreter. Avoid reserializing every other form for every check.
    if graph is not None and len(m.subgraphs) > 1:
        m.subgraphs = [m.subgraphs[graph]]
        m.signatureDefs = [copy(s) for s in items(m.signatureDefs) if s.subgraphIndex == graph]
        for s in m.signatureDefs:
            s.subgraphIndex = 0
        storage(m, set(range(1, len(m.buffers))))
    else:
        storage(m, {index for index, _ in constants})
    return write_verified(path, m)


class HalfRunner(CpuRunner):
    arm = True

    def invoke(self, values):
        super().invoke({k: rounded(v, self.arm) if v.dtype in (np.float32, np.float16) else v
                        for k, v in values.items()})

    def call(self, values):
        self.invoke(values)
        return {k: self.tensor(i) for k, i in self.signature.outputs.items()}


def runner(source, signature, *, reference=False, arm=True):
    with TemporaryDirectory() as work:
        model = simulate(source, Path(work) / "simulation.tflite", signature.graph, arm=arm)
        half = HalfRunner(model, model.signatures[signature.key], reference=reference)
        half.arm = arm
        return half

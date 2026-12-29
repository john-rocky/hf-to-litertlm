"""Float execution copies for hybrid kernels that otherwise round activations."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .model import (Error, HYBRID as _HYBRID, Model, OP, TYPE, code, items, payload_size, schema,
                    shape, storage, write_verified)
from .runtime import NUMPY_TYPES

_active = ContextVar("weight_copies", default=None)


def _parameter(model, graph, index):
    tensor = graph.tensors[index]
    data = model.buffers[tensor.buffer].data
    if not payload_size(data) or tensor.type not in NUMPY_TYPES:
        raise Error("Supply constant block quantization parameters")
    return np.frombuffer(data, NUMPY_TYPES[tensor.type]).reshape(shape(tensor))


class FloatWeights:
    """Lazy byte payload. Broadcast parameters are views, including for blocks."""

    def __init__(self, model, graph, tensor):
        self.raw = model.buffers[tensor.buffer].data
        self.packed = tensor.type == TYPE.INT4
        dims = shape(tensor)
        self.count = prod(dims)
        if len(self.raw) != ((self.count + 1) // 2 if self.packed else self.count):
            raise Error("Supply dense int8 or packed int4 weights")
        q = tensor.quantization
        axis = q.quantizedDimension
        block = q.details
        if isinstance(block, schema.BlockwiseQuantizationT):
            scales = _parameter(model, graph, block.scales)
            zeros = _parameter(model, graph, block.zeroPoints) if block.zeroPoints > 0 else np.array(0)
            sizes = list(items(block.blockShape))
            if not sizes:
                # Older files give a block size without a full block shape.
                # A shaped scale tensor also identifies the reduced axis.
                sizes = [1] * len(dims)
                if scales.ndim == len(dims):
                    reduced = [i for i, (n, k) in enumerate(zip(dims, scales.shape)) if n != k]
                    if len(reduced) == 1:
                        axis = reduced[0]
                sizes[axis] = block.blockSize
            if len(sizes) != len(dims) or any(b <= 0 or n % b for n, b in zip(dims, sizes)):
                raise Error("Supply a block size dividing each weight dimension")
            grid = tuple(n // b for n, b in zip(dims, sizes))
            view = tuple(v for pair in zip(grid, sizes) for v in pair)
            params = tuple(v for n in grid for v in (n, 1))
        else:
            scales = np.asarray(items(q.scale))
            zeros = np.asarray(items(q.zeroPoint)) if len(items(q.zeroPoint)) else np.array(0)
            view = dims
            params = tuple(n if j == axis else 1 for j, n in enumerate(dims))

        def expand(a):
            if a.size not in (1, prod(params)):
                raise Error("Supply one weight scale and zero point per channel or block")
            return np.broadcast_to(a.astype('<f4').reshape(params if a.size > 1 else ()), view)

        self.scales, self.zeros = expand(scales), expand(zeros)

    def __len__(self):
        return 4 * self.count

    def chunks(self):
        raw = np.frombuffer(self.raw, np.int8)
        for start in range(0, self.count, 1 << 20):
            end = min(start + (1 << 20), self.count)
            if self.packed:
                pairs = raw[start // 2:(end + 1) // 2]
                values = np.empty(2 * len(pairs), '<f4')
                values[::2] = (pairs << 4) >> 4
                values[1::2] = pairs >> 4
                values = values[:end-start]
            else:
                values = raw[start:end].astype('<f4')
            values -= self.zeros.flat[start:end]
            values *= self.scales.flat[start:end]
            yield values.view(np.uint8)


def _weight_port(model, op):
    kind = code(model.operatorCodes[op.opcodeIndex])
    if kind == OP.GATHER:
        return 0
    if kind in _HYBRID or kind == OP.EMBEDDING_LOOKUP:
        return 1
    return None


def _expand(source):
    model = source.model
    buffers, old = {}, set()
    for graph in model.subgraphs:
        tensors = graph.tensors
        users = {}
        for op in graph.operators:
            for i in items(op.inputs):
                users.setdefault(i, []).append(op)
        skip = set()
        converted = {}
        for op in graph.operators:
            kind = code(model.operatorCodes[op.opcodeIndex])
            pos = _weight_port(model, op)
            if pos is None:
                continue
            index = int(op.inputs[pos])
            t = tensors[index]
            if (t.type not in (TYPE.INT8, TYPE.INT4) or t.isVariable or not t.quantization
                    or not payload_size(model.buffers[t.buffer].data) or index in graph.inputs):
                continue
            out = int(op.outputs[0])
            if kind in _HYBRID and tensors[op.inputs[_HYBRID[kind]]].type != TYPE.FLOAT32:
                continue
            if tensors[out].type != TYPE.FLOAT32:
                consumers = users.get(out, [])
                if (kind in _HYBRID or out in graph.outputs or len(consumers) != 1
                        or code(model.operatorCodes[consumers[0].opcodeIndex]) != OP.DEQUANTIZE
                        or tensors[consumers[0].outputs[0]].type != TYPE.FLOAT32):
                    continue
                op.outputs = list(consumers[0].outputs)
                skip.add(id(consumers[0]))
            if index in converted:
                op.inputs = list(op.inputs)
                op.inputs[pos] = converted[index]
                continue
            q = t.quantization
            key = (t.buffer, t.type, shape(t), q.quantizedDimension,
                   np.asarray(items(q.scale)).tobytes(), np.asarray(items(q.zeroPoint)).tobytes(),
                   id(graph) if q.details else None, id(q.details))
            if key not in buffers:
                buffers[key] = len(model.buffers)
                model.buffers.append(schema.BufferT(data=FloatWeights(model, graph, t)))
            # Keep indices aligned with the stored model for range tracing.
            # Clone only if a second use still needs quantized storage.
            if index in graph.outputs or any(
                _weight_port(model, u) is None or u.inputs[_weight_port(model, u)] != index
                or tensors[u.outputs[0]].type != TYPE.FLOAT32
                or ((activation := _HYBRID.get(code(model.operatorCodes[u.opcodeIndex]))) is not None
                    and tensors[u.inputs[activation]].type != TYPE.FLOAT32)
                for u in users[index] if u is not op
            ):
                t = copy(t)
                tensors.append(t)
                converted[index] = len(tensors) - 1
                op.inputs = list(op.inputs)
                op.inputs[pos] = converted[index]
            old.add(t.buffer)
            t.type, t.buffer, t.quantization = TYPE.FLOAT32, buffers[key], None
        graph.operators = [op for op in graph.operators if id(op) not in skip]
    storage(model, old)
    return bool(buffers)


@contextmanager
def weight_session():
    """Nested repairs and checks share one cache for the lifetime of the command."""
    if _active.get() is not None:
        yield
        return
    with TemporaryDirectory(prefix="weights-") as directory:
        token = _active.set((Path(directory), {}))
        try:
            yield
        finally:
            _active.reset(token)


def execution_model(source, backend, *, candidate=False):
    """Expand reference weights only. The backend must run the stored candidate."""
    if backend == "cpu" or candidate:
        return source
    directory, cache = _active.get()
    stat = source.path.stat()
    key = stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size
    if key not in cache:
        if not any(t.type in (TYPE.INT8, TYPE.INT4) for g in source.model.subgraphs for t in g.tensors):
            return source
        expanded = Model(source.path)
        if not _expand(expanded):
            return source
        if not cache:
            print("Using temporary float weights for the reference to avoid CPU rounding of activations to int8.", flush=True)
        cache[key] = write_verified(directory / f"{len(cache)}.tflite", expanded.model, expanded.archive())
    return cache[key]

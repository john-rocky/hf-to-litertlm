"""Build full-context FP32 graphs and cast supported weights after the FP32 check."""

from collections import Counter
from copy import copy
from pathlib import Path
import sys

import flatbuffers
import numpy as np
import torch
from ai_edge_litert import schema_py_generated as schema

from . import run
from .original import build, DecoderStep


def fp16(src, dst):
    """Store dense, convolution and embedding weights in FP16, keeping FP32 computation."""
    raw = src.read_bytes()
    model = schema.ModelT.InitFromPackedBuf(raw)
    if len(model.subgraphs) != 1:
        raise ValueError("expected one subgraph")
    graph = model.subgraphs[0]

    # Repacking moves the end of the FlatBuffer. Inline any trailing data first.
    for buf in model.buffers:
        if buf.size:
            buf.data = np.frombuffer(raw, np.uint8, count=buf.size, offset=buf.offset)
            buf.offset = buf.size = 0

    # Cast only weight operands. Biases, masking constants and activations stay FP32.
    ops = schema.BuiltinOperator
    slots = {
        ops.FULLY_CONNECTED: 1,
        ops.CONV_2D: 1,
        ops.DEPTHWISE_CONV_2D: 1,
        ops.EMBEDDING_LOOKUP: 1,
        ops.GATHER: 0,
    }
    weights = set()
    for op in graph.operators:
        code = model.operatorCodes[op.opcodeIndex].builtinCode
        if code in slots:
            weights.add(int(op.inputs[slots[code]]))

    code = schema.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = ops.DEQUANTIZE
    code.version = 3
    model.operatorCodes.append(code)
    refs = Counter(t.buffer for t in graph.tensors)
    dequantize = []
    for index in sorted(weights):
        if index < 0 or index in graph.inputs:
            continue
        tensor = graph.tensors[index]
        buf = model.buffers[tensor.buffer]
        if tensor.type != schema.TensorType.FLOAT32 or tensor.isVariable or buf.data is None:
            continue
        if not buf.data.size:
            continue
        with np.errstate(over="raise", invalid="raise"):
            data = buf.data.view("<f4").astype("<f2").view(np.uint8)

        # Keep the original tensor index for every consumer and signature.
        half = copy(tensor)
        half.type = schema.TensorType.FLOAT16
        half.name = (tensor.name or b"") + b"/fp16"
        if refs[tensor.buffer] > 1:
            refs[tensor.buffer] -= 1
            half.buffer = len(model.buffers)
            buf = schema.BufferT()
            model.buffers.append(buf)
        buf.data = data
        tensor.buffer = 0
        op = schema.OperatorT()
        op.opcodeIndex = len(model.operatorCodes) - 1
        op.inputs = [len(graph.tensors)]
        op.outputs = [index]
        graph.tensors.append(half)
        dequantize.append(op)

    if not dequantize:
        raise ValueError(f"no FP32 constant weights in {src.name}")
    graph.operators = dequantize + graph.operators
    builder = flatbuffers.Builder(len(raw))
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    dst.write_bytes(memoryview(builder.Bytes)[builder.Head() :])


def check_storage(path, variant):
    model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    if model.SubgraphsLength() != 1:
        raise ValueError("expected one subgraph")
    graph = model.Subgraphs(0)
    half = 0
    for i in range(graph.TensorsLength()):
        t = graph.Tensors(i)
        buf = model.Buffers(t.Buffer())
        if t.Type() == schema.TensorType.FLOAT16 and (buf.Size() or buf.DataLength()):
            half += 1
    if bool(half) != (variant == "fp16"):
        raise ValueError(f"incorrect storage precision in {path.name}")


@torch.no_grad()
def export(tmp, variant):
    out = tmp / "product"
    if variant == "fp32":
        import litert_torch

        m = build(tmp / "source")
        import scaling
        from .fixed import Fixed

        scaling._no_op = lambda x: x  # gradient-only identity emits a singleton split
        jobs = {
            "decoder": (DecoderStep(m), (torch.zeros(1, 2, dtype=torch.int32),)),
            "joiner": (m.joiner, (torch.randn(1, 512), torch.randn(1, 512))),
            "encoder": (
                Fixed(m),
                (
                    torch.randn(1, run.WINDOW, 80),
                    torch.tensor([1056], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                ),
            ),
        }
        for part, (net, args) in jobs.items():
            net.eval()
            net(*args)
            litert_torch.convert(net, args).export(str(out / f"{part}.fp32.tflite"))
    elif variant == "fp16":
        for part in run.PARTS:
            fp16(out / f"{part}.fp32.tflite", out / f"{part}.fp16.tflite")
    for name in run.graphs(variant):
        check_storage(out / name, variant)


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.argv[2])

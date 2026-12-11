"""Trace routed banks as inputs, then bind shared constants in the two signatures.

LiteRT-Torch's converter rejects FLOAT16 GATHER. LiteRT can execute the gather
in storage precision and cast only the selected expert to float32.
"""
import copy
import tempfile
from pathlib import Path

import flatbuffers
import numpy as np
import torch
from ai_edge_litert import schema_py_generated as fb
from litert_torch._convert.interface import Converter
from nanbeige_ext import Signature, sample_inputs


class BankSignature(torch.nn.Module):
    def __init__(self, model, logits):
        super().__init__()
        self.signature = Signature(model, logits=logits)
        self.names = {f"{name}_{i}": f"model.blocks.{i}.{name}.weight"
                      for i in range(len(model.blocks)) for name in ("w13", "w2")}

    def forward(self, tokens, input_pos, mask, kv_cache, banks):
        weights = {self.names[k]: v for k, v in banks.items()}
        return torch.func.functional_call(self.signature, weights, (tokens, input_pos, mask, kv_cache))


def bind_banks(path, output, banks):
    data = path.read_bytes()
    model = fb.ModelT.InitFromPackedBuf(data)
    for buf in model.buffers:
        if buf.offset > 1:
            buf.data = np.frombuffer(data, np.uint8, buf.size, buf.offset)
            buf.offset = buf.size = 0
    buffers = {}
    for name, bank in banks.items():
        buf = fb.BufferT()
        buf.data = bank.numpy().reshape(-1).view(np.uint8)
        buffers[name] = len(model.buffers)
        model.buffers.append(buf)

    cast_code = next(i for i, c in enumerate(model.operatorCodes) if c.builtinCode == fb.BuiltinOperator.CAST)
    for sig in model.signatureDefs:
        graph = model.subgraphs[sig.subgraphIndex]
        bound = {}
        for arg in sig.inputs:
            name = arg.name.decode()
            if name.startswith("banks_"):
                bank = name.removeprefix("banks_")
                tensor = graph.tensors[arg.tensorIndex]
                if list(tensor.shape) != list(banks[bank].shape):
                    raise ValueError(f"shape mismatch for {name}")
                bound[arg.tensorIndex] = bank
                tensor.buffer = buffers[bank]
                if banks[bank].dtype == torch.float16:
                    tensor.type = fb.TensorType.FLOAT16
        if not bound:
            raise ValueError(f"missing expert bank inputs in {sig.signatureKey!r}")
        graph.inputs = [i for i in graph.inputs if i not in bound]
        sig.inputs = [arg for arg in sig.inputs if arg.tensorIndex not in bound]
        ops = []
        for op in graph.operators:
            ops.append(op)
            if op.inputs[0] not in bound:
                continue
            bank = bound[op.inputs[0]]
            if model.operatorCodes[op.opcodeIndex].builtinCode != fb.BuiltinOperator.GATHER:
                raise ValueError(f"expected GATHER reading {bank}")
            if banks[bank].dtype == torch.float16:
                dst, = op.outputs
                half = copy.copy(graph.tensors[dst])
                half.type, half.name = fb.TensorType.FLOAT16, half.name + b"/fp16"
                op.outputs = [len(graph.tensors)]
                graph.tensors.append(half)
                cast = fb.OperatorT()
                cast.opcodeIndex, cast.inputs, cast.outputs = cast_code, op.outputs, [dst]
                cast.builtinOptionsType = fb.BuiltinOptions.CastOptions
                cast.builtinOptions = fb.CastOptionsT()
                cast.builtinOptions.inDataType = fb.TensorType.FLOAT16
                cast.builtinOptions.outDataType = fb.TensorType.FLOAT32
                ops.append(cast)
        graph.operators = ops
    # Reserve room for the banks up front so a growing builder never needs
    # two multi-gigabyte allocations. Write its occupied memory directly.
    size = sum(b.numpy().nbytes for b in banks.values()) + path.stat().st_size
    builder = flatbuffers.Builder(size + 2**20)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    with output.open("wb") as f:
        f.write(memoryview(builder.Bytes)[builder.Head():])


def trace_banks(model, banks, prefill, cache, path):
    # These are ordinary contiguous-shape graph inputs during tracing. Only
    # their shapes matter, so a scalar expanded to each shape suffices.
    samples = {name: torch.zeros(()).expand(bank.shape) for name, bank in banks.items()}
    conv = Converter()
    for name, length, logits in [(f"prefill_{prefill}", prefill, False), ("decode", 1, True)]:
        args = sample_inputs(model, length, cache)
        conv.add_signature(name, BankSignature(model, logits).eval(), sample_kwargs=dict(args, banks=samples))
    with torch.no_grad():
        conv.convert(strict_export=False, lightweight_conversion=True).export(str(path))


def export_gpu(model, prefill, cache, output, *, quantize_dense):
    from convert_nanbeige import quantize

    banks = {f"{name}_{i}": getattr(block, name).weight for i, block in enumerate(model.blocks)
             for name in ("w13", "w2")}
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / "unbound.tflite"
        trace_banks(model, banks, prefill, cache, path)
        if quantize_dense:
            quantized = path.with_name("dynamic.tflite")
            quantize(path, quantized)
            path = quantized
        bind_banks(path, output, banks)

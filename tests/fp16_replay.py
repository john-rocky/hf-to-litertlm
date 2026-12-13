"""Replay the packed single-token decode graph of a small GPU bundle in a chosen dtype.

Every operator output is rounded to the dtype, which is how a half-precision
delegate stores activations. Only the ops the GPT-2 GPU recipe emits are
supported; anything else raises.
"""
import mmap
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from ai_edge_litert import schema_py_generated as fb
from flatbuffers import flexbuffers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gpu_recipe import model_sections

NAMES = {v: k for k, v in vars(fb.BuiltinOperator).items() if isinstance(v, int)}
DTYPES = {fb.TensorType.FLOAT32: "<f4", fb.TensorType.INT32: "<i4", fb.TensorType.INT8: "i1", fb.TensorType.BOOL: "?"}


def _options(node, cls, second=False):
    raw = node.BuiltinOptions2() if second else node.BuiltinOptions()
    table = cls()
    table.Init(raw.Bytes, raw.Pos)
    return table


class DecodeReplay:
    def __init__(self, bundle, dtype):
        self.dtype = dtype
        with open(bundle, "rb") as handle:
            raw = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        _, section, model = next(model_sections(raw))
        sig = next(model.SignatureDefs(i) for i in range(model.SignatureDefsLength())
                   if model.SignatureDefs(i).SignatureKey() == b"decode")
        graph = model.Subgraphs(sig.SubgraphIndex())
        self.inputs = {sig.Inputs(i).Name().decode(): sig.Inputs(i).TensorIndex() for i in range(sig.InputsLength())}
        self.outputs = {sig.Outputs(i).Name().decode(): sig.Outputs(i).TensorIndex() for i in range(sig.OutputsLength())}
        self.shapes = [tuple(int(d) for d in graph.Tensors(i).ShapeAsNumpy()) for i in range(graph.TensorsLength())]
        self.names = [graph.Tensors(i).Name().decode() for i in range(graph.TensorsLength())]
        self.constants = {}
        for i in range(graph.TensorsLength()):
            tensor = graph.Tensors(i)
            buf = model.Buffers(tensor.Buffer())
            if not (buf.DataLength() or buf.Size()):
                continue
            data = buf.DataAsNumpy() if buf.DataLength() else memoryview(raw)[section.BeginOffset() + buf.Offset():][:buf.Size()]
            value = torch.from_numpy(np.frombuffer(data, DTYPES[tensor.Type()]).copy().reshape(self.shapes[i]))
            if tensor.Type() == fb.TensorType.INT8:
                scales = tensor.Quantization().ScaleAsNumpy()
                value = value.float() * torch.from_numpy(scales.copy())[:, None]
            if value.is_floating_point():
                value = value.to(dtype)
            self.constants[i] = value
        self.ops = []
        for i in range(graph.OperatorsLength()):
            node = graph.Operators(i)
            name = NAMES[model.OperatorCodes(node.OpcodeIndex()).BuiltinCode()]
            attr = None
            if name == "STABLEHLO_COMPOSITE":
                options = _options(node, fb.StableHLOCompositeOptions, True)
                name = options.Name().decode()
                attr = flexbuffers.Loads(options.CompositeAttributesAsNumpy().tobytes())
            elif name == "CONCATENATION":
                attr = _options(node, fb.ConcatenationOptions).Axis()
            elif name == "GELU":
                attr = "tanh" if _options(node, fb.GeluOptions).Approximate() else "none"
            self.ops.append((name, list(map(int, node.InputsAsNumpy())), list(map(int, node.OutputsAsNumpy())), attr))

    def step(self, token, position, cache, observe=None):
        """Run one decode step and return the output tensors by name."""
        values = self.constants.copy()
        capacity = self.shapes[self.inputs["mask"]][-1]
        values[self.inputs["tokens"]] = torch.tensor([[token]], dtype=torch.int32)
        values[self.inputs["input_pos"]] = torch.tensor([position], dtype=torch.int32)
        allowed = torch.arange(capacity) <= position
        values[self.inputs["mask"]] = torch.where(allowed, 0., -65504.).to(self.dtype)[None, None, None]
        values[self.inputs["param_tensor"]] = torch.tensor([position, position + 1, 0, 0, 0, 0, 0],
                                                           dtype=torch.int32).reshape(1, 1, 1, 7)
        for name, index in self.inputs.items():
            if name.startswith("kv_cache_"):
                values[index] = cache.get(name, torch.zeros(self.shapes[index], dtype=self.dtype))
        for position_in_graph, (op, args, outs, attr) in enumerate(self.ops):
            a = [values[j] if j >= 0 else None for j in args]
            x = a[0]
            if op == "RESHAPE": y = x.reshape(self.shapes[outs[0]])
            elif op == "EMBEDDING_LOOKUP": y = a[1][x.long()]
            elif op == "ADD": y = x + a[1]
            elif op == "SUB": y = x - a[1]
            elif op == "MUL": y = x * a[1]
            elif op == "NEG": y = -x
            elif op == "MEAN": y = x.mean(tuple(a[1].flatten().tolist()), keepdim=True)
            elif op == "SQUARED_DIFFERENCE": y = (x - a[1]).square()
            elif op == "RSQRT": y = x.rsqrt()
            elif op == "FULLY_CONNECTED":
                y = F.linear(x.reshape(-1, a[1].shape[1]), a[1], a[2] if len(a) > 2 else None).reshape(self.shapes[outs[0]])
            elif op == "TRANSPOSE": y = x.permute(a[1].tolist())
            elif op == "SLICE":
                y = x[tuple(slice(s, s + n if n >= 0 else None) for s, n in zip(a[1].tolist(), a[2].tolist()))]
            elif op == "CONCATENATION": y = torch.cat(a, dim=attr)
            elif op == "EQUAL": y = x == a[1]
            elif op == "GREATER": y = x > a[1]
            elif op == "SELECT_V2": y = torch.where(x, a[1], a[2])
            elif op == "MINIMUM": y = torch.minimum(x, a[1])
            elif op == "SOFTMAX": y = x.softmax(dim=-1)
            elif op == "GELU": y = F.gelu(x, approximate=attr)
            elif op == "odml.cache_update":
                keys, vals = a[3:5]
                keys[:, :, position:position + 1] = x
                vals[:, :, :, position:position + 1] = a[1].transpose(-2, -1)
                y = (keys, vals)
            elif op == "odml.runtime_bmm":
                length = position + 1
                if attr["is_src"]:
                    y = x[..., :length] @ a[1][..., :length].transpose(-2, -1)
                else:
                    y = F.pad(x @ a[1][:, :, :length].transpose(-2, -1), (0, capacity - length))
            else:
                raise ValueError(op)
            for j, tensor in zip(outs, y if isinstance(y, tuple) else (y,), strict=True):
                values[j] = tensor
                if observe and tensor.is_floating_point():
                    observe(position_in_graph, op, tensor)
        return {name: values[j] for name, j in self.outputs.items()}

    def generate(self, ids, observe=None):
        """Feed the prompt one token at a time; return the logits after the last one."""
        cache = {}
        for position, token in enumerate(ids):
            out = self.step(token, position, cache, observe)
            logits = out.pop("logits").flatten()
            cache = out
        return logits

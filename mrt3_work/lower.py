"""Lower the operators in the two pinned MLX streaming traces to LiteRT builtins."""

import json
from pathlib import Path
import sys

import numpy as np

from interface import signature

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixai_work.export import Graph, OP, TT, add_tensor, fb, make_op

TYPES = {"float16": TT.FLOAT16, "float32": TT.FLOAT32, "bool": TT.BOOL, "int32": TT.INT32, "int64": TT.INT64, "uint32": TT.UINT32}
POINTWISE = {
    "Add": "ADD",
    "Subtract": "SUB",
    "Multiply": "MUL",
    "Divide": "DIV",
    "Greater": "GREATER",
    "Maximum": "MAXIMUM",
    "Equal": "EQUAL",
    "Exp": "EXP",
    "LogicalAnd": "LOGICAL_AND",
    "BitwiseBinary": "LOGICAL_AND",
    "Select": "SELECT_V2",
}


class StepGraph(Graph):
    def __init__(self, name, generation=3):
        super().__init__()
        self.model.description = f"Magenta RealTime {generation} SpectroStream {name} step"
        self.sg.name = name

    def constant(self, value):
        value = np.asarray(value)
        return add_tensor(
            self.model,
            self.sg,
            f"const_{len(self.sg.tensors)}",
            TYPES[value.dtype.name],
            value.shape,
            const=value,
        )

    def integer(self, value):
        return self.constant(np.asarray(value, np.int32))

    def emit(self, kind, inputs, shape, dtype="float32", options=None, **fields):
        schema = options or "".join(word.title() for word in kind.split("_")) + "Options"
        opts = getattr(fb, schema + "T", lambda: None)()
        for key, value in fields.items():
            if not hasattr(opts, key):
                raise ValueError(f"Unknown {schema} field {key}")
            setattr(opts, key, value)
        tensor = add_tensor(
            self.model, self.sg, f"{kind.lower()}_{len(self.sg.operators)}", TYPES[dtype], shape
        )
        self.sg.operators.append(
            make_op(
                self.model, getattr(OP, kind), inputs, [tensor], getattr(fb.BuiltinOptions, schema, 0), opts
            )
        )
        if kind == "BROADCAST_TO":
            self.model.operatorCodes[self.sg.operators[-1].opcodeIndex].version = 2
        return tensor

    def shaped(self, x, shape, dtype="float32"):
        return self.emit("RESHAPE", [x, self.integer(shape)], shape, dtype)

    def permute(self, x, perm):
        return self.emit("TRANSPOSE", [x, self.integer(perm)], [self.shape(x)[i] for i in perm])

    def inverse_fft(self, x):
        # LiteRT CPU's real FFT kernel requires power-of-two lengths. Use a
        # real matrix for the source's 960-point inverse transform.
        length = 960
        bins = length // 2 + 1
        angles = (2 * np.pi / length) * np.outer(np.arange(bins), np.arange(length))
        basis = np.stack([np.cos(angles), -np.sin(angles)], axis=1)
        basis[1:-1] *= 2
        weights = (basis.reshape(2 * bins, length).T / length).astype(np.float32)
        x = self.shaped(x, (1, 4, bins, 2, 2))
        x = self.permute(x, (0, 1, 3, 2, 4))
        x = self.shaped(x, (8, 2 * bins))
        y = self.emit("FULLY_CONNECTED", [x, self.constant(weights), -1], (8, length))
        return self.permute(self.shaped(y, (1, 4, 2, length)), (0, 1, 3, 2))

    def convolution(self, args, x, w, shape):
        stride, low, high, dilation, up, groups, flip = args
        if groups != 1 or dilation != [1, 1]:
            raise ValueError(f"Unexpected convolution {args}")
        if flip:
            kh, kw = self.shape(w)[1:3]
            if low != high or low != [kh - 1, kw - 1] or stride != [1, 1]:
                raise ValueError(f"Unexpected transpose convolution padding {args}")
            return self.emit(
                "TRANSPOSE_CONV",
                [self.integer(shape), w, x],
                shape,
                options="TransposeConvOptions",
                padding=fb.Padding.VALID,
                strideH=up[0],
                strideW=up[1],
            )
        if low != [0, 0] or high != low or up != [1, 1]:
            raise ValueError(f"Unexpected convolution padding {args}")
        bias = self.constant(np.zeros(shape[-1], np.float32))
        return self.emit(
            "CONV_2D",
            [x, w, bias],
            shape,
            options="Conv2DOptions",
            padding=fb.Padding.VALID,
            strideH=stride[0],
            strideW=stride[1],
        )

    def lower(self, op, args, inputs, specs, shape, dtype):
        x = inputs[0] if inputs else None
        if op in POINTWISE:
            return self.emit(POINTWISE[op], inputs, shape, dtype)
        if op in ("ExpandDims", "Reshape", "Squeeze"):
            return self.shaped(x, shape, dtype)
        if op in ("Full", "View"):
            # The trace views interleaved real and imaginary values without changing their storage.
            return x
        if op == "Broadcast":
            return self.emit("BROADCAST_TO", [x, self.integer(shape)], shape, dtype)
        if op == "Concatenate":
            return self.emit("CONCATENATION", inputs, shape, dtype, axis=args[0])
        if op == "Slice":
            return self.emit("STRIDED_SLICE", [x, *map(self.integer, args)], shape, dtype)
        if op == "Transpose":
            return self.permute(x, args[0])
        if op == "Pad":
            axes, low, high = args
            pads = np.zeros((len(shape), 2), np.int32)
            pads[axes] = np.stack([low, high], axis=1)
            return self.emit(
                "PADV2", [x, self.constant(pads), inputs[1]], shape, dtype, options="PadV2Options"
            )
        if op == "Reduce" and args[0] == 2:
            return self.emit(
                "SUM", [x, self.integer(args[1])], shape, dtype, options="ReducerOptions", keepDims=True
            )
        if op == "Convolution":
            return self.convolution(args, *inputs, shape)
        if op == "FFT" and args == [[2], True, True]:
            return self.inverse_fft(x)
        if op == "Arange":
            return self.constant(np.arange(*args, dtype=dtype))
        if op == "AsType":
            return self.emit(
                "CAST", inputs, shape, dtype, inDataType=TYPES[specs[0][2]], outDataType=TYPES[dtype]
            )
        if op == "Scan" and args == [2, 1, False, True]:
            return self.emit("CUMSUM", [x, self.integer(1)], shape, dtype)
        if op == "Scatter" and args == [2, [0, 1]]:
            count = int(np.prod(specs[1][1]))
            indices = []
            for tensor in inputs[1:3]:
                flat = self.shaped(tensor, (count, 1), "int64")
                indices.append(
                    self.emit("CAST", [flat], (count, 1), "int32", inDataType=TT.INT64, outDataType=TT.INT32)
                )
            idx = self.emit("CONCATENATION", indices, (count, 2), "int32", axis=1)
            values = self.shaped(inputs[3], (count,))
            overlap = self.emit(
                "SCATTER_ND", [idx, values, self.integer(shape)], shape, options="ScatterNdOptions"
            )
            return self.emit("ADD", [x, overlap], shape)
        raise ValueError(f"Unsupported SpectroStream primitive {op} {args}")


def export(directory, path, generation=3):
    trace = json.loads((directory / "trace.json").read_text())
    graph = StepGraph(directory.name, generation)
    tensors = {}
    encoder = directory.name == "encoder"
    input_names = ["spectrum", "valid"] if encoder else ["dequantized"]
    first_out = "encoded" if encoder else "waveform"
    graph.sg.inputs = []
    for i, (name, shape, dtype) in enumerate(trace["inputs"]):
        idx = add_tensor(
            graph.model,
            graph.sg,
            input_names[i] if i < len(input_names) else f"state_{i - len(input_names)}",
            TT.INT32 if dtype == "bool" else TYPES[dtype],
            shape,
        )
        graph.sg.inputs.append(idx)
        tensors[name] = (
            graph.emit("CAST", [idx], shape, "bool", inDataType=TT.INT32, outDataType=TT.BOOL)
            if dtype == "bool"
            else idx
        )
    with np.load(directory / "weights.npz") as weights:
        for name in weights.files:
            tensors[name] = graph.constant(weights[name])
    for node in trace["ops"]:
        ((name, shape, dtype),) = node["outputs"]
        specs = node["inputs"]
        tensors[name] = graph.lower(
            node["op"], node["args"], [tensors[s[0]] for s in specs], specs, shape, dtype
        )
    graph.sg.outputs = []
    for i, (name, shape, dtype) in enumerate(trace["outputs"]):
        idx = tensors[name]
        if dtype == "bool":
            idx = graph.emit("CAST", [idx], shape, "int32", inDataType=TT.BOOL, outDataType=TT.INT32)
        # Repeated state values need individual output tensors and names.
        if idx in graph.sg.inputs or idx in graph.sg.outputs:
            idx = graph.shaped(idx, shape, dtype)
        graph.sg.tensors[idx].name = first_out if i == 0 else f"next_state_{i - 1}"
        graph.sg.outputs.append(idx)
    signature(graph.model, graph.sg, fb)
    graph.write(path)

"""Lower the pinned float32 Depthformer trace to LiteRT with offset-backed weights."""

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import flatbuffers
import numpy as np
from variants import PARAMETERS
from interface import signature
from lower import TT, TYPES, StepGraph, add_tensor, fb


def constant_result(op, args, values, shape, dtype, *, midi=False):
    x = values[0] if values else None
    if op in ("Reshape", "ExpandDims", "Squeeze", "Unflatten", "Flatten"):
        return x.reshape(shape)
    if midi and op == "Exp":
        return np.exp(x.astype(dtype, copy=False))
    if op == "Log1p":
        return np.log1p(x)
    if op == "Broadcast":
        return np.broadcast_to(x, shape)
    if op == "Transpose":
        return np.transpose(x, args[0])
    if op == "Slice":
        return x[tuple(slice(a, b, c) for a, b, c in zip(*args, strict=True))]
    if op == "Full":
        return x
    if op == "Arange":
        return np.arange(*args, dtype=dtype)
    if op == "AsType":
        return x.astype(dtype, copy=False)
    if op == "Scan" and args[0] == 2 and args[2:] == [False, True]:
        return np.cumsum(x, axis=args[1], dtype=dtype)
    return None


class GeneratorGraph(StepGraph):
    def __init__(self, stream, precision="float32", retained=None, *, title="Magenta RealTime 3"):
        super().__init__("generator")
        if precision not in ("float32", "float16"):
            raise ValueError(f"Unsupported generator precision {precision}")
        self.precision = precision
        self.retained = {digest: name for name, digest in (retained or {}).items()}
        self.remaining = set(self.retained)
        if self.retained and precision != "float16":
            raise ValueError("Retained layers require float16 weight storage")
        label = "float16 weights, float32 compute" if precision == "float16" else precision
        if self.retained:
            label = "float16 weights with retained float32 layers, float32 compute"
        self.model.description = f"{title} {label} generator, one 25 Hz frame"
        self.stream = stream
        self.weights = {}
        # Leave space for the operator tables at the start. Large buffers are
        # written directly at their final offsets, outside the FlatBuffer.
        self.first_weight = 16 << 20
        stream.seek(self.first_weight)

    def parameter(self, value):
        if self.precision == "float16":
            if self.retained:
                # Fingerprint the pinned checkpoint value in trace layout,
                # independently of the temporary symbol assigned by MLX.
                digest = hashlib.sha256(memoryview(np.ascontiguousarray(value))).hexdigest()
                if digest in self.retained:
                    self.remaining.discard(digest)
                    return value
            value = value.astype(np.float16)
            if not np.isfinite(value).all():
                raise ValueError("Generator weight exceeds binary16 range")
        return value

    def data(self, value):
        data = np.ascontiguousarray(value).reshape(value.shape)
        key = (data.dtype.str, data.shape, hashlib.sha256(memoryview(data)).digest())
        if key not in self.weights:
            if data.nbytes < 4096:
                tensor = self.constant(data)
            else:
                tensor = add_tensor(
                    self.model, self.sg, f"weight_{len(self.weights)}", TYPES[data.dtype.name], data.shape
                )
                buffer = fb.BufferT()
                buffer.offset = (self.stream.tell() + 63) & ~63
                buffer.size = data.nbytes
                self.stream.seek(buffer.offset)
                self.stream.write(memoryview(data))
                self.sg.tensors[tensor].buffer = len(self.model.buffers)
                self.model.buffers.append(buffer)
            if data.dtype == np.float16:
                tensor = self.emit("DEQUANTIZE", [tensor], data.shape)
                self.model.operatorCodes[self.sg.operators[-1].opcodeIndex].version = 3
            self.weights[key] = tensor
        return self.weights[key]

    def finish(self):
        if self.remaining:
            missing = sorted(self.retained[digest] for digest in self.remaining)
            raise ValueError(f"Missing retained checkpoint parameters: {missing}")
        builder = flatbuffers.Builder(1 << 20)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        metadata = memoryview(builder.Bytes)[builder.Head() :]
        if len(metadata) > self.first_weight:
            raise ValueError(f"Generator operator tables exceed reserved size: {len(metadata)}")
        self.stream.seek(0)
        self.stream.write(metadata)

    def node(self, op, args, operands, specs, shape, dtype):
        def tensor(x):
            return self.data(x) if isinstance(x, np.ndarray) else x

        if op in ("Matmul", "AddMM") and isinstance(operands[1], np.ndarray) and operands[1].ndim == 2:
            if op == "AddMM" and args != [1.0, 1.0]:
                raise ValueError(f"Unexpected affine scaling {args}")
            bias = self.data(operands[2].reshape(-1)) if op == "AddMM" else -1
            return self.emit(
                "FULLY_CONNECTED",
                [tensor(operands[0]), self.data(operands[1].T), bias],
                shape,
                keepNumDims=True,
            )

        inputs = [tensor(x) for x in operands]
        x = inputs[0]
        if op in ("Unflatten", "Flatten"):
            return self.shaped(x, shape, dtype)
        if op == "Matmul":
            return self.emit("BATCH_MATMUL", inputs, shape, options="BatchMatMulOptions")
        if op == "Sqrt" and args == [True]:
            return self.emit("RSQRT", inputs, shape, dtype)
        if op in ("Sqrt", "Square", "Cos", "Sin", "Power", "Abs", "Tanh"):
            return self.emit("POW" if op == "Power" else op.upper(), inputs, shape, dtype)
        if op == "Gather" and args == [[0], [1, specs[0][1][1]]]:
            dim = specs[0][1][1]
            gathered = self.emit("GATHER", inputs, (*specs[1][1], dim), dtype, axis=0)
            return self.shaped(gathered, shape, dtype)
        if op == "Reduce" and args[0] == 1 and dtype == "bool":
            return self.emit(
                "REDUCE_ANY",
                [x, self.integer(args[1])],
                shape,
                dtype,
                options="ReducerOptions",
                keepDims=True,
            )
        if op == "Softmax":
            return self.emit("SOFTMAX", inputs, shape, beta=1.0)
        if op == "ArgReduce" and args[0] == 1 and args[1] == len(shape) - 1:
            result = self.emit(
                "ARG_MAX",
                [x, self.integer(args[1])],
                shape[:-1],
                "int32",
                options="ArgMaxOptions",
                outputType=TT.INT32,
            )
            result = self.shaped(result, shape, "int32")
            return self.emit("CAST", [result], shape, "uint32", inDataType=TT.INT32, outDataType=TT.UINT32)
        if op == "Transpose":
            return self.emit("TRANSPOSE", [x, self.integer(args[0])], shape, dtype)
        return self.lower(op, args, inputs, specs, shape, dtype)


def export(directory, output, precision="float32", retained_file=None, *, variant="mrt3_base"):
    """Consume the private trace directory as each weight is needed."""
    trace = json.loads((directory / "trace.json").read_text())
    uses = Counter(name for node in trace["ops"] for name, _, _ in node["inputs"])
    uses.update(spec[0] for spec in trace["outputs"])
    constant_files = {name: directory / f"{name}.npy" for name in trace["constants"]}
    with (output / "generator.tflite").open("wb") as stream:
        if precision == "float16" and retained_file is None:
            work = Path(__file__).resolve().parent
            retained_file = (work / "generator-float16.json" if variant == "mrt3_base"
                             else work.parent / "mrt2_work" / f"{variant}-float16.json")
        retained = json.loads(Path(retained_file).read_text()) if retained_file else None
        title = "Magenta RealTime 3" if variant == "mrt3_base" else "Magenta RealTime 2 " + variant.removeprefix("mrt2_")
        graph = GeneratorGraph(stream, precision, retained, title=title)
        graph.sg.inputs = []
        values = {}
        for i, (name, shape, dtype) in enumerate(trace["inputs"]):
            label = ("condition", "forced_tokens")[i] if i < 2 else f"state_{i - 2}"
            # Use int32 for externally supplied masks, as in the codec step.
            actual = "int32" if dtype == "bool" else dtype
            idx = add_tensor(graph.model, graph.sg, label, TYPES[actual], shape)
            graph.sg.inputs.append(idx)
            values[name] = (
                graph.emit("CAST", [idx], shape, dtype, inDataType=TT.INT32, outDataType=TT.BOOL)
                if dtype == "bool"
                else idx
            )

        parameter_count = 0

        def take(name):
            nonlocal parameter_count
            # Read one constant at first use and retire the intermediate file
            # before writing its final form. Release views after their last use.
            if name in constant_files:
                path = constant_files.pop(name)
                value = np.load(path)
                # In this pinned trace all non-scalar float constants are learned
                # parameters, including MRT2 attention query scales.
                # Scalar mask, normalization and indexing constants stay exact.
                if value.dtype == np.float32 and value.ndim:
                    parameter_count += value.size
                    value = graph.parameter(value)
                values[name] = value
                path.unlink()
            value = values[name]
            uses[name] -= 1
            if not uses[name]:
                del values[name]
            return value

        for node in trace["ops"]:
            op, args = node["op"], node["args"]
            specs = node["inputs"]
            operands = [take(s[0]) for s in specs]
            if op == "Split":
                boundaries, axis = args
                start = 0
                for (name, shape, dtype), end in zip(
                    node["outputs"], [*boundaries, specs[0][1][axis]], strict=True
                ):
                    begin = [0] * len(shape)
                    begin[axis] = start
                    values[name] = graph.emit(
                        "SLICE", [operands[0], graph.integer(begin), graph.integer(shape)], shape, dtype
                    )
                    start = end
                continue
            ((name, shape, dtype),) = node["outputs"]
            result = None
            if all(isinstance(x, np.ndarray) for x in operands):
                result = constant_result(op, args, operands, shape, dtype, midi=variant.startswith("mrt2_"))
            if result is None:
                result = graph.node(op, args, operands, specs, shape, dtype)
            values[name] = result

        graph.sg.outputs = []
        for i, (name, shape, dtype) in enumerate(trace["outputs"]):
            idx = take(name)
            if isinstance(idx, np.ndarray):
                idx = graph.data(idx)
            if dtype == "bool":
                idx = graph.emit("CAST", [idx], shape, "int32", inDataType=TT.BOOL, outDataType=TT.INT32)
            elif idx in graph.sg.inputs or idx in graph.sg.outputs:
                idx = graph.shaped(idx, shape, dtype)
            graph.sg.tensors[idx].name = ("unique_tokens", "logits")[i] if i < 2 else f"next_state_{i - 2}"
            graph.sg.outputs.append(idx)
        if parameter_count != PARAMETERS[variant]:
            raise ValueError(f"Unexpected generator parameter count {parameter_count}")
        signature(graph.model, graph.sg, fb)
        graph.finish()
    shutil.copyfile(directory / "initial.npz", output / "generator-initial.npz")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("precision", nargs="?", default="float32")
    parser.add_argument("retained_file", nargs="?", type=Path)
    parser.add_argument("--variant", choices=PARAMETERS, default="mrt3_base")
    args = parser.parse_args()
    export(args.trace, args.output, args.precision, args.retained_file, variant=args.variant)

"""Build the fixed singleton-group Chronos-3 inference graph from a pinned checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import shutil
from tempfile import TemporaryFile

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chronos3_work.forecast import FUTURE, HORIZON, PAST, PATCH, TOKENS
from pixai_work.export import Graph, OP, TT, add_tensor, fb
from fc_int8 import quant_rows
from gpu_graph_retrofit import pack_model


class Forecaster(Graph):
    def __init__(self, weights, config, precision, external):
        super().__init__()
        self.model.description = "Chronos-3 univariate numerical forecast"
        self.sg.name = "chronos3"
        self.weights = weights
        self.width = config["d_model"]
        self.layers = config["num_layers"]
        self.heads = config["num_heads"]
        self.precision = precision
        self.external = external
        self.sg.inputs = []

    def input(self, name, shape):
        idx = add_tensor(self.model, self.sg, name, TT.FLOAT32, shape)
        self.sg.inputs.append(idx)
        return idx

    def linear(self, x, name):
        weight = self.weights.get_tensor(name + ".weight").astype("f4")
        rows, cols = weight.shape
        if self.shape(x)[-1] != cols:
            raise ValueError(f"{name} expects {cols} channels")
        quantized = self.precision == "int8" or (
            self.precision == "int8-block" and name.startswith("encoder.block.")
        )
        if quantized:
            weight, scales = quant_rows(weight)
        idx = add_tensor(self.model, self.sg, name, TT.INT8 if quantized else TT.FLOAT32, weight.shape)
        tensor = self.sg.tensors[idx]
        if quantized:
            tensor.quantization.scale = scales
            tensor.quantization.zeroPoint = np.zeros(rows, dtype=np.int64)
            tensor.quantization.quantizedDimension = 0
        buffer = fb.BufferT()
        tensor.buffer = len(self.model.buffers)
        self.model.buffers.append(buffer)
        if self.external is None:
            buffer.data = weight.view(np.uint8).ravel()
        else:
            # Only offsets go in the FlatBuffer. Its 2 GiB limit does not apply
            # to the aligned float32 matrices appended to the file.
            start = (self.external.tell() + 63) // 64 * 64
            self.external.seek(start)
            buffer.offset = 64 + start
            buffer.size = weight.nbytes
            self.external.write(memoryview(weight))
        bias_name = name + ".bias"
        bias = self.const(self.weights.get_tensor(bias_name)) if bias_name in self.weights.keys() else -1
        return self.op("FULLY_CONNECTED", [x, idx, bias], (self.shape(x)[0], rows),
                       "FullyConnectedOptions", asymmetricQuantizeInputs=quantized)

    def silu(self, x):
        return self.binary("MUL", x, self.op("LOGISTIC", [x], self.shape(x)))

    def residual(self, x, name):
        y = self.linear(self.silu(self.linear(x, name + ".hidden_layer")), name + ".output_layer")
        return self.binary("ADD", y, self.linear(x, name + ".residual_layer"))

    def norm(self, x, name):
        mean = self.mean_channels(self.op("SQUARE", [x], self.shape(x)))
        variance = self.binary("ADD", mean, self.const([1e-6]))
        scale = self.op("RSQRT", [variance], self.shape(variance))
        return self.binary("MUL", self.binary("MUL", x, scale), self.const(self.weights.get_tensor(name + ".weight")))

    def section(self, x, start, rows):
        width = self.shape(x)[1]
        return self.op("SLICE", [x, self.const([start, 0], dtype=np.int32),
                                 self.const([rows, width], dtype=np.int32)], (rows, width))

    def concat(self, tensors):
        return self.op("CONCATENATION", tensors,
                       (sum(self.shape(t)[0] for t in tensors), self.shape(tensors[0])[1]), axis=0)

    def heads_tensor(self, x):
        return self.transpose(self.reshape(x, (1, self.shape(x)[0], self.heads, 64)), (0, 2, 1, 3))

    def rotate(self, x, cos, signed_sin):
        # rotate_half swaps the two 32-channel halves and negates the first.
        idx = self.const((np.arange(64) + 32) % 64, dtype=np.int32)
        swap = self.op("GATHER", [x, idx], self.shape(x), axis=3)
        return self.binary("ADD", self.binary("MUL", x, cos), self.binary("MUL", swap, signed_sin))

    def attention(self, x, name, last):
        n = self.shape(x)[0]
        # The source evaluates queries only at the output positions of its final block.
        query_input = self.section(x, n - FUTURE, FUTURE) if last else x
        queries = self.shape(query_input)[0]
        q = self.heads_tensor(self.linear(query_input, name + ".q"))
        k = self.heads_tensor(self.linear(x, name + ".k"))
        v = self.heads_tensor(self.linear(x, name + ".v"))
        gain = self.const(self.weights.get_tensor(name + ".logn_gain").reshape(1, self.heads, 1, 1))
        q = self.binary("MUL", self.norm(q, name + ".q_norm"), self.binary("MUL", gain, self.length))
        cos, signed_sin = self.cos, self.signed_sin
        if last:
            start = self.const([0, 0, n - queries, 0], dtype=np.int32)
            size = (1, 1, queries, 64)
            extent = self.const(size, dtype=np.int32)
            cos = self.op("SLICE", [cos, start, extent], size)
            signed_sin = self.op("SLICE", [signed_sin, start, extent], size)
        q = self.rotate(q, cos, signed_sin)
        k = self.rotate(self.norm(k, name + ".k_norm"), self.cos, self.signed_sin)
        scores = self.op("BATCH_MATMUL", [q, self.transpose(k, (0, 1, 3, 2))],
                         (1, self.heads, queries, n), "BatchMatMulOptions")
        scores = self.binary("ADD", scores, self.mask)
        probs = self.op("SOFTMAX", [scores], self.shape(scores), beta=1.0)
        y = self.op("BATCH_MATMUL", [probs, v], self.shape(q), "BatchMatMulOptions")
        return self.linear(self.reshape(self.transpose(y, (0, 2, 1, 3)), (queries, self.width)), name + ".o")

    def build(self):
        patches = self.input("patches", (PAST, 48))
        frame = self.input("frame", (1, 11))
        self.mask = self.input("mask", (1, 1, 1, TOKENS))
        self.cos = self.input("cos", (1, 1, TOKENS, 64))
        sin = self.input("sin", (1, 1, TOKENS, 64))
        self.signed_sin = self.binary("MUL", sin, self.const([-1] * 32 + [1] * 32))
        self.length = self.input("length_scale", (1,))
        future = np.zeros((FUTURE, PATCH * 3), dtype="f4")
        future[:, :PATCH] = np.arange(HORIZON).reshape(FUTURE, PATCH) / 8192
        embedded = self.residual(self.concat([patches, self.const(future)]), "input_patch_embedding")
        sentinel = self.const(self.weights.get_tensor("text.sentinel.weight"))
        register = self.const(self.weights.get_tensor("shared.weight")[1:2])
        x = self.concat([sentinel, sentinel, self.residual(frame, "frame.mlp"), self.section(embedded, 0, PAST),
                         register, self.section(embedded, PAST, FUTURE)])
        for i in range(self.layers):
            name = f"encoder.block.{i}.layer."
            last = i + 1 == self.layers
            a = self.attention(self.norm(x, name + "0.layer_norm"), name + "0.self_attention", last)
            if last:
                x = self.section(x, TOKENS - FUTURE, FUTURE)
            x = self.binary("ADD", x, a)
            # With one series the group attention's only allowed key has probability one.
            v = self.linear(self.norm(x, name + "1.layer_norm"), name + "1.self_attention.v")
            x = self.binary("ADD", x, self.linear(v, name + "1.self_attention.o"))
            h = self.linear(self.norm(x, name + "2.layer_norm"), name + "2.mlp.wi")
            x = self.binary("ADD", x, self.linear(self.silu(h), name + "2.mlp.wo"))
        head = self.residual(self.norm(x, "encoder.final_layer_norm"), "output_patch_embedding")
        self.sg.tensors[head].name = "quantile_head"
        self.sg.outputs = [head]
        if self.precision != "f32":
            for code in self.model.operatorCodes:
                if code.builtinCode == OP.FULLY_CONNECTED:
                    code.version = 12

    def save(self, path):
        if self.external is None:
            self.write(path)
            return
        start = (len(pack_model(self.model)) + 16383) // 16384 * 16384
        for buffer in self.model.buffers:
            if buffer.size:
                buffer.offset += start - 64
        header = pack_model(self.model)
        if len(header) > start:
            raise ValueError("external weights overlap the graph")
        with path.open("wb") as dest:
            dest.write(header)
            dest.seek(start)
            self.external.seek(0)
            shutil.copyfileobj(self.external, dest, length=8 << 20)


def export(snapshot, path, precision):
    cfg = json.loads((snapshot / "config.json").read_text())
    with safe_open(snapshot / "model.safetensors", framework="np") as weights, TemporaryFile(dir=path.parent) as data:
        external = data if cfg["d_model"] == 1536 and precision == "f32" else None
        graph = Forecaster(weights, cfg, precision, external)
        graph.build()
        graph.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("precision", choices=("f32", "int8", "int8-block"))
    args = parser.parse_args()
    export(args.snapshot, args.path, args.precision)

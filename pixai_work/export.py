"""Build the fixed 1008px ViTDetCls inference graph from the pinned float32 tensors."""
import sys
from pathlib import Path

import flatbuffers
import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/gpu_graph"))
from gpu_graph_retrofit import OP, TT, add_tensor, fb, make_op


class Graph:
    def __init__(self):
        self.model = fb.ModelT()
        self.model.version = 3
        self.model.description = "PixAI ViTDetCls, RGB NHWC [0,1] -> tag logits"
        self.sg = fb.SubGraphT()
        self.sg.name = "pixai"
        self.sg.tensors = []
        self.sg.operators = []
        self.model.subgraphs = [self.sg]
        self.model.operatorCodes = []
        self.model.buffers = [fb.BufferT()]
        self.constants = {}

    def shape(self, tensor):
        return tuple(self.sg.tensors[tensor].shape)

    def const(self, data, name=None, dtype=np.float32):
        data = np.asarray(data, dtype=dtype)
        key = None
        if data.size <= 64:
            key = (data.dtype.str, data.shape, data.tobytes())
            if key in self.constants:
                return self.constants[key]
        idx = add_tensor(self.model, self.sg, name or f"constant_{len(self.sg.tensors)}",
                         TT.INT32 if dtype == np.int32 else TT.FLOAT32, data.shape)
        buff = fb.BufferT()
        buff.data = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        self.sg.tensors[idx].buffer = len(self.model.buffers)
        self.model.buffers.append(buff)
        if key is not None:
            self.constants[key] = idx
        return idx

    def op(self, kind, inputs, shape, options=None, **fields):
        if len(shape) > 4 or any(dim <= 0 for dim in shape):
            raise ValueError(f"{kind}: invalid static shape {shape}")
        schema = options or "".join(word.title() for word in kind.split("_")) + "Options"
        opts = getattr(fb, schema + "T", lambda: None)()
        for key, value in fields.items():
            if not hasattr(opts, key):
                raise ValueError(f"{schema} has no {key}")
            setattr(opts, key, value)
        out = add_tensor(self.model, self.sg, f"{kind.lower()}_{len(self.sg.operators)}", TT.FLOAT32, shape)
        self.sg.operators.append(make_op(self.model, getattr(OP, kind), inputs, [out],
                                         getattr(fb.BuiltinOptions, schema, 0), opts))
        return out

    def reshape(self, x, shape):
        if np.prod(self.shape(x)) != np.prod(shape):
            raise ValueError(f"cannot reshape {self.shape(x)} to {shape}")
        return self.op("RESHAPE", [x, self.const(shape, dtype=np.int32)], shape)

    def transpose(self, x, perm):
        return self.op("TRANSPOSE", [x, self.const(perm, dtype=np.int32)], [self.shape(x)[i] for i in perm])

    def binary(self, kind, x, y):
        return self.op(kind, [x, y], np.broadcast_shapes(self.shape(x), self.shape(y)))

    def mean_channels(self, x):
        shape = self.shape(x)
        return self.op("MEAN", [x, self.const([len(shape)-1], dtype=np.int32)], (*shape[:-1], 1),
                       "ReducerOptions", keepDims=True)

    def write(self, path):
        # Inline buffers keep this <2 GiB model readable by the GPU compatibility analyzer.
        size = sum(b.data.nbytes for b in self.model.buffers if b.data is not None)
        builder = flatbuffers.Builder(size + (8 << 20))
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        with path.open("wb") as stream:
            stream.write(memoryview(builder.Bytes)[builder.Head():])


class ViTDet(Graph):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights
        self.used = set()
        self.rotations = {}

    def weight(self, name, shape):
        data = self.weights.get_tensor(name)
        if data.dtype != np.float32 or data.shape != tuple(shape):
            raise ValueError(f"{name}: expected float32 {shape}, got {data.dtype} {data.shape}")
        self.used.add(name)
        return data

    def linear(self, x, name, width, parts=1):
        channels = self.shape(x)[-1]
        w = np.array_split(self.weight(name + ".weight", (width, channels)), parts)
        b = np.array_split(self.weight(name + ".bias", (width,)), parts)
        outputs = []
        for i, (weight, bias) in enumerate(zip(w, b)):
            # A spatial 1x1 convolution applies the dense matrix independently to
            # each token. Hybrid per-channel CONV_2D v5 fits the GPU parser.
            rows = weight.shape[0]
            kernel = self.const(weight.reshape(rows, 1, 1, channels), f"{name}.{i}.weight")
            inputs = [x, kernel, self.const(bias, f"{name}.{i}.bias")]
            outputs.append(self.op("CONV_2D", inputs, (*self.shape(x)[:-1], rows), "Conv2DOptions",
                                   padding=fb.Padding.VALID, strideH=1, strideW=1))
        return outputs if parts > 1 else outputs[0]

    def norm(self, x, name):
        centered = self.binary("SUB", x, self.mean_channels(x))
        variance = self.mean_channels(self.op("SQUARE", [centered], self.shape(x)))
        denom = self.binary("ADD", variance, self.const([1e-5]))
        normalized = self.binary("MUL", centered, self.op("RSQRT", [denom], self.shape(denom)))
        scale = self.const(self.weight(name + ".weight", (1024,)))
        bias = self.const(self.weight(name + ".bias", (1024,)))
        return self.binary("ADD", self.binary("MUL", normalized, scale), bias)

    def windows(self, x, inverse=False):
        # [tile row, local row, tile column, local column * channels].
        # The permutation is self-inverse, and a 72x72 grid needs no padding.
        channels = self.shape(x)[-1]
        grid = (1, 1, 5184, channels)
        windows = (9, 1, 576, channels)
        if self.shape(x) != (windows if inverse else grid):
            raise ValueError(f"unexpected window partition input {self.shape(x)}")
        middle = (3, 3, 24, 24 * channels) if inverse else (3, 24, 3, 24 * channels)
        x = self.transpose(self.reshape(x, middle), (0, 2, 1, 3))
        return self.reshape(x, grid if inverse else windows)

    def rotate(self, x, side):
        if side not in self.rotations:
            # Source compute_axial_cis, with rope_interp=True and pretraining side 24.
            freq = 1 / (10000 ** (np.arange(0, 64, 4, dtype=np.float32) / 64))
            y, col = np.indices((side, side), dtype=np.float32)
            angles = np.concatenate([np.outer(c.ravel() * (24/side), freq) for c in (col, y)], axis=-1)
            cos = np.repeat(np.cos(angles), 2, axis=-1)[None, None]
            sin = np.repeat(np.sin(angles), 2, axis=-1)[None, None]
            sin[..., ::2] *= -1
            self.rotations[side] = self.const(cos), self.const(sin)
        cos, sin = self.rotations[side]
        swapped = self.op("GATHER", [x, self.const(np.arange(64) ^ 1, dtype=np.int32)], self.shape(x), axis=3)
        return self.binary("ADD", self.binary("MUL", x, cos), self.binary("MUL", swapped, sin))

    def heads(self, x):
        batch, _, tokens, _ = self.shape(x)
        return self.transpose(self.reshape(x, (batch, tokens, 16, 64)), (0, 2, 1, 3))

    def matmul(self, a, b):
        batch, heads, rows, inner = self.shape(a)
        if self.shape(b)[:3] != (batch, heads, inner):
            raise ValueError(f"matmul {self.shape(a)} x {self.shape(b)}")
        return self.op("BATCH_MATMUL", [a, b], (batch, heads, rows, self.shape(b)[-1]), "BatchMatMulOptions")

    def softmax(self, x):
        return self.op("SOFTMAX", [x], self.shape(x), beta=1.0)

    def attention(self, x, name, side):
        q, k, v = [self.heads(t) for t in self.linear(x, name + ".qkv", 3072, parts=3)]
        q = self.binary("MUL", self.rotate(q, side), self.const([0.125]))
        k = self.transpose(self.rotate(k, side), (0, 1, 3, 2))
        # Bound the global score plane. Every query still sees all 5,184 keys.
        batch, heads, tokens, dim = self.shape(q)
        chunk = 288 if side == 72 else tokens
        attended = []
        for start in range(0, tokens, chunk):
            query = q
            if chunk != tokens:
                size = (batch, heads, chunk, dim)
                query = self.op("SLICE", [q, self.const([0, 0, start, 0], dtype=np.int32),
                                          self.const(size, dtype=np.int32)], size)
            attended.append(self.matmul(self.softmax(self.matmul(query, k)), v))
        merged = (attended[0] if len(attended) == 1 else
                  self.op("CONCATENATION", attended, self.shape(q), axis=2))
        x = self.reshape(self.transpose(merged, (0, 2, 1, 3)), self.shape(x))
        return self.linear(x, name + ".proj", 1024)

    def build(self):
        pixels = add_tensor(self.model, self.sg, "pixels", TT.FLOAT32, (1, 1008, 1008, 3))
        self.sg.inputs = [pixels]
        pixels = self.binary("SUB", self.binary("MUL", pixels, self.const([2])), self.const([1]))
        patch = self.weight("patch_embed.proj.weight", (1024, 3, 14, 14)).transpose(0, 2, 3, 1)
        x = self.op("CONV_2D", [pixels, self.const(patch), self.const(np.zeros(1024))],
                    (1, 72, 72, 1024), "Conv2DOptions", strideH=14, strideW=14, padding=fb.Padding.VALID)
        pos = self.weight("pos_embed", (1, 577, 1024))[:, 1:].reshape(1, 24, 24, 1024)
        x = self.binary("ADD", x, self.const(np.tile(pos, (1, 3, 3, 1))))
        x = self.norm(self.reshape(x, (1, 1, 5184, 1024)), "ln_pre")
        for i in range(32):
            name = f"blocks.{i}"
            windowed = i % 8 != 7
            y = self.norm(x, name + ".norm1")
            y = self.attention(self.windows(y) if windowed else y, name + ".attn", 24 if windowed else 72)
            x = self.binary("ADD", x, self.windows(y, inverse=True) if windowed else y)
            y = self.linear(self.norm(x, name + ".norm2"), name + ".mlp.fc1", 4736)
            y = self.op("GELU", [y], self.shape(y), "GeluOptions", approximate=False)
            x = self.binary("ADD", x, self.linear(y, name + ".mlp.fc2", 1024))

        x = self.norm(x, "head_pool.norm")
        x = self.binary("ADD", x, self.const(self.weight("head_pool.pos_embed", (5184, 1024))[None, None]))
        k, v = [self.heads(t) for t in self.linear(x, "head_pool.kv", 2048, parts=2)]
        q = self.weight("head_pool.q", (1024,)).reshape(1, 16, 1, 64)
        # mean(k*q) * sqrt(d) = q.k / sqrt(d). Both inputs to the final matmul are runtime tensors.
        scores = self.mean_channels(self.binary("MUL", k, self.const(q)))
        scores = self.transpose(self.binary("MUL", scores, self.const([8])), (0, 1, 3, 2))
        pooled = self.reshape(self.matmul(self.softmax(scores), v), (1, 1, 1, 1024))
        pooled = self.linear(pooled, "head_pool.proj", 1024)
        # Keep each OHWI filter below the quantizer's 32 MiB chunking cutoff.
        # 0.9.0 flattens a large filter to 2D before broadcasting the 4D scales.
        groups = self.linear(pooled, "head", 30877, parts=4)
        logits = self.op("CONCATENATION", groups, (1, 1, 1, 30877), axis=3)
        logits = self.reshape(logits, (1, 30877))
        self.sg.tensors[logits].name = "logits"
        # ai-edge-quantizer preserves the opcode table. v5 supports the fp32
        # convolution and the per-output-channel hybrid convolution it produces.
        for code in self.model.operatorCodes:
            if code.builtinCode == OP.CONV_2D:
                code.version = 5
        self.sg.outputs = [logits]
        if self.used != set(self.weights.keys()):
            raise ValueError(f"unexpected checkpoint tensors: {set(self.weights.keys()) - self.used}")


def export(snapshot, path):
    with safe_open(str(snapshot / "model.safetensors"), framework="numpy") as weights:
        graph = ViTDet(weights)
        graph.build()
        graph.write(path)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))

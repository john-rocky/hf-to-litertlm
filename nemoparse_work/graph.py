"""Small static LiteRT builder using the same FlatBuffer helpers as Docling v2."""
import numpy as np

from tools.gpu_graph import gpu_graph_retrofit as tfl

fb, OP, TT = tfl.fb, tfl.OP, tfl.TT


class Graph:
    def __init__(self, weights, int8=False):
        self.weights = weights
        self.int8 = int8
        self.model = fb.ModelT()
        self.model.version = 3
        self.model.operatorCodes = []
        self.model.buffers = [fb.BufferT()]
        self.sg = fb.SubGraphT()
        self.model.subgraphs = [self.sg]
        self.sg.name = "main"
        self.sg.inputs, self.sg.operators, self.sg.tensors = [], [], []

    def write(self, path, *outputs):
        self.sg.outputs = list(outputs)
        tfl.check_topo(self.model, self.sg)
        path.write_bytes(tfl.pack_model(self.model))

    def tensor(self, name, shape, dtype=TT.FLOAT32, data=None):
        return tfl.add_tensor(self.model, self.sg, name, dtype, shape, data)

    def input(self, name, shape, dtype=TT.FLOAT32):
        x = self.tensor(name, shape, dtype)
        self.sg.inputs.append(x)
        return x

    def shape(self, x):
        return self.sg.tensors[x].shape

    def const(self, value, dtype=TT.FLOAT32):
        arr = np.asarray(value, {TT.INT32: np.int32, TT.FLOAT32: np.float32, TT.INT8: np.int8}[dtype])
        return self.tensor(f"c{len(self.sg.tensors)}", arr.shape, dtype, arr)

    def op(self, code, inputs, shape=None, options=None, **attrs):
        opts, kind = None, 0
        if options:
            opts = getattr(fb, options + "OptionsT")()
            kind = getattr(fb.BuiltinOptions, options + "Options")
            for key, value in attrs.items():
                setattr(opts, key, value)
        y = self.tensor(f"{tfl.BN[code]}{len(self.sg.operators)}",
                        self.shape(inputs[0]) if shape is None else shape)
        self.sg.operators.append(tfl.make_op(self.model, code, inputs, [y], kind, opts))
        return y

    def reshape(self, x, *shape):
        return self.op(OP.RESHAPE, [x, self.const(shape, TT.INT32)], shape, "Reshape")

    def transpose(self, x, *axes):
        return self.op(OP.TRANSPOSE, [x, self.const(axes, TT.INT32)],
                       [self.shape(x)[i] for i in axes], "Transpose")

    def slice(self, x, start, shape):
        return self.op(OP.SLICE, [x, self.const(start, TT.INT32), self.const(shape, TT.INT32)],
                       shape, "Slice")

    def cat(self, xs, axis):
        shape = self.shape(xs[0]).copy()
        shape[axis] = sum(self.shape(x)[axis] for x in xs)
        return self.op(OP.CONCATENATION, xs, shape, "Concatenation", axis=axis)

    def add(self, x, y):
        return self.op(OP.ADD, [x, y], options="Add")

    def mul(self, x, y):
        return self.op(OP.MUL, [x, y], options="Mul")

    def norm(self, x, name, eps=1e-6):
        def mean(y):
            return self.op(OP.MEAN, [y, self.const([-1], TT.INT32)],
                           self.shape(y)[:-1] + [1], "Reducer", keepDims=True)

        centered = self.op(OP.SUB, [x, mean(x)], options="Sub")
        var = mean(self.mul(centered, centered))
        inv = self.op(OP.RSQRT, [self.add(var, self.const([eps]))])
        scaled = self.mul(self.mul(centered, inv), self.const(self.weights.get_tensor(name + ".weight")))
        return self.add(scaled, self.const(self.weights.get_tensor(name + ".bias")))

    def matrix(self, weights):
        if not self.int8:
            return self.const(weights)
        # Symmetric per-output-channel storage, with float32 arithmetic.
        scales = np.maximum(np.abs(weights).max(axis=1) / 127, 1e-12)
        w = self.const(np.rint(weights / scales[:, None]), TT.INT8)
        q = self.sg.tensors[w].quantization
        q.scale, q.zeroPoint, q.quantizedDimension = scales, [0] * len(scales), 0
        tfl.opcode_index(self.model, OP.DEQUANTIZE, version=5)
        return self.op(OP.DEQUANTIZE, [w], options="Dequantize")

    def linear(self, x, name, matrix=None, bias=True):
        if matrix is None:
            matrix = self.matrix(self.weights.get_tensor(name + ".weight"))
        b = self.const(self.weights.get_tensor(name + ".bias")) if bias else -1
        return self.op(OP.FULLY_CONNECTED, [x, matrix, b],
                       [self.shape(x)[0], self.shape(matrix)[0]], "FullyConnected")

    def attention(self, q, k, v, mask=None):
        # [heads, queries, width] @ [heads, keys, width]. No causal mask in vision.
        q = self.mul(q, self.const([self.shape(q)[-1] ** -0.5]))
        scores = self.op(OP.BATCH_MATMUL, [q, k], self.shape(q)[:-1] + [self.shape(k)[1]],
                         "BatchMatMul", adjY=True)
        if mask is not None:
            scores = self.add(scores, mask)
        p = self.op(OP.SOFTMAX, [scores], options="Softmax", beta=1.0)
        return self.op(OP.BATCH_MATMUL, [p, v], self.shape(q), "BatchMatMul")

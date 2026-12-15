"""Static, named LiteRT graphs. Keep each shard below FlatBuffers' 2 GiB limit."""

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb

T = fb.TensorType


def record(kind, **fields):
    obj = kind()
    for key, value in fields.items():
        if not hasattr(obj, key):
            raise ValueError(key)
        setattr(obj, key, value)
    return obj


def quantize(w, bits):
    """Symmetric per-channel int8 or consecutive 32-weight int4 blocks."""
    grouped = w if bits == 8 else w.reshape(-1, 32)
    limit = (1 << (bits - 1)) - 1
    scales = np.abs(grouped).max(axis=1) / limit
    if bits == 4:
        scales = scales.clip(min=2**-14).astype(np.float16)
    else:
        scales[scales == 0] = 1
    q = np.rint(grouped / scales[:, None]).clip(-limit, limit).astype(np.int8)
    if bits == 4:
        q = (q[:, ::2] & 15) | (q[:, 1::2] << 4)
    return q, scales


class Graph:
    def __init__(self):
        self.sg = record(fb.SubGraphT, name="main", tensors=[], inputs=[], outputs=[], operators=[])
        self.model = record(
            fb.ModelT, version=3, subgraphs=[self.sg], buffers=[fb.BufferT()], operatorCodes=[]
        )
        self.codes = {}

    def tensor(self, shape, name=None, data=None, dtype=T.FLOAT32, quant=None):
        i = len(self.sg.tensors)
        buf = 0
        if data is not None:
            buf = len(self.model.buffers)
            raw = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
            self.model.buffers.append(record(fb.BufferT, data=raw))
        self.sg.tensors.append(
            record(
                fb.TensorT,
                shape=list(shape),
                hasRank=True,
                name=name or f"t{i}",
                buffer=buf,
                type=dtype,
                quantization=quant,
            )
        )
        return i

    def shape(self, x):
        return self.sg.tensors[x].shape

    def input(self, name, *shape):
        x = self.tensor(shape, name)
        self.sg.inputs.append(x)
        return x

    def constant(self, data, dtype=T.FLOAT32):
        a = np.asarray(data, dtype={T.FLOAT32: np.float32, T.INT32: np.int32, T.FLOAT16: np.float16}[dtype])
        return self.tensor(a.shape, data=a, dtype=dtype)

    def op(self, code, inputs, shape, options=None, version=1, **params):
        if (code, version) not in self.codes:
            number = getattr(fb.BuiltinOperator, code)
            self.codes[code, version] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(
                record(
                    fb.OperatorCodeT,
                    builtinCode=number,
                    deprecatedBuiltinCode=min(number, 127),
                    version=version,
                )
            )
        out = self.tensor(shape)
        op = record(fb.OperatorT, opcodeIndex=self.codes[code, version], inputs=list(inputs), outputs=[out])
        if options:
            op.builtinOptionsType = getattr(fb.BuiltinOptions, options + "Options")
            op.builtinOptions = record(getattr(fb, options + "OptionsT"), **params)
        self.sg.operators.append(op)
        return out

    def reshape(self, x, *shape):
        if np.prod(shape) != np.prod(self.shape(x)):
            raise ValueError((shape, self.shape(x)))
        return self.op("RESHAPE", [x, self.constant(shape, T.INT32)], shape, "Reshape", newShape=list(shape))

    def transpose(self, x, *axes):
        return self.op(
            "TRANSPOSE", [x, self.constant(axes, T.INT32)], [self.shape(x)[i] for i in axes], "Transpose"
        )

    def cut(self, x, axis, start, n):
        size = self.shape(x).copy()
        begin = [0] * len(size)
        begin[axis] = start
        if start + n > size[axis]:
            raise ValueError((start, n, size))
        size[axis] = n
        return self.op(
            "SLICE", [x, self.constant(begin, T.INT32), self.constant(size, T.INT32)], size, "Slice"
        )

    def cat(self, axis, *xs):
        shape = self.shape(xs[0]).copy()
        shape[axis] = sum(self.shape(x)[axis] for x in xs)
        return self.op("CONCATENATION", xs, shape, "Concatenation", axis=axis % len(shape))

    def binary(self, code, x, y):
        return self.op(code, [x, y], np.broadcast_shapes(self.shape(x), self.shape(y)), code.title())

    def mul(self, x, y):
        return self.binary("MUL", x, y)

    def add(self, x, y):
        return self.binary("ADD", x, y)

    def unary(self, code, x):
        return self.op(code, [x], self.shape(x))

    def silu(self, x):
        return self.mul(x, self.unary("LOGISTIC", x))

    def reduce(self, code, x, axes):
        shape = self.shape(x).copy()
        for axis in axes:
            shape[axis] = 1
        return self.op(code, [x, self.constant(axes, T.INT32)], shape, "Reducer", keepDims=True)

    def linear(self, x, w, b=None, bits=None):
        rows, cols = w.shape
        if self.shape(x)[-1] != cols:
            raise ValueError((self.shape(x), w.shape))
        if bits:
            q, scales = quantize(w, bits)
            params = fb.QuantizationParametersT()
            if bits == 8:
                params.scale = scales
                params.zeroPoint = np.zeros(rows, np.int64)
                dtype = T.INT8
            else:
                params.detailsType = fb.QuantizationDetails.BlockwiseQuantization
                params.details = record(
                    fb.BlockwiseQuantizationT,
                    blockSize=32,
                    scales=self.constant(scales, T.FLOAT16),
                    zeroPoints=-1,
                )
                dtype = T.INT4
            weight = self.tensor(w.shape, data=q, dtype=dtype, quant=params)
        else:
            weight = self.constant(w)
        bias = -1 if b is None else self.constant(b)
        return self.op(
            "FULLY_CONNECTED",
            [x, weight, bias],
            self.shape(x)[:-1] + [rows],
            "FullyConnected",
            version=12 if bits == 4 else 9 if bits else 5,
            keepNumDims=True,
            asymmetricQuantizeInputs=bool(bits),
        )

    def write(self, path, **outputs):
        self.sg.outputs = list(outputs.values())
        for name, x in outputs.items():
            self.sg.tensors[x].name = name

        def ports(indices):
            return [record(fb.TensorMapT, name=self.sg.tensors[i].name, tensorIndex=i) for i in indices]

        self.model.signatureDefs = [
            record(
                fb.SignatureDefT,
                signatureKey="serving_default",
                inputs=ports(self.sg.inputs),
                outputs=ports(self.sg.outputs),
            )
        ]
        builder = flatbuffers.Builder(sum(b.data.nbytes for b in self.model.buffers[1:]) + 2**20)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        with path.open("wb") as f:
            f.write(memoryview(builder.Bytes)[builder.Head() :])
        print(path, path.stat().st_size, flush=True)

"""Small static LiteRT emitter. All activation shapes are checked at build time."""

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s


def obj(typ, **kw):
    a = getattr(s, typ + "T")()
    for k, v in kw.items():
        assert hasattr(a, k), (typ, k)
        setattr(a, k, v)
    return a


F = s.TensorType.FLOAT32
I = s.TensorType.INT32


class Model:
    def __init__(self, precision):
        self.p = precision
        self.m = obj(
            "Model",
            version=3,
            description="FastConformer KDA TDT offline",
            subgraphs=[],
            signatureDefs=[],
            buffers=[s.BufferT()],
            operatorCodes=[],
        )
        self.codes = {}

    def write(self, path):
        m = self.m

        def pack(n):
            b = flatbuffers.Builder(n)
            b.Finish(m.Pack(b), file_identifier=b"TFL3")
            return memoryview(b.Bytes)[b.Head() :]

        size = sum(len(b.data) for b in m.buffers if b.data is not None)
        with open(path, "wb") as f:
            if size > 2_000_000_000:
                # Official Buffer.offset/size fields, relative to start of the same file.
                ext = []
                for b in m.buffers:
                    if b.data is not None and b.data.size >= 16384:
                        ext.append((b, b.data))
                        b.offset, b.size, b.data = 64, len(b.data), None
                n = len(pack(8 << 20))
                for b, d in ext:
                    b.offset = (n + 63) // 64 * 64
                    n = b.offset + b.size
                header = pack(8 << 20)
                assert len(header) <= ext[0][0].offset
                f.write(header)
                for b, d in ext:
                    f.seek(b.offset)
                    f.write(d)
            else:
                f.write(pack(size + (12 << 20)))
            print(path, f.tell(), flush=True)


class T:
    __array_priority__ = 1000

    def __init__(self, g, i, shape):
        self.g, self.i, self.sh = g, i, tuple(shape)

    def __add__(self, b):
        return self.g.binary("ADD", self, b)

    __radd__ = __add__

    def __sub__(self, b):
        return self.g.binary("SUB", self, b)

    def __rsub__(self, b):
        return self.g.binary("SUB", b, self)

    def __mul__(self, b):
        return self.g.binary("MUL", self, b)

    __rmul__ = __mul__

    def __truediv__(self, b):
        return self.g.binary("DIV", self, b)

    def unary(self, name):
        return self.g.op(name, [self], self.sh)

    def sigmoid(self):
        return self.unary("LOGISTIC")

    def silu(self):
        return self * self.sigmoid()

    def view(self, *sh):
        assert np.prod(sh) == np.prod(self.sh), (sh, self.sh)
        return self.g.op(
            "RESHAPE", [self, self.g.ints(sh)], sh, "Reshape", newShape=list(sh)
        )

    def tr(self, *p):
        return self.g.op("TRANSPOSE", [self, self.g.ints(p)], [self.sh[i] for i in p])

    def cut(self, axis, a, b):
        assert 0 <= a < b <= self.sh[axis]
        start = [0] * len(self.sh)
        start[axis] = a
        sh = list(self.sh)
        sh[axis] = b - a
        return self.g.op("SLICE", [self, self.g.ints(start), self.g.ints(sh)], sh)

    def pad(self, p):
        sh = [n + a + b for n, (a, b) in zip(self.sh, p, strict=True)]
        return self.g.op("PAD", [self, self.g.ints(p)], sh)

    def reduce(self, name, ax):
        ax = [ax] if isinstance(ax, int) else ax
        sh = list(self.sh)
        for i in ax:
            sh[i] = 1
        return self.g.op(name, [self, self.g.ints(ax)], sh, "Reducer", keepDims=True)

    def mean(self, ax=-1):
        return self.reduce("MEAN", ax)

    def sum(self, ax=-1):
        return self.reduce("SUM", ax)

    def softmax(self):
        return self.g.op("SOFTMAX", [self], self.sh, "Softmax", beta=1.0)

    def mm(self, y, ty=False):
        y = self.g.tensor(y)
        assert self.sh[-1] == y.sh[-1 if ty else -2]
        return self.g.op(
            "BATCH_MATMUL",
            [self, y],
            (*self.sh[:-1], y.sh[-2 if ty else -1]),
            "BatchMatMul",
            adjY=ty,
        )

    def norm(self, w, b, eps=1e-5, scale=1.0):
        x = self * scale if scale != 1 else self
        d = x - x.mean()
        return d * ((d * d).mean() + eps * scale * scale).unary("RSQRT") * w + b


class Graph:
    def __init__(self, model, key):
        self.model = model
        m = model.m
        self.sg = obj(
            "SubGraph", name=key, tensors=[], operators=[], inputs=[], outputs=[]
        )
        self.sig = obj(
            "SignatureDef",
            signatureKey=key,
            inputs=[],
            outputs=[],
            subgraphIndex=len(m.subgraphs),
        )
        m.subgraphs.append(self.sg)
        m.signatureDefs.append(self.sig)

    def new(self, sh, dtype=F, name="", buffer=0, quant=None):
        assert len(sh) <= 4 and all(int(n) > 0 for n in sh), sh
        i = len(self.sg.tensors)
        self.sg.tensors.append(
            obj(
                "Tensor",
                name=name or "t" + str(i),
                shape=list(sh),
                hasRank=True,
                type=dtype,
                buffer=buffer,
                quantization=quant,
            )
        )
        return T(self, i, sh)

    def input(self, name, sh, dtype=F):
        x = self.new(sh, dtype, name)
        self.sg.inputs.append(x.i)
        self.sig.inputs.append(obj("TensorMap", name=name, tensorIndex=x.i))
        return x

    def outputs(self, **outputs):
        for name, x in outputs.items():
            self.sg.tensors[x.i].name = name
            self.sg.outputs.append(x.i)
            self.sig.outputs.append(obj("TensorMap", name=name, tensorIndex=x.i))

    def const(self, v, dt=F, quant=None, name=""):
        typ = {
            F: np.float32,
            I: np.int32,
            s.TensorType.FLOAT16: np.float16,
            s.TensorType.INT8: np.int8,
        }[dt]
        v = np.ascontiguousarray(v, dtype=typ)
        if dt in (F, s.TensorType.FLOAT16):
            assert np.isfinite(v).all() and np.abs(v).max() <= 65504, (name, v.shape)
        buf = self.model.m.buffers
        buf.append(obj("Buffer", data=v.reshape(-1).view("uint8")))
        return self.new(v.shape, dt, name, len(buf) - 1, quant)

    def tensor(self, x):
        return x if isinstance(x, T) else self.const(x)

    def ints(self, x):
        return self.const(x, I)

    def op(self, name, args, sh, opt=None, dt=F, version=1, **kw):
        code = getattr(s.BuiltinOperator, name)
        key = code, version
        if key not in self.model.codes:
            self.model.codes[key] = len(self.model.m.operatorCodes)
            self.model.m.operatorCodes.append(
                obj(
                    "OperatorCode",
                    builtinCode=code,
                    deprecatedBuiltinCode=min(code, 127),
                    version=version,
                )
            )
        y = self.new(sh, dt)
        op = obj(
            "Operator",
            opcodeIndex=self.model.codes[key],
            inputs=[x.i if x is not None else -1 for x in args],
            outputs=[y.i],
        )
        if opt:
            op.builtinOptionsType = getattr(s.BuiltinOptions, opt + "Options")
            op.builtinOptions = obj(opt + "Options", **kw)
        self.sg.operators.append(op)
        return y

    def binary(self, name, x, y):
        a, b = self.tensor(x), self.tensor(y)
        return self.op(
            name,
            [a, b],
            np.broadcast_shapes(a.sh, b.sh),
            name.title() if name in ("ADD", "SUB", "DIV", "MUL") else None,
        )

    def cat(self, seq, ax):
        sh = list(seq[0].sh)
        ax = ax % len(sh)
        sh[ax] = sum(x.sh[ax] for x in seq)
        return self.op("CONCATENATION", seq, sh, "Concatenation", axis=ax)

    def weight(self, w, hybrid=False, name=""):
        if self.model.p == "f16":
            return self.op(
                "DEQUANTIZE",
                [self.const(w, s.TensorType.FLOAT16, name=name)],
                w.shape,
                version=3,
            )
        if hybrid:
            a = w.reshape(len(w), -1)
            scale = np.maximum(np.abs(a).max(1) / 127.0, 1e-12).astype("f")
            q = (
                np.rint(a / scale[:, None])
                .clip(-127, 127)
                .astype("int8")
                .reshape(w.shape)
            )
            info = obj(
                "QuantizationParameters",
                scale=scale,
                zeroPoint=np.zeros(len(w), np.int64),
                quantizedDimension=0,
            )
            return self.const(q, s.TensorType.INT8, info, name)
        return self.const(w, name=name)

    def fc(self, x, w, b=None, name="", quant=True):
        assert x.sh[-1] == w.shape[1] and len(w.shape) == 2, (x.sh, w.shape)
        hybrid = quant and self.model.p == "i8"
        return self.op(
            "FULLY_CONNECTED",
            [x, self.weight(w, hybrid, name), None if b is None else self.const(b)],
            (*x.sh[:-1], len(w)),
            "FullyConnected",
            keepNumDims=True,
            asymmetricQuantizeInputs=hybrid,
            version=12 if hybrid else 5,
        )

    def conv(
        self,
        x,
        w,
        b=None,
        stride=(1, 1),
        same=False,
        dw=False,
        quant=False,
        dilation=(1, 1),
    ):
        # Filter layout is PyTorch OIHW. Activations are NHWC.
        co, ci, h, k = w.shape
        assert ci == (1 if dw else x.sh[-1])
        if dw:
            assert x.sh[-1] == co
        w = w.transpose((1, 2, 3, 0) if dw else (0, 2, 3, 1))
        hybrid = quant and self.model.p == "i8"
        dims = [
            (n - 1 - (0 if same else d * (f - 1))) // s0 + 1
            for n, f, s0, d in zip(x.sh[1:3], (h, k), stride, dilation)
        ]
        kwargs = dict(
            strideH=stride[0],
            strideW=stride[1],
            padding=s.Padding.SAME if same else s.Padding.VALID,
            dilationHFactor=dilation[0],
            dilationWFactor=dilation[1],
        )
        if dw:
            kwargs["depthMultiplier"] = 1
        return self.op(
            "DEPTHWISE_CONV_2D" if dw else "CONV_2D",
            [x, self.weight(w, hybrid), self.const(np.zeros(co) if b is None else b)],
            (x.sh[0], *dims, co),
            "DepthwiseConv2D" if dw else "Conv2D",
            version=5 if hybrid else (2 if max(dilation) > 1 else 1),
            **kwargs,
        )

"""Small fixed-shape LiteRT FlatBuffer writer for OpenOCRv2. NHWC throughout."""

from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S
from safetensors.numpy import load_file

F = S.TensorType.FLOAT32
I = S.TensorType.INT32


def obj(cls, **fields):
    val = cls()
    for k, v in fields.items():
        assert hasattr(val, k), k
        setattr(val, k, v)
    return val


class Weights(dict):
    """Fail closed if a Tensor in the validated inventory stops being used."""

    def __init__(self, source):
        super().__init__(
            (k.removeprefix("model."), v.astype(np.float32, copy=False))
            for k, v in load_file(source / "model.safetensors").items()
        )
        self.remaining = set(self)

    def __getitem__(self, key):
        self.remaining.discard(key)
        return super().__getitem__(key)


class Graph:
    def __init__(self, source, precision):
        self.w = Weights(source)
        self.half = precision == "fp16"
        self.m = obj(
            S.ModelT,
            version=3,
            description="OpenOCRv2 " + source.name + " " + precision,
            buffers=[S.BufferT()],
            subgraphs=[],
            operatorCodes=[],
            signatureDefs=[],
        )
        self.codes = {}
        self.shared = {}

    def start(self, signature):
        self.sg = obj(S.SubGraphT, name=signature, tensors=[], operators=[], inputs=[], outputs=[])
        self.m.subgraphs.append(self.sg)

    def tensor(self, shape, dtype=F, name="", buffer=0):
        i = len(self.sg.tensors)
        self.sg.tensors.append(
            obj(S.TensorT, name=name or f"t{i}", type=dtype, hasRank=True, shape=list(shape), buffer=buffer)
        )
        return i

    def input(self, name, shape, dtype=F):
        i = self.tensor(shape, dtype, name)
        self.sg.inputs.append(i)
        return i

    def shape(self, i):
        return tuple(self.sg.tensors[i].shape)

    def const(self, a, dtype=F, name=""):
        a = np.ascontiguousarray(
            a, dtype={F: np.float32, I: np.int32, S.TensorType.FLOAT16: np.float16}[dtype]
        )
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite constant {name}")
        # The same folded weight occupies one buffer across all signatures.
        if name in self.shared:
            return self.tensor(a.shape, dtype, name, self.shared[name])
        if name:
            self.shared[name] = len(self.m.buffers)
        self.m.buffers.append(obj(S.BufferT, data=a.reshape(-1).view(np.uint8)))
        return self.tensor(a.shape, dtype, name, len(self.m.buffers) - 1)

    def weight(self, a, name):
        if self.half:
            with np.errstate(over="raise"):
                try:
                    half = self.const(a, S.TensorType.FLOAT16, name)
                except FloatingPointError as exc:
                    raise FloatingPointError(f"half precision overflow in {name}") from exc
            return self.op("DEQUANTIZE", [half], a.shape, version=3)
        return self.const(a, F, name)

    def op(self, key, inputs, shape, opt=None, dtype=F, version=1, **kw):
        if (key, version) not in self.codes:
            self.codes[key, version] = len(self.m.operatorCodes)
            code = getattr(S.BuiltinOperator, key)
            self.m.operatorCodes.append(
                obj(S.OperatorCodeT, builtinCode=code, deprecatedBuiltinCode=min(code, 127), version=version)
            )
        y = self.tensor(shape, dtype)
        op = obj(S.OperatorT, opcodeIndex=self.codes[key, version], inputs=inputs, outputs=[y])
        if opt:
            opt += "Options"
            op.builtinOptionsType = getattr(S.BuiltinOptions, opt)
            op.builtinOptions = obj(getattr(S, opt + "T"), **kw)
        self.sg.operators.append(op)
        return y

    def finish(self, **out):
        self.sg.outputs = list(out.values())
        for name, i in out.items():
            self.sg.tensors[i].name = name

        def maps(ids):
            return [obj(S.TensorMapT, name=self.sg.tensors[i].name, tensorIndex=i) for i in ids]

        self.m.signatureDefs.append(
            obj(
                S.SignatureDefT,
                signatureKey=self.sg.name,
                subgraphIndex=len(self.m.subgraphs) - 1,
                inputs=maps(self.sg.inputs),
                outputs=maps(self.sg.outputs),
            )
        )

    def write(self, path):
        if self.w.remaining:
            raise ValueError(f"unused tensors {sorted(self.w.remaining)}")
        b = flatbuffers.Builder(1024)
        b.Finish(self.m.Pack(b), file_identifier=b"TFL3")
        path = Path(path)
        path.write_bytes(b.Output())
        print(path, path.stat().st_size, [sg.name for sg in self.m.subgraphs], flush=True)

    def unary(self, key, x, opt=None, **kw):
        return self.op(key, [x], self.shape(x), opt, **kw)

    def binary(self, key, x, y):
        return self.op(
            key,
            [x, y],
            np.broadcast_shapes(self.shape(x), self.shape(y)),
            key.title() if key in ["ADD", "MUL", "SUB", "DIV"] else None,
        )

    def mul(self, x, y):
        return self.binary("MUL", x, y)

    def add(self, x, y):
        return self.binary("ADD", x, y)

    def sub(self, x, y):
        return self.binary("SUB", x, y)

    def reshape(self, x, *shape):
        assert np.prod(self.shape(x)) == np.prod(shape), (self.shape(x), shape)
        return self.op(
            "RESHAPE",
            [x, self.const(shape, I)],
            shape,
            "Reshape",
            dtype=self.sg.tensors[x].type,
            newShape=list(shape),
        )

    def transpose(self, x, *perm):
        return self.op("TRANSPOSE", [x, self.const(perm, I)], [self.shape(x)[i] for i in perm])

    def gather(self, x, index, axis=0):
        shape = self.shape(x)
        return self.op(
            "GATHER", [x, index], shape[:axis] + self.shape(index) + shape[axis + 1 :], "Gather", axis=axis
        )

    def cat(self, *xs):
        s = self.shape(xs[0])
        assert all(self.shape(i)[:-1] == s[:-1] for i in xs)
        return self.op(
            "CONCATENATION",
            list(xs),
            s[:-1] + (sum(self.shape(i)[-1] for i in xs),),
            "Concatenation",
            axis=len(s) - 1,
        )

    def slice(self, x, start, n):
        shape = self.shape(x)
        size = shape[:-1] + (n,)
        return self.op(
            "SLICE", [x, self.const([0] * (len(shape) - 1) + [start], I), self.const(size, I)], size
        )

    def pad(self, x, t, b, l, r):
        N, H, W, C = self.shape(x)
        return self.op(
            "PAD", [x, self.const([[0, 0], [t, b], [l, r], [0, 0]], I)], (N, H + t + b, W + l + r, C)
        )

    def conv(self, x, name, bn=None, stride=(1, 1), relu=False, weights=None, divisor=1):
        w = self.w[name + ".weight"] if weights is None else weights
        bias = self.w[name + ".bias"] if name + ".bias" in self.w else np.zeros(len(w), np.float32)
        if bn:
            # Evaluation uses running statistics. The counter is training
            # state and must be a valid scalar even though it has no multiplier.
            if self.w[bn + ".num_batches_tracked"].item() < 0:
                raise ValueError(f"{bn}: negative batch counter")
            scale = self.w[bn + ".weight"] / np.sqrt(self.w[bn + ".running_var"] + 1e-5)
            bias = (bias - self.w[bn + ".running_mean"]) * scale + self.w[bn + ".bias"]
            w = w * scale[:, None, None, None]
        if divisor != 1:
            w, bias = w / divisor, bias / divisor
        O, C, K, L = w.shape
        depth = C == 1 and self.shape(x)[3] != 1
        assert self.shape(x)[3] == (O if depth else C)
        # PyTorch symmetric padding differs from SAME for even, strided inputs.
        ph, pw = (K - 1) // 2, (L - 1) // 2
        same = stride == (1, 1) and K % 2 and L % 2
        if not same and (ph or pw):
            x = self.pad(x, ph, ph, pw, pw)
        N, H, W, _ = self.shape(x)
        sy, sx = stride
        if not same:
            H, W = (H - K) // sy + 1, (W - L) // sx + 1
        kernel = w.transpose(1, 2, 3, 0) if depth else w.transpose(0, 2, 3, 1)
        args = [x, self.weight(kernel, name + ".kernel"), self.weight(bias, name + ".bias")]
        return self.op(
            "DEPTHWISE_CONV_2D" if depth else "CONV_2D",
            args,
            (N, H, W, O),
            "DepthwiseConv2D" if depth else "Conv2D",
            strideH=sy,
            strideW=sx,
            padding=S.Padding.SAME if same else S.Padding.VALID,
            fusedActivationFunction=int(relu),
            **({"depthMultiplier": 1} if depth else {}),
        )

    def fc(self, x, name):
        w = self.w[name + ".weight"]
        assert w.shape[1] == self.shape(x)[-1]
        args = [x, self.weight(w, name + ".kernel")]
        if name + ".bias" in self.w:
            args.append(self.weight(self.w[name + ".bias"], name + ".bias"))
        return self.op(
            "FULLY_CONNECTED",
            args,
            self.shape(x)[:-1] + (len(w),),
            "FullyConnected",
            keepNumDims=True,
            version=5,
        )

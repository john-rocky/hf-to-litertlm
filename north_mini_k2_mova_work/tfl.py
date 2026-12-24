"""tfl.py: a small TFLite graph writer on the schema's object API: ordinary ops, the "moe" custom op and odml.* composites with their
decompositions, constants inline or as ranges of one weight region behind the flatbuffer (Buffer.offset / size, from the start of
the .tflite)."""
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S
from flatbuffers import flexbuffers

OP, TT = S.BuiltinOperator, S.TensorType
F32, F16, I32, I8, I4, BOOL = TT.FLOAT32, TT.FLOAT16, TT.INT32, TT.INT8, TT.INT4, TT.BOOL
NP = {F32: np.float32, F16: np.float16, I32: np.int32, I8: np.int8}
OPTS = {
    "FULLY_CONNECTED": ("FullyConnectedOptions", 5), "MUL": ("MulOptions", 1), "ADD": ("AddOptions", 1), "SUB": ("SubOptions", 1),
    "DIV": ("DivOptions", 1), "SOFTMAX": ("SoftmaxOptions", 1), "CONCATENATION": ("ConcatenationOptions", 1),
    "BATCH_MATMUL": ("BatchMatMulOptions", 1), "MEAN": ("ReducerOptions", 1), "SUM": ("ReducerOptions", 1), "TOPK_V2": ("TopKV2Options", 1),
    "ABS": ("AbsOptions", 1), "EXP": ("ExpOptions", 1), "SELECT_V2": ("SelectV2Options", 1), "NOT_EQUAL": ("NotEqualOptions", 1),
}


class Model:
    def __init__(self, data_start):
        self.m = S.ModelT()
        self.m.version = 3
        self.m.description = b"litertlm writer"
        self.m.subgraphs, self.m.signatureDefs, self.m.operatorCodes, self.m.metadata = [], [], [], []
        self.m.buffers = [S.BufferT()]
        self.codes, self.inline, self.ext = {}, {}, {}
        self.data_start = data_start

    def code(self, name, custom=None):
        key = (name, custom)
        if key not in self.codes:
            c = S.OperatorCodeT()
            b = getattr(OP, name)
            c.builtinCode, c.deprecatedBuiltinCode = b, min(b, 127)
            c.version = OPTS.get(name, (None, 1))[1]
            c.customCode = custom.encode() if custom else None
            self.codes[key] = len(self.m.operatorCodes)
            self.m.operatorCodes.append(c)
        return self.codes[key]

    def inline_buffer(self, raw):
        if raw not in self.inline:
            b = S.BufferT()
            b.data = np.frombuffer(raw, np.uint8)
            self.inline[raw] = len(self.m.buffers)
            self.m.buffers.append(b)
        return self.inline[raw]

    def region_buffer(self, off, size):
        """A range of the weight region: off counts from the region's start."""
        if (off, size) not in self.ext:
            b = S.BufferT()
            b.offset, b.size = self.data_start + off, size
            self.ext[(off, size)] = len(self.m.buffers)
            self.m.buffers.append(b)
        return self.ext[(off, size)]

    def pack(self):
        fb = flatbuffers.Builder(64 << 20)
        fb.Finish(self.m.Pack(fb), b"TFL3")
        return bytes(fb.Output())


class T:
    """A tensor of a graph: its index and its shape."""

    def __init__(self, i, shape, ty):
        self.i, self.shape, self.ty = i, list(shape), ty


class Graph:
    def __init__(self, model, name):
        self.M, self.name = model, name
        self.g = S.SubGraphT()
        self.g.name = name.encode()
        self.g.tensors, self.g.operators, self.g.inputs, self.g.outputs = [], [], [], []
        self.index = len(model.m.subgraphs)
        model.m.subgraphs.append(self.g)
        self.consts, self.weights = {}, {}

    # ---- tensors
    def tensor(self, shape, ty=F32, name=None, buffer=0, quant=None):
        t = S.TensorT()
        t.shape = np.array(shape, np.int32)
        t.type, t.buffer, t.hasRank = ty, buffer, True
        t.name = (name or f"{self.name}/t{len(self.g.tensors)}").encode()
        t.quantization = quant
        self.g.tensors.append(t)
        return T(len(self.g.tensors) - 1, shape, ty)

    def input(self, shape, ty, name):
        t = self.tensor(shape, ty, f"{self.name}_{name}")
        self.g.inputs.append(t.i)
        return t

    def const(self, v, ty=F32, shape=None):
        a = np.asarray(v, NP[ty])
        if shape is not None:
            a = a.reshape(shape)
        key = (a.tobytes(), a.shape, ty)
        if key not in self.consts:
            self.consts[key] = self.tensor(a.shape, ty, buffer=self.M.inline_buffer(key[0]))
        return self.consts[key]

    def region(self, name, shape, ty, off, size, quant=None):
        key = (name, tuple(shape), off)
        if key not in self.weights:
            self.weights[key] = self.tensor(shape, ty, f"{name}", self.M.region_buffer(off, size), quant)
        return self.weights[key]

    # ---- ops
    def op(self, name, ins, outs, custom=None, custom_options=None, **kw):
        o = S.OperatorT()
        o.opcodeIndex = self.M.code(name, custom)
        o.inputs = np.array([t.i if isinstance(t, T) else -1 for t in ins], np.int32)
        o.outputs = np.array([t.i for t in outs], np.int32)
        if name in OPTS:
            cls = OPTS[name][0]
            opt = getattr(S, cls + "T")()
            for k, v in kw.items():
                assert hasattr(opt, k), (cls, k)
                setattr(opt, k, v)
            if name in ("SELECT_V2", "NOT_EQUAL", "TOPK_V2", "ABS", "EXP"):
                pass
            o.builtinOptionsType = getattr(S.BuiltinOptions, cls)
            o.builtinOptions = opt
        else:
            assert not kw, (name, kw)
        if custom_options is not None:
            o.customOptions = np.frombuffer(custom_options, np.uint8)
            o.customOptionsFormat = S.CustomOptionsFormat.FLEXBUFFERS
        self.g.operators.append(o)
        return outs[0] if len(outs) == 1 else outs

    def un(self, name, x, **kw):
        return self.op(name, [x], [self.tensor(x.shape)], **kw)

    def bin(self, name, x, y):
        s = list(np.broadcast_shapes(tuple(x.shape), tuple(y.shape)))
        return self.op(name, [x, y], [self.tensor(s, x.ty)])

    def reshape(self, x, shape):
        if list(shape) == x.shape:
            return x
        assert np.prod(shape) == np.prod(x.shape), (x.shape, shape)
        return self.op("RESHAPE", [x, self.const(shape, I32)], [self.tensor(shape, x.ty)])

    def transpose(self, x, perm):
        return self.op("TRANSPOSE", [x, self.const(perm, I32)], [self.tensor([x.shape[p] for p in perm], x.ty)])

    def slice(self, x, begin, size):
        return self.op("SLICE", [x, self.const(begin, I32), self.const(size, I32)], [self.tensor(size, x.ty)])

    def concat(self, xs, axis):
        s = list(xs[0].shape)
        s[axis] = sum(x.shape[axis] for x in xs)
        return self.op("CONCATENATION", xs, [self.tensor(s, xs[0].ty)], axis=axis)

    def reduce(self, name, x, axis, keep):
        s = [d for i, d in enumerate(x.shape) if keep or i != axis]
        if keep:
            s[axis] = 1
        return self.op(name, [x, self.const([axis], I32)], [self.tensor(s)], keepDims=keep)

    def fc(self, x, w, rows):
        return self.op("FULLY_CONNECTED", [x, w, None], [self.tensor(x.shape[:-1] + [rows])], keepNumDims=True)

    def topk(self, x, k):
        s = x.shape[:-1] + [k]
        return self.op("TOPK_V2", [x, self.const([k], I32)], [self.tensor(s), self.tensor(s, I32)])

    def composite(self, name, ins, outs, attrs, body):
        """outs: [(shape, type)]. body(graph, inputs) -> outputs builds the decomposition in its own subgraph."""
        d = Graph(self.M, f"{name}.impl_{len(self.M.m.subgraphs)}")
        di = []
        for t in ins:
            u = d.tensor(t.shape, t.ty)
            d.g.inputs.append(u.i)
            di.append(u)
        do = body(d, di)
        assert [o.shape for o in do] == [list(s) for s, _ in outs], (name, [o.shape for o in do], outs)
        d.finish(do)
        o = S.OperatorT()
        o.opcodeIndex = self.M.code("STABLEHLO_COMPOSITE")
        res = [self.tensor(s, ty) for s, ty in outs]
        o.inputs = np.array([t.i for t in ins], np.int32)
        o.outputs = np.array([t.i for t in res], np.int32)
        c = S.StableHLOCompositeOptionsT()
        c.name = name.encode()
        c.decompositionSubgraphIndex = d.index
        c.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attrs)), np.uint8)
        c.compositeAttributesFormat = S.CustomOptionsFormat.FLEXBUFFERS
        c.version = 0
        o.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
        o.builtinOptions2 = c
        self.g.operators.append(o)
        return res[0] if len(res) == 1 else res

    def finish(self, outputs):
        self.g.outputs = np.array([t.i for t in outputs], np.int32)
        self.g.inputs = np.array(self.g.inputs, np.int32)

    def signature(self, key, ins, outs):
        """ins / outs: [(name, T)]"""
        sd = S.SignatureDefT()
        sd.signatureKey, sd.subgraphIndex = key.encode(), self.index
        sd.inputs, sd.outputs = [], []
        for dst, xs in ((sd.inputs, ins), (sd.outputs, outs)):
            for n, t in xs:
                e = S.TensorMapT()
                e.name, e.tensorIndex = n.encode(), t.i
                dst.append(e)
        self.M.m.signatureDefs.append(sd)
        self.finish([t for _, t in outs])


def per_channel(scales):
    q = S.QuantizationParametersT()
    q.scale = np.asarray(scales, np.float32)
    q.zeroPoint = np.zeros(len(q.scale), np.int64)
    q.quantizedDimension = 0
    return q


def blockwise(scales_tensor, block, shape=None):
    """shape None: a 2-D weight. shape [1, 1, 1, B]: the experts of a "moe" op, whose scales tensor is also an input of the op."""
    q = S.QuantizationParametersT()
    d = S.BlockwiseQuantizationT()
    d.scales, d.zeroPoints, d.blockSize = scales_tensor.i, -1, block
    if shape is not None:
        d.blockShape = np.array(shape, np.int32)
    q.detailsType = S.QuantizationDetails.BlockwiseQuantization
    q.details = d
    q.quantizedDimension = 0
    return q


# ------------------------------------------------------------------------------------------------------- the composites

def rms_norm(g, x, w, eps):
    def body(d, i):
        x, w = i
        m = d.reduce("MEAN", d.bin("MUL", x, x), len(x.shape) - 1, True)
        r = d.un("RSQRT", d.bin("ADD", m, d.const(eps, F32, ())))
        return [d.bin("MUL", d.bin("MUL", x, r), w)]
    return g.composite("odml.rms_norm", [x, w], [(x.shape, F32)], {"epsilon": float(np.float32(eps))}, body)


def rope(g, x, pos, theta):
    """x [1, H, T, hd], pos [1, T]; the first and the second half of a head are rotated together."""
    hd = x.shape[-1]
    inv = 1.0 / (np.float32(theta) ** (np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd)))

    def body(d, i):
        x, p = i
        H, n = x.shape[1], x.shape[2]
        pf = d.op("CAST", [d.reshape(p, [1, 1, n, 1])], [d.tensor([1, 1, n, 1])])
        a = d.bin("MUL", pf, d.const(inv.astype(np.float32), F32, (1, 1, 1, hd // 2)))
        c, s = d.un("COS", a), d.un("SIN", a)
        x1 = d.slice(x, [0, 0, 0, 0], [1, H, n, hd // 2])
        x2 = d.slice(x, [0, 0, 0, hd // 2], [1, H, n, hd // 2])
        y1 = d.bin("SUB", d.bin("MUL", x1, c), d.bin("MUL", x2, s))
        y2 = d.bin("ADD", d.bin("MUL", x2, c), d.bin("MUL", x1, s))
        return [d.concat([y1, y2], 3)]
    return g.composite("odml.rope", [x, pos], [(x.shape, F32)],
                       {"max_timescale": float(theta), "min_timescale": 1.0, "proportion": 1.0}, body)


def cache_update(g, k, v, param, kc, vc, ks, vs):
    """k, v [1, KV, T, hd]; caches K [1, KV, C, hd], V [1, KV, hd, C]."""
    def body(d, i):
        k, v, _, kc, vc, ks, vs = i
        kn = d.op("DYNAMIC_UPDATE_SLICE", [kc, k, ks], [d.tensor(kc.shape)])
        vt = d.reshape(v, [1, v.shape[1], v.shape[3], 1]) if v.shape[2] == 1 else d.transpose(v, [0, 1, 3, 2])
        return [kn, d.op("DYNAMIC_UPDATE_SLICE", [vc, vt, vs], [d.tensor(vc.shape)])]
    return g.composite("odml.cache_update", [k, v, param, kc, vc, ks, vs], [(kc.shape, F32), (vc.shape, F32)],
                       {"cache_size": kc.shape[2], "head_size": kc.shape[3], "is_ring_buffer": False,
                        "kv_cache_batch_size": kc.shape[1]}, body)


def sdpa(g, q, kc, vc, mask, param):
    """q [1, H, T, hd], already times hd^-0.5; mask BOOL [1, 1, T, C]."""
    def body(d, i):
        q, kc, vc, mask, _ = i
        H, n, hd = q.shape[1:]
        KV, C = kc.shape[1], kc.shape[2]
        r = H // KV
        qp = d.reshape(q, [1, KV, r * n, hd])
        mf = d.op("CAST", [mask], [d.tensor(mask.shape)])
        mr = d.concat([mf] * r, 1)
        mb = d.op("NOT_EQUAL", [mr, d.const(0.0, F32, ())], [d.tensor(mr.shape, BOOL)])
        mb = d.reshape(mb, [1, 1, r * n, C])
        s = d.op("BATCH_MATMUL", [qp, kc], [d.tensor([1, KV, r * n, C])], adjX=False, adjY=True)
        s = d.op("SELECT_V2", [mb, s, d.const(-10000.0, F32, ())], [d.tensor(s.shape)])
        p = d.un("SOFTMAX", s, beta=1.0)
        o = d.op("BATCH_MATMUL", [p, vc], [d.tensor([1, KV, r * n, hd])], adjX=False, adjY=True)
        return [d.reshape(o, [1, H, n, hd])]
    return g.composite("odml.sdpa_transposed", [q, kc, vc, mask, param], [(q.shape, F32)],
                       {"from_cache_update": True, "is_causal": True, "k_ts_idx": 2, "v_ts_idx": 3}, body)


def swiglu(g, x, gate):
    def body(d, i):
        x = i[0]
        s = x.shape[:-1] + [gate]
        a = d.slice(x, [0] * len(s), s)
        b = d.slice(x, [0] * (len(s) - 1) + [gate], s)
        return [d.bin("MUL", d.bin("MUL", a, d.un("LOGISTIC", a)), b)]
    return g.composite("odml.swiglu", [x], [(x.shape[:-1] + [gate], F32)], {"gate_size": gate}, body)

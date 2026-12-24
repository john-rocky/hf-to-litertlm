"""The graph of the published files, to recognize them, and the new one with states updated in place."""
from types import SimpleNamespace
import re
import copy
import hashlib

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S
from flatbuffers import flexbuffers

OP, TT = S.BuiltinOperator, S.TensorType
TTN = {v: k for k, v in vars(TT).items() if isinstance(v, int)}
F32, I32, BOOL = TT.FLOAT32, TT.INT32, TT.BOOL
NPT = {F32: np.float32, I32: np.int32, BOOL: np.bool_, TT.FLOAT16: np.float16}


GDU_SCALE = 2.0 ** 60


def txt(x):
    return x.decode() if isinstance(x, (bytes, bytearray)) else (x or "")


class V:
    """A tensor of the graph under construction."""
    __slots__ = ("i", "shape", "ty")

    def __init__(self, i, shape, ty):
        self.i, self.shape, self.ty = i, tuple(int(d) for d in shape), ty

    def __repr__(self):
        return f"t{self.i}:{TTN[self.ty]}{list(self.shape)}"


class SharedQuant(S.QuantizationParametersT):
    """Serialize shared per-row scales just once, including the token table."""
    def Pack(self, builder):
        if getattr(self, "builder", None) is not builder:
            self.offset = super().Pack(builder)
            self.builder = builder
        return self.offset


class New:
    """The model under construction."""

    def __init__(self, src, n_sig):
        self.src, self.n_sig = src, n_sig
        self.buffers = [S.BufferT()]
        self.scales = {}
        self.buf_of, self.code_of, self.codes = {}, {}, []
        self.graphs, self.decomp, self.decomp_of, self.sigs = [], [], {}, []

    def buffer(self, key, make):
        if key not in self.buf_of:
            self.buffers.append(make())
            self.buf_of[key] = len(self.buffers) - 1
        return self.buf_of[key]

    def data(self, raw):
        def make():
            b = S.BufferT()
            b.data = np.frombuffer(raw, np.uint8)
            return b
        return self.buffer(("d", hashlib.sha256(raw).digest()), make)

    def outside(self, buf):
        def make():
            b = S.BufferT()
            b.offset, b.size = buf.offset, buf.size
            return b
        return self.buffer(("x", buf.offset, buf.size), make)

    def code(self, builtin, custom=None, version=1):
        key = (builtin, custom, version)
        if key not in self.code_of:
            c = S.OperatorCodeT()
            c.builtinCode = builtin
            c.deprecatedBuiltinCode = min(builtin, 127)
            c.version, c.customCode = version, custom
            self.codes.append(c)
            self.code_of[key] = len(self.codes) - 1
        return self.code_of[key]

    def decomposition(self, key, build):
        """Index of a decomposition subgraph, built once per key."""
        if key not in self.decomp_of:
            g = Graph(self, "decomp_" + "_".join(str(k) for k in key).replace(" ", ""))
            ins, outs = build(g)
            g.finish(ins, outs)
            self.decomp.append(g.sg)
            self.decomp_of[key] = self.n_sig + len(self.decomp) - 1
        return self.decomp_of[key]

    def model(self):
        m = S.ModelT()
        m.version = 3
        m.operatorCodes = self.codes
        assert len(self.graphs) == self.n_sig
        m.subgraphs = self.graphs + self.decomp
        m.buffers = self.buffers
        m.signatureDefs = self.sigs
        return m


def pack(model):
    b = flatbuffers.Builder(1 << 23)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


class Graph:
    """One subgraph, op by op, in the shapes the writer of the present file uses."""

    def __init__(self, new, name):
        self.new = new
        self.sg = S.SubGraphT()
        self.sg.name = name
        self.sg.tensors, self.sg.operators = [], []
        self.cache = {}

    # ---- tensors ----
    def t(self, shape, ty=F32, name=None, buf=0, quant=None):
        t = S.TensorT()
        t.shape = np.array(shape, np.int32)
        t.type, t.buffer, t.name = ty, buf, name
        t.quantization = quant
        t.hasRank = False
        self.sg.tensors.append(t)
        return V(len(self.sg.tensors) - 1, shape, ty)

    def const(self, arr, shape, ty):
        a = np.asarray(arr, NPT[ty]).reshape(shape)
        raw = a.tobytes()
        key = ("c", ty, tuple(shape), hashlib.sha256(raw).digest())
        if key not in self.cache:
            self.cache[key] = self.t(shape, ty, buf=self.new.data(raw))
        return self.cache[key]

    def f(self, arr, shape):
        return self.const(arr, shape, F32)

    def i(self, arr, shape=None):
        return self.const(arr, [len(arr)] if shape is None else shape, I32)

    def weight(self, name):
        """A named weight of the present file: the same offset, type, shape and block scales."""
        if name not in self.cache:
            src = self.new.src
            si, ti = src.locate(self.sg.name, name)
            t = src.m.subgraphs[si].tensors[ti]
            q = t.quantization
            if q is not None and q.detailsType:
                q = copy.deepcopy(q)
                assert q.detailsType == S.QuantizationDetails.BlockwiseQuantization and q.details.zeroPoints < 0
                q.details.scales = self.weight(txt(src.m.subgraphs[si].tensors[q.details.scales].name)).i
            elif q is not None:
                shared = self.new.scales.setdefault(name, SharedQuant())
                if shared.scale is None:
                    vars(shared).update(vars(q))
                q = shared
            v = self.t(t.shape, t.type, name=name, buf=self.new.outside(src.m.buffers[t.buffer]), quant=q)
            for k in ("isVariable", "shapeSignature", "externalBuffer"):
                setattr(self.sg.tensors[v.i], k, getattr(t, k))
            self.cache[name] = v
        return self.cache[name]

    def shaped(self, base, shape):
        """A per-head constant (A, D) in the shape its reader needs, over the bytes of whichever shape the file has."""
        name = base + "@" + ",".join(map(str, shape))
        if name in self.new.src.named:
            return self.weight(name)
        if name not in self.cache:
            src = self.new.src
            choices = sorted(n for n in src.named if n.split("@")[0] == base)
            if not src.tokens:
                choices.sort(key=lambda n: self.sg.name not in src.named[n])
            i, j = src.locate(self.sg.name, choices[0])
            t = src.m.subgraphs[i].tensors[j]
            assert np.prod(t.shape) == np.prod(shape)
            self.cache[name] = self.t(shape, t.type, name=name, buf=self.new.outside(src.m.buffers[t.buffer]))
        return self.cache[name]

    def rows(self, name, first, n):
        """Rows first .. first + n - 1 of a block-quantized weight matrix: a view on the same bytes and scales (row by row, one per block)."""
        key = f"{name}#{first}:{n}"
        if key not in self.cache:
            src = self.new.src
            si, ti = src.locate(self.sg.name, name)
            g = src.m.subgraphs[si]
            t = g.tensors[ti]
            total = int(t.shape[0])
            if t.quantization.details is None:  # int8 with one scale per row, kept in the graph itself
                b, q = src.m.buffers[t.buffer], copy.copy(t.quantization)
                row = b.size // total
                assert row * total == b.size and len(q.scale) == total and q.quantizedDimension == 0 and (b.offset + first * row) % 64 == 0, (key, b.offset, row)
                v = S.BufferT()
                v.offset, v.size = b.offset + first * row, n * row
                q.scale = np.asarray(q.scale)[first:first + n]
                q.zeroPoint = np.asarray(q.zeroPoint)[first:first + n] if q.zeroPoint is not None and len(q.zeroPoint) == total else q.zeroPoint
                self.cache[key] = self.t([n] + [int(d) for d in t.shape[1:]], t.type, name=key, buf=self.new.outside(v), quant=q)
                return self.cache[key]
            st = g.tensors[t.quantization.details.scales]
            count, blocks = int(np.prod(st.shape)), int(t.shape[1]) // int(t.quantization.details.blockSize)
            assert count == total * blocks, (key, count, total, blocks)

            def view(x):
                b = src.m.buffers[x.buffer]
                row = b.size // total
                assert row * total == b.size and (b.offset + first * row) % 64 == 0, (key, b.offset, row)
                v = S.BufferT()
                v.offset, v.size = b.offset + first * row, n * row
                return self.new.outside(v)
            sc = self.t([n * blocks] if len(st.shape) == 1 else [n, blocks], st.type, name=txt(st.name) + key[len(name):], buf=view(st))
            q = copy.deepcopy(t.quantization)
            q.details.scales = sc.i
            self.cache[key] = self.t([n] + [int(d) for d in t.shape[1:]], t.type, name=key, buf=view(t), quant=q)
        return self.cache[key]

    def emit(self, builtin, ins, outs, ot=0, o=None, custom=None, copts=None, o2=None, version=1):
        op = S.OperatorT()
        op.opcodeIndex = self.new.code(builtin, custom, version)
        op.inputs = np.array([x.i if x is not None else -1 for x in ins], np.int32)
        op.outputs = np.array([x.i for x in outs], np.int32)
        op.builtinOptionsType, op.builtinOptions = ot, o
        if copts is not None:
            op.customOptions = np.frombuffer(copts, np.uint8)
        if o2 is not None:
            op.builtinOptions2Type, op.builtinOptions2 = S.BuiltinOptions2.StableHLOCompositeOptions, o2
        self.sg.operators.append(op)
        return outs[0] if len(outs) == 1 else outs

    def _opt(self, name, **kw):
        o = getattr(S, name + "T")()
        for k, v in kw.items():
            assert hasattr(o, k), (name, k)
            setattr(o, k, v)
        return dict(ot=getattr(S.BuiltinOptions, name), o=o)

    def _two(self, code, a, b, **o):
        return self.emit(code, [a, b], [self.t(np.broadcast_shapes(a.shape, b.shape), a.ty)], **o)

    def mul(self, a, b):
        return self._two(OP.MUL, a, b, **self._opt("MulOptions"))

    def add(self, a, b):
        return self._two(OP.ADD, a, b, **self._opt("AddOptions"))

    def sub(self, a, b):
        return self._two(OP.SUB, a, b, **self._opt("SubOptions"))

    def div(self, a, b):
        return self._two(OP.DIV, a, b, **self._opt("DivOptions"))

    def maximum(self, a, b):
        return self._two(OP.MAXIMUM, a, b)

    def un(self, code, x):
        return self.emit(code, [x], [self.t(x.shape, x.ty)])

    def logistic(self, x):
        return self.un(OP.LOGISTIC, x)

    def exp(self, x):
        return self.un(OP.EXP, x)

    def abs(self, x):
        return self.un(OP.ABS, x)

    def relu(self, x):
        return self.un(OP.RELU, x)

    def cast(self, x, ty):
        return self.emit(OP.CAST, [x], [self.t(x.shape, ty)], **self._opt("CastOptions", inDataType=x.ty, outDataType=ty))

    def reshape(self, x, shape):
        assert np.prod(shape, dtype=np.int64) == np.prod(x.shape, dtype=np.int64), (x, shape)
        return self.emit(OP.RESHAPE, [x, self.i(shape)], [self.t(shape, x.ty)],
                         **self._opt("ReshapeOptions", newShape=np.array(shape, np.int32)))

    def transpose(self, x, perm):
        return self.emit(OP.TRANSPOSE, [x, self.i(perm)], [self.t([x.shape[p] for p in perm], x.ty)])

    def slice(self, x, begin, size):
        assert all(b + n <= d for b, n, d in zip(begin, size, x.shape)), (x, begin, size)
        return self.emit(OP.SLICE, [x, self.i(begin), self.i(size)], [self.t(size, x.ty)])

    def concat(self, xs, axis):
        s = list(xs[0].shape)
        s[axis] = sum(x.shape[axis] for x in xs)
        return self.emit(OP.CONCATENATION, xs, [self.t(s, xs[0].ty)], **self._opt("ConcatenationOptions", axis=axis))

    def fc(self, x, w, keep=True):
        assert len(w.shape) == 2 and w.shape[1] == x.shape[-1], "incompatible projection width"
        n = w.shape[0]
        s = list(x.shape[:-1]) + [n] if keep else [int(np.prod(x.shape[:-1])), n]
        return self.emit(OP.FULLY_CONNECTED, [x, w], [self.t(s)], **self._opt("FullyConnectedOptions", keepNumDims=keep))

    def bmm(self, a, b, adj_x=False, adj_y=False):
        m = a.shape[-1] if adj_x else a.shape[-2]
        k1 = a.shape[-2] if adj_x else a.shape[-1]
        k2, n = (b.shape[-1], b.shape[-2]) if adj_y else (b.shape[-2], b.shape[-1])
        assert k1 == k2 and a.shape[:-2] == b.shape[:-2], (a, b)
        return self.emit(OP.BATCH_MATMUL, [a, b], [self.t(list(a.shape[:-2]) + [m, n])],
                         **self._opt("BatchMatMulOptions", adjX=adj_x, adjY=adj_y))

    def reduce(self, code, x, axis, keep):
        s = list(x.shape)
        if keep:
            s[axis] = 1
        else:
            del s[axis]
        return self.emit(code, [x, self.i([axis])], [self.t(s)], **self._opt("ReducerOptions", keepDims=keep))

    def cumsum(self, x, axis):
        return self.emit(OP.CUMSUM, [x, self.i([axis], [])], [self.t(x.shape)], **self._opt("CumsumOptions"))

    def softmax(self, x):
        return self.emit(OP.SOFTMAX, [x], [self.t(x.shape)], **self._opt("SoftmaxOptions", beta=1.0))

    def topk(self, x, k):
        s = list(x.shape[:-1]) + [k]
        return self.emit(OP.TOPK_V2, [x, self.i([k], [])], [self.t(s), self.t(s, I32)])

    def dus(self, x, u, start):
        return self.emit(OP.DYNAMIC_UPDATE_SLICE, [x, u, start], [self.t(x.shape, x.ty)])

    def gather(self, x, idx, axis):
        s = list(x.shape)
        s[axis] = idx.shape[0]
        return self.emit(OP.GATHER, [x, idx], [self.t(s, x.ty)], **self._opt("GatherOptions", axis=axis, batchDims=0))

    def composite(self, name, attrs, ins, outs, build, key):
        o = S.StableHLOCompositeOptionsT()
        o.name = name
        o.decompositionSubgraphIndex = self.new.decomposition(key, build)
        o.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attrs)), np.uint8)
        o.compositeAttributesFormat = 0
        o.version = 0
        return self.emit(OP.STABLEHLO_COMPOSITE, ins, outs, o2=o)

    def finish(self, ins, outs):
        """Drop ops nothing reads and tensors nothing uses, number the rest again, set inputs and outputs."""
        ts, ops = self.sg.tensors, self.sg.operators
        live, keep = {x.i for x in outs}, []
        for op in reversed(ops):
            if any(int(o) in live for o in op.outputs):
                keep.append(op)
                live.update(int(i) for i in op.inputs if i >= 0)
        ops = keep[::-1]
        used = {x.i for x in ins} | {x.i for x in outs}
        for op in ops:
            used.update(int(i) for i in list(op.inputs) + list(op.outputs) if i >= 0)
        for i in list(used):
            q = ts[i].quantization
            if q is not None and q.detailsType:
                used.add(int(q.details.scales))
        number = {old: n for n, old in enumerate(sorted(used))}
        for op in ops:
            op.inputs = np.array([number[int(i)] if i >= 0 else -1 for i in op.inputs], np.int32)
            op.outputs = np.array([number[int(i)] for i in op.outputs], np.int32)
        for i in used:
            q = ts[i].quantization
            if q is not None and q.detailsType:
                q.details.scales = number[int(q.details.scales)]
        self.sg.tensors, self.sg.operators = [ts[i] for i in sorted(used)], ops
        for x in set(ins) | set(outs):
            x.i = number[x.i]
        self.sg.inputs = np.array([x.i for x in ins], np.int32)
        self.sg.outputs = np.array([x.i for x in outs], np.int32)

    # ---- shared pieces ----
    def rms_plain(self, x, w, eps):
        ms = self.reduce(OP.MEAN, self.mul(x, x), len(x.shape) - 1, True)
        y = self.mul(x, self.un(OP.RSQRT, self.add(ms, self.f([eps], [1]))))
        return self.mul(y, w) if w is not None else y

    def rms(self, x, w, eps, comp):
        """x * rsqrt(mean(x^2) + eps) * w over the last axis, as ops or as one odml.rms_norm."""
        if not comp:
            return self.rms_plain(x, w, eps)

        def build(g):
            a, b = g.t(x.shape), g.t(w.shape)
            return [a, b], [g.rms_plain(a, b, eps)]
        return self.composite("odml.rms_norm", {"epsilon": eps}, [x, w], [self.t(x.shape)], build,
                              ("rms_norm", x.shape, w.shape, eps))

    def silu(self, x):
        return self.mul(x, self.logistic(x))

    def softplus(self, x):
        lo = self.un(OP.LOG, self.add(self.exp(self.un(OP.NEG, self.abs(x))), self.f([1.0], [1])))
        return self.add(self.maximum(x, self.f([0.0], [1])), lo)

    def relu2(self, x):
        r = self.relu(x)
        return self.mul(r, r)



class Builder:
    gelu_s = 256.0
    eps = 1e-5

    def __init__(self, src, fast, products):
        self.src, self.layers, self.cache = src, src.layers, src.cache
        self.inplace, self.products = fast, products
        self.H, self.P, self.S, self.G, self.K, self.channels = src.state
        self.inner = self.H * self.P

    # ---- in-place composites ----
    def conv_step(self, g, x, l, xbc, mc_in):
        """odml.short_conv_step: [1, T, Cd] and the last three inputs -> SiLU(conv), the new last three inputs."""
        T, Cd, K = x.seq, xbc.shape[2], self.K

        def build(d):
            a, st, w, b = d.t([1, T, Cd]), d.t([1, K - 1, Cd]), d.t([1, K, Cd]), d.t([1, 1, Cd])
            ins = [a, st, w, b]
            cat = d.concat([st, a], 1)                                               # [1, 3 + T, Cd]
            acc = None
            for k in range(K):
                term = d.mul(d.slice(cat, [0, k, 0], [1, T, Cd]), d.slice(w, [0, k, 0], [1, 1, Cd]))
                acc = term if acc is None else d.add(acc, term)
            y = d.silu(d.add(acc, b))
            if x.decode:
                return ins, [y, d.slice(cat, [0, 1, 0], [1, K - 1, Cd])]
            n = d.t([1], I32)
            at = d.add(n, d.i(np.arange(K - 1)))
            return ins + [n], [y, d.gather(cat, at, 1)]
        if self.src.inline_taps:
            taps = [np.frombuffer(self.src.raw(b), "<f4") for b in x.taps[l]]
            ins = [xbc, mc_in, g.f(taps[:-1], [1, K, Cd]), g.f(taps[-1], [1, 1, Cd])]
        else:
            # Separate external views avoid copying large banks into a small graph.
            views = [g.t([1, 1, Cd], buf=g.new.outside(b)) for b in x.taps[l]]
            ins = [xbc, mc_in, g.concat(views[:-1], 1), views[-1]]
        if not x.decode:
            if x.count is None:
                x.count = g.cast(g.reshape(g.reduce(OP.SUM, x.valid2, 1, True), [1]), I32)
            ins.append(x.count)
        return g.composite("odml.short_conv_step", {"channels_last": True, "conv_L_cache": K, "is_gated": False, "use_silu": True},
                           ins, [g.t([1, T, Cd]), g.t([1, K - 1, Cd])], build, ("short_conv_step", T))


    def gdu_op(self, g, T, q, k, v, beta, gg, mr_in):
        # Scaling v by 2^60 and beta by its reciprocal suppresses
        # the delta correction. CPU decomposition uses the Mamba recurrence.
        H, P, Sn = self.src.state[:3]
        # Keep the decomposition names of the two published layouts.
        key = ("gated_delta_update", "plain", T) if self.src.tokens else ("gated_delta_update", T)
        return g.composite("gated_delta_update", {"mode": 0, "state_dtype": "float32"}, [q, k, v, beta, gg, mr_in],
                           [g.t([1, H, T, P]), g.t([1, H, Sn, P])], lambda d: self.gdu_plain(d, T), key)

    def gdu_inputs(self, d, T):
        H, P, Sn, G = self.src.state[:4]
        return [d.t([1, G, T, Sn]), d.t([1, G, T, Sn]), d.t([1, H, T, P]), d.t([1, H, T]), d.t([1, H, T]), d.t([1, H, Sn, P])]

    def gdu_plain(self, d, T):
        """S = S * exp(g) + k (v * beta)^T, y = S^T q. Prompt calls scan in blocks."""
        H, P, Sn, G = self.src.state[:4]
        rep = H // G
        q, k, v, beta, gg, st = ins = self.gdu_inputs(d, T)

        def per_head(t):  # [1, G, T, Sn] -> [H, T, Sn]
            return d.reshape(d.concat([d.reshape(t, [G, 1, T * Sn])] * rep, 1), [H, T, Sn])
        xdt = d.mul(v, d.reshape(beta, [1, H, T, 1]))
        if T == 1:
            S0 = d.mul(d.reshape(st, [H, Sn, P]), d.reshape(d.exp(gg), [H, 1, 1]))
            S1 = d.add(S0, d.mul(d.reshape(per_head(k), [H, Sn, 1]), d.reshape(xdt, [H, 1, P])))
            y = d.bmm(per_head(q), S1)
            return ins, [d.reshape(y, [1, H, 1, P]), d.reshape(S1, [1, H, Sn, P])]
        cl = min(self.chunk, T)
        nc = T // cl
        Hc = H * nc

        def seg(cs, L):
            b = cs.shape[0]
            diff = d.sub(d.reshape(cs, [b, L, 1]), d.reshape(cs, [b, 1, L]))
            tri = d.f(np.tril(np.ones((L, L), np.float32)), [1, L, L])
            return d.mul(d.exp(d.mul(diff, tri)), tri)
        xf, bf, cf = d.reshape(xdt, [Hc, cl, P]), d.reshape(per_head(k), [Hc, cl, Sn]), d.reshape(per_head(q), [Hc, cl, Sn])
        acs = d.cumsum(d.reshape(gg, [Hc, cl]), 1)
        Yd = d.bmm(d.mul(d.bmm(cf, bf, adj_y=True), seg(acs, cl)), xf)
        last = d.slice(acs, [0, cl - 1], [Hc, 1])
        states = d.bmm(d.mul(bf, d.reshape(d.exp(d.sub(last, acs)), [Hc, cl, 1])), xf, adj_x=True)
        sbh = d.concat([d.reshape(st, [H, 1, Sn * P]), d.reshape(states, [H, nc, Sn * P])], 1)
        tail = d.concat([d.f(np.zeros(H), [H, 1]), d.reshape(last, [H, nc])], 1)
        nst = d.bmm(seg(d.cumsum(tail, 1), nc + 1), sbh)
        sout = d.slice(nst, [0, 0, 0], [H, nc, Sn * P])
        fin = d.slice(nst, [0, nc, 0], [H, 1, Sn * P])
        Yo = d.mul(d.bmm(cf, d.reshape(sout, [Hc, Sn, P])), d.reshape(d.exp(acs), [Hc, cl, 1]))
        return ins, [d.reshape(d.add(Yd, Yo), [1, H, T, P]), d.reshape(fin, [1, H, Sn, P])]

    def mamba_tight(self, g, x, l, hm, mc_in, mr_in):
        """Split projection rows and keep the recurrence in head-major layout until gating."""
        T, H, P, Sn, G = x.seq, *self.src.state[:4]
        I, Cd = H * P, H * P + 2 * G * Sn
        p = f"backbone.layers.{l}.mixer."

        def heads(t, n, w):  # [1, T, n * w] -> [1, n, T, w]
            return g.reshape(t, [1, n, 1, w]) if T == 1 else g.transpose(g.reshape(t, [1, T, n, w]), [0, 2, 1, 3])

        def turned():        # dt as [1, H, T], a new op for each reader
            return g.reshape(dt, [1, H, 1]) if T == 1 else g.transpose(dt, [0, 2, 1])
        w = p + "in_proj.weight"

        def part(a, n):
            return g.fc(hm, g.rows(w, a, n))
        xbc = part(I, Cd)
        dt = self.dt(g, x, p, part(I + Cd, H))
        xc, mc_out = self.conv_step(g, x, l, xbc, mc_in)
        xs = g.slice(xc, [0, 0, 0], [1, T, I])
        if T == 1:
            r = g.reshape(xc, [1, Cd // Sn, 1, Sn])
            k, q = (g.slice(r, [0, a, 0, 0], [1, G, 1, Sn]) for a in (I // Sn, I // Sn + G))
        else:
            k, q = (heads(g.slice(xc, [0, 0, a], [1, T, G * Sn]), G, Sn) for a in (I, I + G * Sn))
        v = g.mul(heads(xs, H, P), g.f([GDU_SCALE], [1]))
        beta, gg = g.mul(turned(), g.f([1.0 / GDU_SCALE], [1])), g.mul(turned(), g.shaped(p + "A", [1, H, 1]))
        y, mr_out = self.gdu_op(g, T, q, k, v, beta, gg, mr_in)
        y = g.add(y, g.mul(heads(xs, H, P), g.shaped(p + "D", [1, H, 1, 1])))
        y = g.reshape(y if T == 1 else g.transpose(y, [0, 2, 1, 3]), [1, T, I])
        return self.mamba_out(g, x, p, y, part(0, I)), mc_out, mr_out

    def projections(self, g, x, p, hm):
        """Old layout uses a single product and three slices."""
        T, H, I = x.seq, self.H, self.inner
        Cd = self.channels
        parts = ((0, I), (I, Cd), (I + Cd, H))

        proj = g.fc(hm, g.weight(p + "in_proj.weight"))
        z, xbc, dtr = (g.slice(proj, [0, 0, a], [1, T, n]) for a, n in parts)
        return z, xbc, self.dt(g, x, p, dtr)

    def dt(self, g, x, p, raw):
        """softplus(raw + bias), 0 for padding."""
        r = g.add(raw, g.weight(p + "dt_bias"))
        if self.inplace:
            dt = g.un(OP.LOG, g.add(g.exp(g._two(OP.MINIMUM, r, g.f([80.0], [1]))), g.f([1.0], [1])))
        else:
            dt = g.softplus(r)
        return dt if x.decode else g.mul(dt, x.valid3)

    def mamba_out(self, g, x, p, y, z):
        """Gate, norm per group, out_proj."""
        T, I, G = x.seq, self.inner, self.G
        gs = I // G
        g4 = g.reshape(g.mul(y, g.silu(z)), [1, T, G, gs])
        if self.inplace:
            gn = g.rms(g4, g.f(np.ones(gs), [gs]), self.eps, True)
        else:
            gn = g.rms_plain(g4, None, self.eps)
        return g.fc(g.mul(g.reshape(gn, [1, T, I]), g.weight(p + "norm.weight")), g.weight(p + "out_proj.weight"))

    def attention_inplace(self, g, x, l, h, kin, vin):
        T, H, KV, hd, Cc = x.seq, *self.src.attention, self.cache
        p = f"backbone.layers.{l}.mixer."

        def heads(w, m, rows=1):  # [1, m, T, hd]; decode: [1, m / rows, rows, hd]
            t = g.fc(h, g.weight(p + w))
            if T == 1:
                return g.reshape(t, [1, m // rows, rows, hd])
            return g.transpose(g.reshape(t, [1, T, m, hd]), [0, 2, 1, 3])
        split = H // (KV if self.products else 8 * KV) if T == 1 else 1
        q, k, v = heads("q_proj.weight", H, split), heads("k_proj.weight", KV), heads("v_proj.weight", KV)

        def cu(d):
            a, b, pr, K0, V0, pos, _ = ins = [d.t([1, KV, T, hd]), d.t([1, KV, T, hd]), d.t([1, 1, 1, 7], I32),
                                              d.t([1, KV, Cc, hd]), d.t([1, KV, hd, Cc]), d.t([T], I32), d.t([T], I32)]
            z, at = d.i([0]), d.slice(pos, [0], [1])
            ik, iv = d.concat([z, z, at, z], 0), d.concat([z, z, z, at], 0)
            b = d.reshape(b, [1, KV, hd, 1]) if T == 1 else d.transpose(b, [0, 1, 3, 2])
            return ins, [d.dus(K0, a, ik), d.dus(V0, b, iv)]
        # The first three inputs feed the GPU kernel. The other four serve the CPU fallback.
        kc, vc = g.composite("odml.cache_update", {"cache_size": Cc, "head_size": hd, "is_ring_buffer": False,
                                                   "kv_cache_batch_size": KV},
                             [k, v, x.param, kin, vin, x.pos, x.pos], [g.t(kin.shape), g.t(vin.shape)], cu,
                             ("cache_update", T, Cc))
        q = g.mul(q, g.f([1.0 / np.sqrt(np.float32(hd))], [1]))
        if T > 1:
            o = self.attention_products(g, x, q, kc, vc)
            o = g.reshape(g.transpose(o, [0, 2, 1, 3]), [1, T, H * hd])
        elif self.products:
            o = g.reshape(self.attention_products(g, x, q, kc, vc), [1, 1, H * hd])
        else:
            o = g.reshape(self.sdpa(g, x, q, kc, vc), [1, 1, H * hd])
        return g.fc(o, g.weight(p + "o_proj.weight")), kc, vc

    def seen(self, d, pr):
        """BOOL [1, 1, 1, slots]: the slots below param[2], the number of written slots."""
        end = d.slice(pr, [0, 0, 0, 2], [1, 1, 1, 1])
        return d.emit(OP.LESS, [d.i(np.arange(self.cache), [1, 1, 1, self.cache]), end], [d.t([1, 1, 1, self.cache], BOOL)])

    def sdpa(self, g, x, q, kc, vc):
        _, Hq, T, hd = q.shape
        KV, Cc = self.src.attention[1], self.cache

        def build(d):
            a, K0, V0 = d.t(q.shape), d.t(kc.shape), d.t(vc.shape)
            pr = d.t([1, 1, 1, 7], I32)
            see = self.seen(d, pr)
            s = d.reshape(d.bmm(d.reshape(a, [1, KV, Hq // KV * T, hd]), K0, adj_y=True), [1, Hq, T, Cc])
            s = d.emit(OP.SELECT_V2, [see, s, d.f([-1e30], [1])], [d.t(s.shape)])
            o = d.bmm(d.reshape(d.softmax(s), [1, KV, Hq // KV * T, Cc]), V0, adj_y=True)
            return [a, K0, V0, pr], [d.reshape(o, q.shape)]
        return g.composite("odml.sdpa_transposed", {"from_cache_update": True, "is_causal": False, "k_ts_idx": 2,
                                                    "v_ts_idx": 3},
                           [q, kc, vc, x.param], [g.t(q.shape)], build,
                           ("sdpa_transposed", q.shape, Cc, False))

    def attention_products(self, g, x, q, kc, vc):
        """Group queries by key head. Tile prompt scores to limit scratch space to 128 MiB.
        Decode needs one pair of products and broadcasts the one-row mask.
        """
        H, KV, hd = self.src.attention
        T, Cc = x.seq, self.cache
        n = H // KV
        per = n
        while not x.decode and per > 1 and KV * per * T * Cc * 4 > 128 << 20:
            assert per % 2 == 0, "cannot tile query heads"
            per //= 2
        rows, mask = [1, KV, per * T, hd], x.mask

        def masked(d, s, m):
            s = d.reshape(s, [1, KV * per, T, Cc])
            return d.reshape(d.softmax(d.emit(OP.SELECT_V2, [m, s, d.f([-1e30], [1])], [d.t(s.shape)])), [1, KV, per * T, Cc])

        def product(a, b, is_src):
            def build(d):
                u, w, pr = d.t(a.shape), d.t(b.shape), d.t([1, 1, 1, 7], I32)
                return [u, w, pr], [d.bmm(u, w, adj_y=True)]
            return g.composite("odml.runtime_bmm", {"is_global": True, "is_src": is_src, "rhs_cache_update": True}, [a, b, x.param],
                               [g.t([1, KV, per * T, hd if is_src else Cc])], build, ("runtime_bmm", a.shape, is_src, Cc))
        if x.decode:
            s = product(q, kc, False)
            s = g.emit(OP.SELECT_V2, [mask, s, g.f([-1e30], [1])], [g.t(s.shape)])
            return product(g.softmax(s), vc, True)
        q = g.reshape(q, [1, KV, n * T, hd])
        outs = []
        for at in range(0, n, per):
            part = q if per == n else g.slice(q, [0, 0, at * T, 0], rows)

            outs.append(product(masked(g, product(part, kc, False), mask), vc, True))
        return g.reshape(outs[0] if len(outs) == 1 else g.concat(outs, 2), [1, H, T, hd])

    def conv(self, g, x, l, xbc, mc_in):
        """The causal conv over [state, x], SiLU, and the new conv state."""
        seq, Cd, K = x.seq, xbc.shape[2], self.K

        taps = [g.t([1, Cd, 1], buf=g.new.outside(b)) for b in x.taps[l]]
        cat = g.concat([mc_in, g.transpose(xbc, [0, 2, 1])], 2)
        acc = None
        for k in range(K):
            term = g.mul(g.slice(cat, [0, 0, 1 + k], [1, Cd, seq]), taps[k])
            acc = term if acc is None else g.add(acc, term)
        acc = g.add(acc, taps[-1])
        xc = g.transpose(g.silu(acc), [0, 2, 1])
        if x.decode:
            return xc, g.slice(cat, [0, 0, 1], [1, Cd, K])
        xc = g.mul(xc, x.valid3)
        vlen = g.reshape(g.reduce(OP.SUM, x.valid2, 1, True), [1, 1, 1])
        target = g.add(vlen, g.f(np.arange(K), [1, 1, K]))
        pos = g.f(np.arange(K + seq), [1, K + seq, 1])
        sel = g.relu(g.sub(g.f([1.0], [1]), g.abs(g.sub(pos, target))))
        return xc, g.bmm(cat, sel)

    def mamba(self, g, x, l, hm, mc_in, mr_in):
        seq, H, P, Sn, G = x.seq, *self.src.state[:4]
        I, Cd, rep = H * P, H * P + 2 * G * Sn, H // G
        p = f"backbone.layers.{l}.mixer."
        if self.inplace:
            return self.mamba_tight(g, x, l, hm, mc_in, mr_in)
        if not x.decode:
            hm = g.mul(hm, x.valid3)
        z, xbc, dt = self.projections(g, x, p, hm)
        xc, mc_out = self.conv(g, x, l, xbc, mc_in)
        xs = g.slice(xc, [0, 0, 0], [1, seq, I])
        B = g.slice(xc, [0, 0, I], [1, seq, G * Sn])
        Cc = g.slice(xc, [0, 0, I + G * Sn], [1, seq, G * Sn])

        def group(t, s):
            return g.reshape(g.concat([g.reshape(t, [s, G, 1, Sn])] * rep, 2), [1, s, H, Sn] if not x.decode else [1, H, Sn])

        if x.decode:
            dt2 = g.reshape(dt, [1, H])
            dA = g.exp(g.mul(dt2, g.weight(p + "A")))
            xh = g.reshape(xs, [1, H, P])
            Bh, Ch = group(B, 1), group(Cc, 1)
            dx = g.mul(xh, g.reshape(dt2, [1, H, 1]))
            upd = g.mul(g.reshape(dx, [1, H, P, 1]), g.reshape(Bh, [1, H, 1, Sn]))
            mr_out = g.add(g.mul(mr_in, g.reshape(dA, [1, H, 1, 1])), upd)
            yy = g.bmm(g.reshape(mr_out, [H, P, Sn]), g.reshape(Ch, [H, Sn, 1]))
            y = g.add(g.reshape(yy, [1, H, P]), g.mul(xh, g.shaped(p + "D", [1, H, 1])))
            y = g.reshape(y, [1, 1, I])
        else:
            cl = min(self.chunk, seq)
            nc, Hc = seq // cl, H * (seq // cl)
            xs4 = g.reshape(xs, [1, seq, H, P])
            B4, C4 = group(B, seq), group(Cc, seq)
            dres = g.mul(xs4, g.shaped(p + "D", [1, 1, H, 1]))
            xdt = g.mul(xs4, g.reshape(dt, [1, seq, H, 1]))
            adt = g.mul(dt, g.shaped(p + "A", [1, 1, H]))

            def fold(t, last):
                return g.reshape(g.transpose(t, [0, 2, 1, 3]), [Hc, cl, last])

            def seg(cs, L):
                b = cs.shape[0]
                diff = g.sub(g.reshape(cs, [b, L, 1]), g.reshape(cs, [b, 1, L]))
                k = g.f(np.tril(np.ones((L, L), np.float32)), [1, L, L])
                return g.mul(g.exp(g.mul(diff, k)), k)
            xf, bf, cf = fold(xdt, P), fold(B4, Sn), fold(C4, Sn)
            af = g.reshape(g.transpose(adt, [0, 2, 1]), [Hc, cl])
            acs = g.cumsum(af, 1)
            Lf = seg(acs, cl)
            Gm = g.bmm(cf, bf, adj_y=True)
            Yd = g.bmm(g.mul(Gm, Lf), xf)
            last = g.slice(acs, [0, cl - 1], [Hc, 1])
            decay = g.exp(g.sub(last, acs))
            states = g.bmm(g.mul(bf, g.reshape(decay, [Hc, cl, 1])), xf, adj_x=True)
            prev = g.reshape(g.transpose(mr_in, [0, 1, 3, 2]), [H, 1, Sn * P])
            sbh = g.concat([prev, g.reshape(states, [H, nc, Sn * P])], 1)
            tail = g.concat([g.f(np.zeros(H), [H, 1]), g.reshape(last, [H, nc])], 1)
            dch = seg(g.cumsum(tail, 1), nc + 1)
            nst = g.bmm(dch, sbh)
            sout = g.slice(nst, [0, 0, 0], [H, nc, Sn * P])
            fin = g.slice(nst, [0, nc, 0], [H, 1, Sn * P])
            Yo = g.mul(g.bmm(cf, g.reshape(sout, [Hc, Sn, P])), g.reshape(g.exp(acs), [Hc, cl, 1]))
            yh = g.transpose(g.reshape(g.add(Yd, Yo), [1, H, seq, P]), [0, 2, 1, 3])
            y = g.reshape(g.add(yh, dres), [1, seq, I])
            mr_out = g.transpose(g.reshape(fin, [1, H, Sn, P]), [0, 1, 3, 2])

        return self.mamba_out(g, x, p, y, z), mc_out, mr_out

    # ---- attention ----
    def attention(self, g, x, l, h, kin, vin):
        seq, H, KV, hd, Cc = x.seq, *self.src.attention, self.cache
        n = H // KV
        p = f"backbone.layers.{l}.mixer."
        if self.inplace:
            return self.attention_inplace(g, x, l, h, kin, vin)
        q = g.transpose(g.reshape(g.fc(h, g.weight(p + "q_proj.weight")), [1, seq, H, hd]), [0, 2, 1, 3])
        k = g.reshape(g.fc(h, g.weight(p + "k_proj.weight")), [1, seq, KV, hd])
        v = g.reshape(g.fc(h, g.weight(p + "v_proj.weight")), [1, seq, KV, hd])
        k, v = g.transpose(k, [0, 2, 1, 3]), g.transpose(v, [0, 2, 3, 1])
        kc, vc = g.dus(kin, k, x.kstart), g.dus(vin, v, x.vstart)
        scale = g.f([1.0 / np.sqrt(np.float32(hd))], [1])
        qr = g.reshape(q, [KV, n * seq, hd])
        s = g.bmm(qr, g.reshape(kc, [KV, Cc, hd]), adj_y=True)
        s = g.add(g.mul(g.reshape(s, [1, H, seq, Cc]), scale), x.mask)
        pr = g.reshape(g.softmax(s), [KV, n * seq, Cc])
        o = g.bmm(pr, g.reshape(vc, [KV, hd, Cc]), adj_y=True)
        o = g.reshape(g.transpose(g.reshape(o, [1, H, seq, hd]), [0, 2, 1, 3]), [1, seq, H * hd])
        return g.fc(o, g.weight(p + "o_proj.weight")), kc, vc

    # ---- experts ----
    def moe(self, g, x, l, h):

        spec = self.src.moe[l]
        seq, L, E, K = x.seq, spec.latent, spec.e, spec.k
        p = f"backbone.layers.{l}.mixer."
        wide = self.inplace
        lg = g.fc(h, g.weight(p + "gate.weight"), keep=False)                        # [seq, E]
        scores = g.logistic(g.mul(lg, g.f([1.0 / self.gelu_s], [1])) if wide else lg)
        val, idx = g.topk(g.add(scores, g.shaped(p + "gate.e_score_correction_bias", [1, E])), K)

        if not self.inplace:
            x.outs[f"unnamed_output_{x.aux}"] = val
            x.aux += 1
        if self.inplace and seq == 1:
            wts = g.gather(scores, g.reshape(idx, [K]), 1)                           # [1, K]
        else:
            idxf = g.reshape(g.cast(idx, F32), [seq, K, 1])
            oh = g.relu(g.sub(g.f([1.0], [1]), g.abs(g.sub(idxf, g.f(np.arange(E), [1, 1, E])))))
            wts = g.reduce(OP.SUM, g.mul(oh, g.reshape(scores, [seq, 1, E])), 2, False)
        if self.inplace:
            wts = g.softmax(g.un(OP.LOG, wts))
        else:
            wts = g.div(wts, g.add(g.reduce(OP.SUM, wts, 1, True), g.f([1e-20], [1])))
        wts = g.mul(wts, g.f([spec.scale], [1]))
        up = g.fc(h, g.weight(p + "shared_experts.up_proj.weight"))
        shared = g.fc(g.relu2(up), g.weight(p + "shared_experts.down_proj.weight"))
        if wide:
            shared = g.mul(shared, g.f([1.0 / (self.gelu_s * self.gelu_s)], [1]))

        lat = g.fc(h, g.weight(p + "fc1_latent_proj.weight")) if spec.projected else h
        ins = [lat if wide else g.mul(lat, g.f([self.gelu_s], [1])), g.reshape(wts, [1, seq, K]), g.reshape(idx, [1, seq, K])]
        for n in ("up", "up", "down"):
            ins += [g.weight(p + "experts." + n), g.weight(p + "experts." + n + "_scales")]
        ins.append(g.f(np.full(E, 1.0 / (self.gelu_s * self.gelu_s)), [1, 1, 1, E]))

        y = g.emit(OP.CUSTOM, ins, [g.t([1, seq, L])], custom=b"moe", copts=spec.raw)
        guard = not self.inplace and spec.guard
        if spec.projected:
            if guard:
                y = g.add(y, g.mul(y, g.f([0.0], [1])))
            y = g.fc(y, g.weight(p + "fc2_latent_proj.weight"))
        out = g.add(y, shared)
        return g.add(out, g.mul(y, g.f([0.0], [1]))) if guard and not spec.projected else out

    # ---- a signature ----
    def state_shapes(self, l):
        H, P, Sn, G = self.src.state[:4]
        Cd = H * P + 2 * G * Sn
        if self.layers[l] == "M":
            return {f"kv_cache_mc_{l}": [1, self.K - 1, Cd] if self.inplace else [1, Cd, self.K],
                    f"kv_cache_mr_{l}": [1, H, Sn, P] if self.inplace else [1, H, P, Sn]}
        if self.layers[l] == "A":
            _, kv, hd = self.src.attention
            a, b = [1, kv, self.cache, hd], [1, kv, hd, self.cache]
            return {f"kv_cache_k_{l}": a, f"kv_cache_v_{l}": b}
        return {}

    def build(self, new, key):
        g = Graph(new, key)
        seq = self.src.lengths[key]
        self.chunk = self.src.chunk.get(key)

        x = SimpleNamespace(seq=seq, decode=key == "decode", count=None, taps=self.src.taps(key), aux=0, outs={})
        inp = g.t([1, seq], I32, "tokens") if self.src.tokens else g.t([1, seq, self.src.dim], F32, "embeddings")
        pos = g.t([seq], I32, "input_pos")
        x.mask = g.t([1, 1, seq, self.cache], BOOL if self.inplace else F32, "mask")
        if self.inplace:
            x.param = g.t([1, 1, 1, 7], I32, "param_tensor")
        states = {}
        for l in self.layers:
            for n, s in self.state_shapes(l).items():
                states[n] = g.t(s, F32, n)
        h = inp
        if self.src.tokens:
            ids = g.reshape(inp, [seq])
            emb = g.emit(OP.EMBEDDING_LOOKUP, [ids, g.weight("backbone.embeddings.weight")], [g.t([seq, self.src.dim])])
            h = g.reshape(emb, [1, seq, self.src.dim])
        if self.inplace and x.decode:
            # Keep input_pos live for the GPU sampler by adding zero.
            h = g.add(h, g.mul(g.cast(pos, F32), g.f([0.0], [])))
        if not x.decode:
            if self.src.tokens:
                valid = g.emit(OP.NOT_EQUAL, [inp, g.i([0])], [g.t([1, seq], BOOL)])
            else:
                valid = g.reshape(g.slice(x.mask, [0]*4, [1, 1, seq, 1]), [1, seq])
                if not self.inplace:
                    valid = g.emit(OP.EQUAL, [valid, g.f([0], [1])], [g.t([1, seq], BOOL)])
            x.valid2 = g.cast(valid, F32)
            x.valid3 = g.reshape(x.valid2, [1, seq, 1])
        zero = g.i([0])
        pos0 = g.slice(pos, [0], [1])
        x.pos = pos
        x.kstart, x.vstart = g.concat([zero, zero, pos0, zero], 0), g.concat([zero, zero, zero, pos0], 0)
        outs = x.outs
        for n, l in enumerate(self.layers):
            nw = f"backbone.layers.{l}.norm.weight"
            wide = self.layers[l] == "E" and self.inplace
            hn = g.rms(h, g.f(self.src.values(nw, key) * np.float32(self.gelu_s), [self.src.dim]) if wide else g.weight(nw), self.eps,
                       self.inplace)
            if self.layers[l] == "M":
                a, b = f"kv_cache_mc_{l}", f"kv_cache_mr_{l}"
                o, outs[a], outs[b] = self.mamba(g, x, l, hn, states[a], states[b])
            elif self.layers[l] == "A":
                a, b = f"kv_cache_k_{l}", f"kv_cache_v_{l}"
                o, outs[a], outs[b] = self.attention(g, x, l, hn, states[a], states[b])
            elif not x.decode and n == len(self.layers) - 1:
                continue  # nothing reads the last block's output in a prefill
            else:
                o = self.moe(g, x, l, hn)
            h = g.add(h, o)
        if x.decode:
            hn = g.rms(h, g.weight("backbone.norm_f.weight"), self.eps, self.inplace)

            names = ["lm_head.weight"] if "lm_head.weight" in self.src.named else sorted(
                (n for n in self.src.named if re.fullmatch(r"lm_head\.weight\.part\d+", n)),
                key=lambda n: int(n.split("part")[-1]))
            parts = [g.fc(hn, g.weight(n)) for n in names]
            outs["logits"] = parts[0] if len(parts) == 1 else g.concat(parts, 2)
            assert outs["logits"].shape[-1] == self.src.vocab
        for n, v in outs.items():
            g.sg.tensors[v.i].name = n
        ins = {"tokens" if self.src.tokens else "embeddings": inp, "input_pos": pos, "mask": x.mask}
        if self.inplace:
            ins["param_tensor"] = x.param
        ins.update(states)
        g.finish(list(ins.values()), list(outs.values()))
        d = S.SignatureDefT()
        d.signatureKey, d.subgraphIndex = key, len(new.graphs)
        d.inputs, d.outputs = [], []
        for lst, m in ((d.inputs, ins), (d.outputs, outs)):
            for n, v in m.items():
                e = S.TensorMapT()
                e.name, e.tensorIndex = n, v.i
                lst.append(e)
        new.graphs.append(g.sg)
        new.sigs.append(d)


def generate(src, fast, products=False):
    model = New(src, len(src.sig))
    builder = Builder(src, fast, products)
    for key in src.sig:
        builder.build(model, key)
    return model.model()


def compare(src, expected, key):
    """Match from the public outputs back to inputs, including top-k values and scales.

    Constants may be shared differently. Operators must pair one to one.
    """
    def require(ok, what):
        if not ok:
            raise ValueError(f"{key} does not match the public graph ({what})")

    def index(model, d):
        g = model.subgraphs[d.subgraphIndex]
        ins, outs = [{txt(e.name): e.tensorIndex for e in entries} for entries in (d.inputs, d.outputs)]
        for mapping, slots in ((ins, g.inputs), (outs, g.outputs)):
            require(sorted(mapping.values()) == sorted(slots), "signature slots")
        prod = {t: (i, k) for i, o in enumerate(g.operators) for k, t in enumerate(o.outputs)}
        for i, o in enumerate(g.operators):
            require(all(0 <= j < len(g.tensors) and prod.get(j, (-1,))[0] < i for j in o.inputs), "input order")
        return g, ins, outs, prod

    def options(o):
        fields = vars(o.builtinOptions) if o.builtinOptions else {}
        return {k: list(v) if isinstance(v, np.ndarray) else v for k, v in fields.items()}

    old, ins, outs, prod = index(src.m, src.sig[key])
    new, inputs, outputs, made = index(expected, next(d for d in expected.signatureDefs if d.signatureKey == key))
    require(ins.keys() == inputs.keys() and outs.keys() == outputs.keys(), "signature names")
    stack = [(outs[k], outputs[k]) for k in outs] + [(ins[k], inputs[k]) for k in ins]
    names = {i: k for k, i in ins.items()}
    seen, pairs = set(), set()
    while stack:
        a, b = stack.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        ta, tb = old.tensors[a], new.tensors[b]
        shape = tuple(ta.shape) if ta.shape is not None else ()
        require(ta.type == tb.type and shape == tuple(tb.shape) and not ta.isVariable, f"tensor {a}")
        if a in names or b in inputs.values():
            require(a in names and inputs[names[a]] == b, f"input {a}")
            continue
        require((a in prod) == (b in made), f"producer of tensor {a}")
        if a not in prod:
            ba, bb = src.m.buffers[ta.buffer], expected.buffers[tb.buffer]
            qa, qb = ta.quantization, tb.quantization
            require(bool(qa) == bool(qb), "quantization")
            if qa:
                fields = ("scale", "zeroPoint", "min", "max", "detailsType", "quantizedDimension")
                require(all(np.array_equal(getattr(qa, f), getattr(qb, f)) for f in fields), "quantization fields")
                if qa.detailsType:
                    require(qa.details.blockSize == qb.details.blockSize, "scale blocks")
                    stack.append((qa.details.scales, qb.details.scales))
            if bb.size > 1:
                require((ba.offset, ba.size) == (bb.offset, bb.size), f"weight {a}")
            else:
                require(ba.size <= 1 or ba.size == len(bb.data), f"constant size {a}")
                data = src.raw(ba)
                require(ba.offset in src.missing or data == bytes(bb.data), f"constant {a}")
            continue
        (i, slot), (j, port) = prod[a], made[b]
        require(slot == port, f"result slot of operator {i}")
        if (i, j) in pairs:
            continue
        pairs.add((i, j))
        x, y = old.operators[i], new.operators[j]
        c, d = src.m.operatorCodes[x.opcodeIndex], expected.operatorCodes[y.opcodeIndex]
        require(max(c.builtinCode, c.deprecatedBuiltinCode) == d.builtinCode and c.version == d.version
                and txt(c.customCode) == txt(d.customCode) and len(x.outputs) == len(y.outputs)
                and len(x.inputs) == len(y.inputs), f"operator {i}")
        require(options(x) == options(y) and x.builtinOptionsType == y.builtinOptionsType
                and not x.builtinOptions2Type and x.customOptionsFormat == y.customOptionsFormat
                and np.array_equal(x.customOptions, y.customOptions), f"operator {i} options")
        stack.extend(zip(x.inputs, y.inputs))
    require(len(pairs) == len(old.operators) == len(new.operators)
            == len({i for i, _ in pairs}) == len({j for _, j in pairs}), "unpaired operators")
    require(len({a for a, _ in seen}) == len(old.tensors), "unmatched tensors")
    return len(old.tensors)

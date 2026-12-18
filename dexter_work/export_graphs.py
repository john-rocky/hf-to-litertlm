"""Write Dexter-1's three graphs as static .tflite files (fp16 weights), directly with the TFLite schema.

    python export_graphs.py

Reads weights/pretrained_model/model.safetensors and tables/{frame,fovea}.npz; writes vision_frame_fp16.tflite,
vision_fovea_fp16.tflite, backbone_fp16.tflite, tables/heads.npz and tables/embed.npy. The backbone takes a fixed prefix
of 1,139 positions. Its gated-delta, short-convolution and attention blocks are marked as the GPU composites of
litert-torch (upstream_builders.py); the decomposition of each composite is plain TFLite operators, which the CPU runs.
Large tensors are stored 64-byte aligned after the flatbuffer.
"""

import math

import ai_edge_litert.schema_py_generated as S
import flatbuffers
import numpy as np
from safetensors import safe_open


def obj(t, **attrs):
    o = getattr(S, t + "T")()
    for k, v in attrs.items():
        assert hasattr(o, k), (t, k)
        setattr(o, k, v)
    return o


W = safe_open("weights/pretrained_model/model.safetensors", framework="numpy")


def weight(key):
    return W.get_tensor("model.vlm_with_expert.vlm.model." + g.prefix + key)


def begin(prefix, form):
    global g
    sub = obj("SubGraph", tensors=[], inputs=[], outputs=[], operators=[], name="main")
    model = obj(
        "Model",
        version=3,
        subgraphs=[sub],
        operatorCodes=[],
        buffers=[obj("Buffer")],
        description="Dexter-1 static " + prefix + form,
    )

    class Graph:
        pass

    g = Graph()
    g.prefix = prefix
    g.form = form
    g.m = model
    g.s = sub
    g.large = []
    g.codes = {}
    g.consts = {}


def finish(x, path):
    g.s.outputs = [x.i]

    def pack():
        b = flatbuffers.Builder(1024 * 1024)
        b.Finish(g.m.Pack(b), file_identifier=b"TFL3")
        return b.Output()

    size = len(pack())
    pos = (size + 127) // 64 * 64
    for buf, a in g.large:
        buf.offset = pos
        pos += (a.nbytes + 63) // 64 * 64
    hdr = pack()
    assert len(hdr) == size
    with open(path + ".tmp", "wb") as f:
        f.write(hdr)
        for buf, a in g.large:
            f.seek(buf.offset)
            f.write(memoryview(a).cast("B"))
        f.truncate(pos + 64)
    import os

    os.replace(path + ".tmp", path)
    print(path, len(g.s.operators), "ops", pos + 64, "bytes", flush=True)


class X:
    def __init__(self, shape, name=None, dtype=0, buf=0, quant=None):
        self.shape = tuple(int(i) for i in shape)
        self.i = len(g.s.tensors)
        self.desc = obj(
            "Tensor",
            shape=list(self.shape),
            hasRank=True,
            type=dtype,
            buffer=buf,
            name=name or "t" + str(self.i),
            quantization=quant,
        )
        g.s.tensors.append(self.desc)

    dtype = 0

    def type_as(self, other):
        return self.to(other.dtype)

    def dim(self):
        return len(self.shape)

    def to(self, dtype):
        assert self.dtype == dtype
        return self

    def reshape(self, *shape):
        return self.view(*shape)

    def permute(self, *perm):
        return self.tr(*perm)

    def __add__(self, y):
        return binary("ADD", self, y)

    def __sub__(self, y):
        return binary("SUB", self, y)

    def __mul__(self, y):
        return binary("MUL", self, y)

    def __neg__(self):
        return unary("NEG", self)

    def view(self, *sh):
        if -1 in sh:
            sh = tuple(
                i if i != -1 else math.prod(self.shape) // -math.prod(sh) for i in sh
            )
        assert math.prod(self.shape) == math.prod(sh), (self.shape, sh)
        return op("RESHAPE", [self, ints(sh)], sh, "Reshape")

    def tr(self, *perm):
        return op(
            "TRANSPOSE", [self, ints(perm)], [self.shape[i] for i in perm], "Transpose"
        )

    def take(self, axis, at, length):
        shape = list(self.shape)
        start = [0] * len(shape)
        assert 0 <= at < shape[axis] and at + length <= shape[axis], (
            self.shape,
            axis,
            at,
            length,
        )
        shape[axis] = length
        start[axis] = at
        return op("SLICE", [self, ints(start), ints(shape)], shape, "Slice")


def inp(name, *shape):
    x = X(shape, name)
    g.s.inputs.append(x.i)
    return x


def const(a, name=None, quant=None):
    if isinstance(a, X):
        return a
    if not isinstance(a, np.ndarray):
        a = np.array([a], np.float32)
    a = np.ascontiguousarray(a)
    kind = {"float32": 0, "float16": 1, "int32": 2, "int8": 9}[a.dtype.name]
    key = None
    if not name and a.nbytes < 100000:
        key = (kind, a.shape, a.tobytes())
        if key in g.consts:
            return g.consts[key]
    if a.nbytes >= 32768:
        b = obj("Buffer", offset=64, size=a.nbytes)
        g.large.append((b, a))
    else:
        b = obj("Buffer", data=a.view(np.uint8).ravel())
    x = X(a.shape, name, kind, len(g.m.buffers), quant)
    g.m.buffers.append(b)
    if key:
        g.consts[key] = x
    return x


def ints(v):
    return const(np.array(v, np.int32))


def op(code, args, shape, option=None, version=1, **opts):
    idx = getattr(S.BuiltinOperator, code)
    ident = (idx, version)
    if ident not in g.codes:
        g.codes[ident] = len(g.m.operatorCodes)
        g.m.operatorCodes.append(
            obj(
                "OperatorCode",
                deprecatedBuiltinCode=min(idx, 127),
                builtinCode=idx,
                version=version,
            )
        )
    out = X(shape)
    o = obj(
        "Operator",
        opcodeIndex=g.codes[ident],
        inputs=[a.i if a is not None else -1 for a in args],
        outputs=[out.i],
    )
    if option:
        o.builtinOptionsType = getattr(S.BuiltinOptions, option + "Options")
        o.builtinOptions = obj(option + "Options", **opts)
    g.s.operators.append(o)
    return out


def binary(code, a, b):
    a, b = const(a), const(b)
    return op(code, [a, b], np.broadcast_shapes(a.shape, b.shape), code.title())


def unary(code, a):
    return op(code, [a], a.shape)


def silu(x):
    return x * unary("LOGISTIC", x)


def cat(xs, axis):
    shape = list(xs[0].shape)
    axis %= len(shape)
    shape[axis] = sum(x.shape[axis] for x in xs)
    return op("CONCATENATION", xs, shape, "Concatenation", axis=axis)


def mm(a, b, ta=False, tb=False):
    assert a.shape[-2 if ta else -1] == b.shape[-1 if tb else -2]
    sh = np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (
        a.shape[-1 if ta else -2],
        b.shape[-2 if tb else -1],
    )
    return op("BATCH_MATMUL", [a, b], sh, "BatchMatMul", adjX=ta, adjY=tb)


def fc(x, key, bias=False):
    w = weight(key + ".weight")
    w = w.reshape(w.shape[0], -1)
    assert x.shape[-1] == w.shape[1], (x.shape, key, w.shape)
    b = const(weight(key + ".bias"), key + ".bias") if bias else None
    quant = g.form == "int8" and not key.endswith(("in_proj_a", "in_proj_b"))
    if quant:
        scale = np.maximum(np.max(np.abs(w), axis=1) / 127, np.float32(1e-12))
        q = np.rint(w / scale[:, None]).clip(-127, 127).astype("int8")
        c = const(
            q,
            key,
            obj(
                "QuantizationParameters",
                scale=scale,
                zeroPoint=np.zeros(len(scale), np.int64),
                quantizedDimension=0,
            ),
        )
    elif g.form == "fp16":
        c = op(
            "DEQUANTIZE",
            [const(w.astype(np.float16), key)],
            w.shape,
            "Dequantize",
            version=2,
        )
    else:
        c = const(w, key)
    return op(
        "FULLY_CONNECTED",
        [x, c, b],
        x.shape[:-1] + (w.shape[0],),
        "FullyConnected",
        version=12 if quant else 5,
        keepNumDims=True,
        asymmetricQuantizeInputs=quant,
    )


def reduce(x, total=False):
    return op(
        "SUM" if total else "MEAN",
        [x, ints([-1])],
        x.shape[:-1] + (1,),
        "Reducer",
        keepDims=True,
    )


def norm(x, key=None, kind="rms"):
    if kind == "ln":
        x = x - reduce(x)
    v = x * unary("RSQRT", reduce(x * x, kind == "l2") + 1.0e-6)
    if key:
        w = weight(key + ".weight")
        v = v * (w + 1 if kind == "rms" else w)
        if kind == "ln":
            v = v + weight(key + ".bias")
    return v


def rotary(x, c, s, n):
    a = x.take(-1, 0, n)
    b = x.take(-1, n, n)
    parts = [a * c - b * s, b * c + a * s]
    if x.shape[-1] > 2 * n:
        parts.append(x.take(-1, 2 * n, x.shape[-1] - 2 * n))
    return cat(parts, -1)


def attention(q, k, v, mask=None):
    a = mm(q, k, tb=True) * (q.shape[-1] ** -0.5)
    if mask is not None:
        a = a + mask
    return mm(op("SOFTMAX", [a], a.shape, "Softmax", beta=1.0), v)


def vision(name, form):
    begin("visual.", form)
    t = np.load("tables/" + name + ".npz")
    N = len(t["pos_embeds"])
    x = fc(inp("patches", N, 1536), "patch_embed.proj", True) + t["pos_embeds"]
    c, s = [const(t[k][:, :32]) for k in ("cos", "sin")]
    for i in range(12):
        p = f"blocks.{i}."
        allq = fc(norm(x, p + "norm1", "ln"), p + "attn.qkv", True)
        q, k, v = [
            allq.take(1, j * 768, 768).view(N, 12, 64).tr(1, 0, 2) for j in range(3)
        ]
        h = attention(rotary(q, c, s, 32), rotary(k, c, s, 32), v)
        x = x + fc(h.tr(1, 0, 2).view(N, 768), p + "attn.proj", True)
        h = fc(norm(x, p + "norm2", "ln"), p + "mlp.linear_fc1", True)
        x = x + fc(
            op("GELU", [h], h.shape, "Gelu", approximate=True),
            p + "mlp.linear_fc2",
            True,
        )
    h = fc(norm(x, "merger.norm", "ln").view(N // 4, 3072), "merger.linear_fc1", True)
    y = fc(
        op("GELU", [h], h.shape, "Gelu", approximate=False), "merger.linear_fc2", True
    )
    finish(y, "vision_" + name + ("" if form == "fp32" else "_" + form) + ".tflite")


def full(x, pre, L, c, s, mask):
    p = pre + "self_attn."
    qg = fc(x, p + "q_proj").view(L, 8, 512)
    gate = qg.take(-1, 256, 256).view(L, 2048)
    q = norm(qg.take(-1, 0, 256), p + "q_norm").tr(1, 0, 2)
    k = norm(fc(x, p + "k_proj").view(L, 2, 256), p + "k_norm").tr(1, 0, 2)
    v = fc(x, p + "v_proj").view(L, 2, 256).tr(1, 0, 2)
    q = rotary(q, c, s, 32)
    k = rotary(k, c, s, 32)

    out = api.scaled_dot_product_attention_transposed(
        q.view(1,8,L,256), k.view(1,2,L,256), v.tr(0,2,1).view(1,2,256,L),
        256, 2, 3, mask=mask.view(1,1,L,L), is_global=True, is_causal=True,
    ).view(L,2048)
    return fc(out * unary("LOGISTIC", gate), p + "o_proj")


def chunks(q, k, v, beta, decay, L, initial):
    # Solve the unit triangular system by merging adjacent blocks of
    # size 1,2,...,32. Off-diagonal inverse block = inv22 @ A21 @ inv11.
    H, D, C = 16, 128, 64
    N = (L + C - 1) // C

    def blocked(x, d):
        z = x.view(L, H, d).tr(1, 0, 2)
        if N * C != L:
            z = cat([z, const(np.zeros((H, N * C - L, d), np.float32))], 1)
        return z.view(H, N, C, d)

    q, k, v = [blocked(z, D) for z in (q, k, v)]
    q = q * (D**-0.5)
    beta = blocked(beta, 1)
    u = blocked(decay, 1).view(H, N, C)
    u = op("CUMSUM", [u, ints([2])], u.shape, "Cumsum")
    last = u.take(-1, C - 1, 1).view(H, N, 1, 1)
    u = u.view(H, N, C, 1)
    e = unary("EXP", u)
    tri = const(np.tril(np.ones((C, C), np.float32)))
    decay_mat = unary("EXP", (u - u.tr(0, 1, 3, 2)) * tri) * tri
    kb = k * beta
    a = mm(kb, k, tb=True) * decay_mat * (-np.tril(np.ones((C, C), np.float32), -1))
    eye = const(np.eye(C, dtype=np.float32))
    row, col = np.indices((C, C))
    inv = eye
    for j in range(6):
        bridge = a * (((row ^ col) >> j) == 1).astype(np.float32)
        inv = bridge + eye if j == 0 else inv + mm(inv, mm(bridge, inv))
    w = mm(inv, v * beta)
    kd = mm(inv, kb * e)
    qe = q * e
    scores = mm(q, k, tb=True) * decay_mat
    gain = unary("EXP", last)
    update = k * unary("EXP", last - u)
    outs = []
    state = initial.view(H,D,D)
    for j in range(N):

        def part(t):
            return t.take(1, j, 1).view(H, *t.shape[2:])

        value = part(w)
        if state is not None:
            value = value - mm(part(kd), state)
        y = mm(part(scores), value)
        if state is not None:
            y = y + mm(part(qe), state)
        outs.append(y)
        inc = mm(part(update), value, ta=True)
        state = state * part(gain) + inc
    return cat(outs, 1).take(1, 0, L).tr(1, 0, 2), state.view(1,H,D,D)


class Composite:
    """Outline marked regions into actual StableHLO composite subgraphs."""
    def __init__(self, name, attr):
        self.name, self.attr = name, attr

    def mark_inputs(self, *args):
        self.outer = g.s, g.consts
        self.args = [x for x in args if x is not None]
        self.idx = len(g.m.subgraphs)
        g.s = obj("SubGraph", tensors=[], inputs=[], outputs=[], operators=[],
                  name=self.name+"_"+str(self.idx))
        g.m.subgraphs.append(g.s)
        g.consts = {}
        return tuple(None if x is None else inp("arg"+str(i), *x.shape)
                     for i,x in enumerate(args))

    def mark_outputs(self, *results):
        from flatbuffers import flexbuffers
        g.s.outputs = [x.i for x in results]
        g.s,g.consts = self.outer
        y = op("STABLEHLO_COMPOSITE", self.args, results[0].shape)
        call = g.s.operators[-1]
        call.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
        call.builtinOptions2 = obj("StableHLOCompositeOptions",name=self.name,
            decompositionSubgraphIndex=self.idx,
            compositeAttributes=np.frombuffer(flexbuffers.Dumps(self.attr),np.uint8))
        outputs = (y,)+tuple(X(z.shape) for z in results[1:])
        call.outputs = [x.i for x in outputs]
        return outputs if len(outputs)>1 else y


def short_conv(x, state, w, bias, num_valid_tokens, *, is_gated, use_silu):
    assert not is_gated and use_silu and bias is None and num_valid_tokens is None
    _, L, H = x.shape
    padded = cat([state,x],1)
    z = padded.take(1,0,L) * w.take(1,0,1)
    for t in range(1,4):
        z = z + padded.take(1,t,L) * w.take(1,t,1)
    return silu(z), x.take(1,L-3,3)


def gated_delta_block(conv, zba, a_log, dt, gamma, state, *, valid_mask, eps,
                      norm_eps, mode, use_fused_gdn, output_gate_type):
    assert mode==0 and output_gate_type=="silu" and eps==norm_eps==1e-6
    L = conv.shape[1]
    valid = valid_mask.view(L,1)
    q,k,v = [conv.take(-1,i*2048,2048).view(L,16,128) for i in range(3)]
    q = norm(q * valid.view(L,1,1),kind="l2")
    k = norm(k,kind="l2")
    z = zba.take(-1,0,2048).view(L,2048)
    beta = unary("LOGISTIC",zba.take(-1,2048,16).view(L,16)) * valid
    a = zba.take(-1,2064,16).view(L,16) + dt
    ex = unary("EXP", -unary("ABS", a))
    one = ex + 1.0
    soft = unary("RELU", a) + unary("LOG", one) + binary("DIV", ex - (one - 1.0), one)
    decay = soft * (-unary("EXP",a_log)) * valid
    # Replace the non-portable inner CUSTOM op with the equivalent block solve below.
    y, next_state = chunks(q,k,v,beta,decay,L,state)
    y = (norm(y) * gamma).view(L,2048) * silu(z) * valid
    return y.view(1,L,2048), next_state


from upstream_builders import builders
api = builders(X,Composite,short_conv,gated_delta_block,cat,mm,op)


def delta(x, pre, L, valid):
    p = pre + "linear_attn."
    def proj(s):
        return fc(x,p+"in_proj_"+s)
    kernel = weight(p+"conv1d.weight")[:,0,:].T.reshape(1,4,6144)
    conv, _ = api.apply_short_conv_step(
        proj("qkv").view(1,L,6144), const(np.zeros((1,3,6144),np.float32)),
        const(kernel), conv_L_cache=4, is_gated=False, use_silu=True)
    zba = cat([proj(s) for s in ("z","b","a")],1).view(1,L,2080)
    y, _ = api.apply_gated_delta_block(
        conv,zba,const(np.zeros((1,16,128,128),np.float32)),
        const(weight(p+"A_log")),const(weight(p+"dt_bias")),const(weight(p+"norm.weight")),
        valid.view(1,L),eps=1e-6,norm_eps=1e-6)
    return fc(y.view(L,2048), p+"out_proj")


def backbone(L, form, suffix=""):
    begin("language_model.", form)
    x = inp("inputs_embeds", 1, L, 1024).view(L, 1024)
    c = inp("cos", L, 32)
    s = inp("sin", L, 32)
    mask = inp("valid", 1, L)
    valid = mask.view(L, 1)
    x = x * valid
    causal = np.triu(np.full((L, L), -1.0e9, np.float32), 1)
    attention_mask = (mask - 1.0) * 1.0e9 + causal
    for i in range(24):
        p = f"layers.{i}."
        h = norm(x, p + "input_layernorm")
        h = full(h, p, L, c, s, attention_mask) if i % 4 == 3 else delta(h, p, L, valid)
        x = (x + h) * valid
        h = norm(x, p + "post_attention_layernorm")
        h = fc(
            silu(fc(h, p + "mlp.gate_proj")) * fc(h, p + "mlp.up_proj"),
            p + "mlp.down_proj",
        )
        x = x + h
    out = norm(x, "norm").view(1, L, 1024)
    finish(
        out, "backbone" + suffix + ("" if form == "fp32" else "_" + form) + ".tflite"
    )


if __name__ == "__main__":
    np.savez(
        "tables/heads.npz",
        **{key[6:]: W.get_tensor(key) for key in W.keys() if "vlm." not in key},
    )
    np.save("tables/embed.npy", W.get_tensor("model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight"))
    for name in ["frame", "fovea"]:
        vision(name, "fp16")
    backbone(1139, "fp16")

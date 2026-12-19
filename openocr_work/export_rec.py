"""Static strip with independent, padded text lines and compact attention."""

import numpy as np
from graph import Graph, I, S


def norm(g, x, n, center=False, divisor=1):
    shape = g.shape(x)
    axis = g.const([len(shape) - 1], I)

    def mean(a):
        return g.op("MEAN", [a, axis], shape[:-1] + (1,), "Reducer", keepDims=True)

    if center:
        x = g.sub(x, mean(x))
    inv = g.unary("RSQRT", g.add(mean(g.mul(x, x)), g.const(1e-6 / (divisor * divisor))))
    x = g.mul(g.mul(x, inv), g.weight(g.w[n + ".weight"], n + ".weight"))
    return g.add(x, g.weight(g.w[n + ".bias"], n + ".bias")) if center else x


def token_layout(g, stage, width, h, w):
    count = h * w // 2
    # Active flat positions, inverse map, local RoPE index, line identifiers
    active = g.input(f"positions{stage}", (count,), I)
    inverse = g.input(f"inverse{stage}", (h * w,), I)
    local = g.input(f"local{stage}", (count,), I)
    ids = g.input(f"lines{stage}", (count,), I)
    eq = g.op("EQUAL", [ids, g.reshape(ids, count, 1)], (count, count), dtype=S.TensorType.BOOL)
    bias = g.op("SELECT_V2", [eq, g.const(0.0), g.const(-10000.0)], (count, count))
    ij = np.indices((h, w)).reshape(2, -1).T
    half = width // 2
    freq = 1.0 / (10000.0 ** (np.arange(0, half, 2, dtype=np.float32) / half))
    angles = (ij.astype(np.float32)[:, :, None] * freq).reshape(-1, half).repeat(2, axis=1)
    cos = g.gather(g.const(np.cos(angles)), local)
    sin = g.gather(g.const(np.sin(angles) * np.tile([-1, 1], half)), local)
    swap = g.const(np.arange(width) ^ 1, I)

    def rope(x):
        return g.add(g.mul(x, cos), g.mul(g.gather(x, swap, 2), sin))

    def pack(x):
        return g.gather(g.reshape(x, h * w, g.shape(x)[-1]), active)

    def unpack(x):
        return g.reshape(g.gather(x, inverse), 1, h, w, g.shape(x)[-1])

    return pack, unpack, rope, bias


def attention(g, x, n, rope, bias, heads):
    t, c = g.shape(x)
    width = c // heads
    qkv = g.fc(norm(g, x, n + ".norm1"), n + ".qkv")
    q, k, v = [g.transpose(g.reshape(g.slice(qkv, i * c, c), t, heads, width), 1, 0, 2) for i in range(3)]
    scores = g.op("BATCH_MATMUL", [rope(q), rope(k)], (heads, t, t), "BatchMatMul", adjY=True)
    scores = g.add(g.mul(scores, g.const(width**-0.5)), bias)
    weights = g.unary("SOFTMAX", scores, "Softmax", beta=1.0)
    mixed = g.op("BATCH_MATMUL", [weights, v], (heads, t, width), "BatchMatMul")
    x = g.add(x, g.fc(g.reshape(g.transpose(mixed, 1, 0, 2), t, c), n + ".proj"))
    y = norm(g, x, n + ".norm2")
    gate = g.fc(y, n + ".mlp.w1")
    y = g.mul(g.mul(gate, g.unary("LOGISTIC", gate)), g.fc(y, n + ".mlp.w3"))
    return g.add(x, g.fc(y, n + ".mlp.w2"))


def encoder(g, enc, scales, preprocess):
    h = max(size[1] for size in preprocess["base_shape"])
    w = preprocess["base_h"] * preprocess["max_ratio"]
    x = g.input("rgb", (1, h, w, g.w["encoder.pope.0.conv.weight"].shape[1]))
    mask2 = g.input("mask2", (1, h // 2, w // 2, 1))
    mask4 = g.input("mask4", (1, h // 4, w // 4, 1))
    for j, m in enumerate([mask2, mask4]):
        n = f"encoder.pope.{j}"
        x = g.conv(x, n + ".conv", n + ".norm", (2, 2))
        x = g.mul(g.unary("GELU", x, "Gelu"), m)
    for s, mix in enumerate(enc["mixer"]):
        local_count = mix.count("Conv")
        name = f"encoder.stages.{s}"
        for j in range(local_count):
            n = name + f".blocks.{j}"
            y = norm(g, g.conv(x, n + ".dwconv"), n + ".norm", True)
            y = g.fc(g.unary("GELU", g.fc(y, n + ".pw1"), "Gelu"), n + ".pw2")
            x = g.mul(g.add(x, y), mask4)
        if s:
            pack, unpack, rope, bias = token_layout(
                g, s, g.shape(x)[-1] // enc["num_heads"][s], *g.shape(x)[1:3]
            )
            x = pack(x)
            for j in range(local_count, enc["depths"][s]):
                x = attention(g, x, name + f".blocks.{j}", rope, bias, enc["num_heads"][s])
            x = unpack(x)
        if s < 2:
            n = name + ".downsample"
            # RMS(x/d, eps/d²) = RMS(x, eps), with exact binary scaling.
            divisor = scales.get(n + ".norm", 1)
            x = g.conv(g.mul(x, mask4), n + ".conv", stride=tuple(enc["sub_k"][s]), divisor=divisor)
            x = norm(g, x, n + ".norm", divisor=divisor)
            if s == 0:
                x = g.mul(x, mask4)
    return x


def export(source, path, rec, precision, scales):
    g = Graph(source, precision)
    g.start("ctc")
    x = encoder(g, rec["architecture"]["Encoder"], scales, rec["preprocess"])
    pool = g.input("pool", g.shape(x)[:3] + (1,))
    x = g.op("SUM", [g.mul(x, pool), g.const([1], I)], (1, *g.shape(x)[2:]), "Reducer", keepDims=False)
    x = g.unary("HARD_SWISH", g.fc(x, "encoder.last_stage_layer.last_conv"))
    x = g.unary("SOFTMAX", g.fc(x, "decoder.fc"), "Softmax", beta=1.0)
    g.finish(probabilities=x)
    g.write(path)

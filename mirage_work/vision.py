"""Mirage perception, including the 65-tap Walsh-domain GLUs and text reader."""
import numpy as np

from .graph import MirageGraph, OP, TT


def walsh():
    # Gray-code, bit-reversed row order. The sequency matrix is symmetric.
    i = np.arange(512)
    rows = [int(f"{v:09b}"[::-1], 2) for v in i ^ (i >> 1)]
    signs = np.array([(-1)**j.bit_count() for j in range(512)])
    return (signs[np.array(rows)[:, None] & i] / np.sqrt(512)).astype("f")


def bands(w):
    # For each 32 consecutive outputs take 96 inputs, including the halo on
    # both sides. Zero coefficients outside [0,512) implement zero padding.
    i, j = np.indices(w.shape)
    blocks = np.zeros((16, 32, 96), "f")
    blocks[i//32, i%32, j + i%32] = w * ((i+j >= 32) & (i+j < 544))
    return blocks


def hconv(g, x, prefix, transform):
    shape = g.shape(x)
    n = int(np.prod(shape[:-1]))

    pad = g.const(np.zeros((1, n, 32)))

    def window(y):
        # Add one neighbor on each side. Unused boundary coefficients are zero.
        blocks = g.transpose(g.reshape(y, n, 16, 32), 1, 0, 2)
        left = g.cat([pad, g.slice(blocks, [0, 0, 0], [15, n, 32])], 0)
        right = g.cat([g.slice(blocks, [1, 0, 0], [15, n, 32]), pad], 0)
        return g.cat([left, blocks, right], 2)

    def band(y, name):
        kernel = bands(g.weights[prefix + "/hconv/" + name + "_conv"])
        b = g.bmm(y, g.const(kernel), True)
        return g.reshape(g.transpose(b, 1, 0, 2), *shape)

    z = window(g.fc(g.norm(x, prefix + "/hconv_norm"), transform))
    gate = g.add(band(z, "gate"), g.const(g.weights[prefix + "/hconv/gate_bias"]))
    gate = g.op(OP.GELU, [gate], options="Gelu", approximate=True)
    return g.fc(band(window(g.mul(gate, band(z, "value"))), "out"), transform)


def body(g, x, i, mask, transform):
    p = f"body_{i}"
    z = g.norm(x, p + "/mix_norm")

    def branch(name):
        return g.add(g.conv(z, p + "/mix/dw_" + name), g.const(g.weights[p + "/mix/b_" + name]))

    mix = g.conv(g.mul(branch("value"), g.silu(branch("gate"))), p + "/mix/dw_down")
    x = g.add(x, g.mul(mix, mask))
    h = hconv(g, x, p, transform)
    y = g.mul(h, mask)
    r = g.op(OP.SQRT, [g.add(g.reduce(g.mul(y, y), [1, 2], OP.SUM), g.const([1e-6]))])
    den = g.add(g.reduce(r, [-1]), g.const([1e-6]))
    grn = g.op(OP.DIV, [g.mul(g.scale(h, g.weights[p + "/grn/gamma"]), r), den], options="Div")
    return g.add(x, g.mul(g.add(g.add(h, grn), g.const(g.weights[p + "/grn/beta"])), mask))


def top(g, x, i, mask, bias, rope, transform):
    p = f"top_{i}"
    a = p + "/self_attn/"
    z = g.norm(x, p + "/attn_norm")

    def heads(name, count, width):
        y = g.project(z, a + name + "_proj")
        return g.transpose(g.reshape(y, 260, count, width), 1, 0, 2)

    q = g.rotate(g.norm(heads("q", 4, 32), a + "q_norm"), *rope)
    k = g.rotate(g.norm(heads("k", 1, 32), a + "k_norm"), *rope)
    att = g.attend(q, k, heads("v", 1, 64), bias)
    att = g.reshape(g.transpose(att, 1, 0, 2), 260, 256)
    att = g.project(g.mul(att, g.sigmoid(g.project(z, a + "gate_proj"))), a + "out_proj")
    gate = g.const(1 / (1 + np.exp(-g.weights[p + "/attn_gate"])))
    x = g.add(x, g.mul(g.norm(att, p + "/post_attn_norm"), g.mul(mask, gate)))
    return g.add(x, g.mul(hconv(g, x, p, transform), mask))


def neck(g, cells, features, masks):
    def up(x):
        size = g.shape(x)[1] * 2
        return g.op(OP.RESIZE_NEAREST_NEIGHBOR, [x, g.const([size, size], TT.INT32)],
                    [1, size, size, 128], "ResizeNearestNeighbor")

    def residual(x, mask, norm, dw, pw):
        y = g.conv(g.silu(g.norm(x, "dense/" + norm)), "dense/" + dw)
        return g.mul(g.add(x, g.project(y, "dense/" + pw)), mask)

    mid = up(g.reshape(g.project(cells, "dense/coarse"), 1, 16, 16, 128))
    mid = g.mul(g.add(mid, g.project(features[16], "dense/mid")), masks[16])
    mid = residual(mid, masks[16], "neck_norm", "neck_dw", "neck_pw")
    d = g.mul(g.add(up(mid), g.project(features[8], "dense/fine")), masks[8])
    for i in range(3):
        d = residual(d, masks[8], f"block_norm_{i}", f"dw_{i}", f"pw_{i}")
    return g.mul(g.silu(g.norm(d, "dense/final_norm")), masks[8])


def vision(weights, path):
    g = MirageGraph(weights)
    x = g.input("pixels", [1, 512, 512, 3])
    masks = {s: g.input(f"valid_{s}", [1, 512//s, 512//s, 1]) for s in (2, 4, 8, 16, 32)}
    features = {}
    for j, (s, m) in enumerate(masks.items()):
        if j == 0:
            y = g.conv(x, "stem/w0", (2, 2), depthwise=False)
        else:
            y = g.project(g.conv(x, f"stem/dw_{j}", (2, 2)), f"stem/pw_{j}")
        x = features[s] = g.silu(g.mul(g.norm(y, f"stem/norm_{j}"), m))

    transform = g.const(walsh())
    for i in range(16):
        x = body(g, x, i, masks[32], transform)
    x = g.cat([g.reshape(x, 256, 512), g.const(weights["registers"])], 0)
    mask = g.cat([g.reshape(masks[32], 256, 1), g.const(np.ones((4, 1)))], 0)
    bias = g.scale(g.add(g.reshape(mask, 260), g.const([-1])), 1e9)
    freq = 10000. ** (-np.arange(8) / 8)
    rows, cols = np.indices((16, 16)).reshape(2, 256, 1)
    angles = np.pad(np.hstack([rows * freq, cols * freq]), ((0, 4), (0, 0)))
    rope = g.const(np.cos(angles)), g.const(np.sin(angles))
    levels = []
    for i in range(12):
        cells = g.slice(x, [0, 0], [256, 512])
        levels.append(g.scale(g.norm(cells, f"level_norm_{i}"), weights["level_gates"][i]))
        x = top(g, x, i, mask, bias, rope, transform)
    cells = g.norm(g.slice(x, [0, 0], [256, 512]), "enc_norm")
    for level in levels:
        cells = g.add(cells, level)
    cells = g.mul(cells, g.reshape(masks[32], 256, 1))
    d = neck(g, cells, features, masks)
    raw = g.add(g.project(d, "dense/out"), g.const(weights["dense/bias"]))
    g.write(path, raw, cells, d)


def reader(weights, path, int8=False):
    g = MirageGraph(weights, int8)
    x = g.input("strip", [1, 48, 320, 3])
    x = g.norm(g.conv(x, "reader/w0", (2, 2), depthwise=False), "reader/stage_norm_0")
    for i, stride in enumerate(((2, 2), (2, 1), (2, 1))):
        x = g.project(g.conv(g.silu(x), f"reader/dw_{i}", stride), f"reader/pw_{i}")
        x = g.norm(x, f"reader/stage_norm_{i+1}")
    x = g.reduce(g.silu(x), [1])
    for i in range(4):
        y = g.conv(g.norm(x, f"reader/norm_{i}"), f"reader/mix_{i}")
        z = g.project(y, f"reader/up_{i}")
        v, gate = [g.slice(z, [0, 0, 0, j], [1, 1, 80, 384]) for j in (0, 384)]
        x = g.add(x, g.project(g.mul(v, g.silu(gate)), f"reader/down_{i}"))
    g.int8 = False  # Preserve the final CTC projection and its near-tied spaces.
    logits = g.project(g.norm(x, "reader/final_norm"), "reader/out")
    g.write(path, g.add(g.reshape(logits, 80, 307), g.const(weights["reader/out/bias"])))

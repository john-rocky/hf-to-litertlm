"""Causal AudioVAE V2. One four-frame patch in, 7680 samples out."""

import numpy as np
import torch
from ai_edge_litert import schema_py_generated as fb

if __package__:
    from .graph import Graph
else:
    from graph import Graph


def upsample(g, x, history, w, b):
    # Kernel width = 2*stride. Each output phase uses exactly two rows:
    # the second half of the preceding kernel and the first of this one.
    c, d, k = w.shape
    stride = k // 2
    length = g.shape(x)[2]
    prev = g.cut(history, 2, 0, length)
    pairs = g.cat(3, prev, x)
    filt = np.concatenate((w[:, :, stride:], w[:, :, :stride]), 0).transpose(2, 1, 0)
    y = g.linear(pairs, filt.reshape(stride * d, 2 * c), np.tile(b, stride))
    return g.reshape(y, 1, 1, length * stride, d)


def export_vae(model, out):
    checkpoint = torch.load(model / "audiovae.pth", map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    weights = {k: v.float() for k, v in state.items() if k.startswith("decoder.")}

    def param(key):
        return weights["decoder." + key].numpy()

    def kernel(p):
        v, scale = (weights["decoder." + p + "." + s] for s in ("weight_v", "weight_g"))
        return torch._weight_norm(v, scale, 0).numpy(), param(p + ".bias")

    return build_vae(Graph(), out, param, kernel)


def build_vae(g, out, param, kernel, bucket=None):
    frame = g.input("frame", 1, 4, 64)
    # One flat state tensor packs every causal input tail in execution order.
    channels = [1024, 512, 256, 128, 64, 32]
    size = 6 * (64 + 32) + sum((2 + 6 * (1 + 3 + 9)) * c for c in channels)
    state = g.input("state", size)
    offset = 0
    tails = []

    def extend(x, n):
        nonlocal offset
        _, _, length, c = g.shape(x)
        span = n * c
        prev = g.reshape(g.cut(state, 0, offset, span), 1, 1, n, c)
        offset += span
        full = g.cat(2, prev, x)
        # Keep part of the old tail too when this chunk is shorter than n.
        tails.append(g.reshape(g.cut(full, 2, length, n), span))
        return full

    def snake(x, p):
        a = param(p + ".alpha").reshape(-1)
        y = g.unary("SIN", g.mul(x, g.constant(a)))
        return g.add(x, g.mul(g.mul(y, y), g.constant(1 / (a + 1e-9))))

    def conv(x, p, dilation=1):
        w, b = kernel(p)
        if w.shape[2] == 1:
            return g.linear(x, w[:, :, 0], b)
        shape = g.shape(x).copy()
        shape[-1] = len(b)
        padded = extend(x, 6 * dilation)
        depthwise = w.shape[1] == 1
        filt = w.transpose(1, 2, 0)[None] if depthwise else w.transpose(0, 2, 1)[:, None]
        return g.op(
            "DEPTHWISE_CONV_2D" if depthwise else "CONV_2D",
            [padded, g.constant(filt), g.constant(b)],
            shape,
            "DepthwiseConv2D" if depthwise else "Conv2D",
            strideW=1,
            strideH=1,
            padding=fb.Padding.VALID,
            dilationWFactor=dilation,
            version=2 if dilation > 1 else 1,
            **({"depthMultiplier": 1} if depthwise else {}),
        )

    x = conv(conv(g.reshape(frame, 1, 1, 4, 64), "model.0"), "model.1")
    if bucket is None:
        bucket = int(np.searchsorted(param("sr_bin_boundaries"), 48000))
    for i in range(2, 8):
        sr = f"sr_cond_model.{i}."
        scale, bias = (g.constant(param(sr + k + "_embed.weight")[bucket]) for k in ("scale", "bias"))
        x = g.add(g.mul(x, scale), bias)
        p = f"model.{i}.block."
        x = snake(x, p + "0")
        x = upsample(g, x, extend(x, 1), *kernel(p + "1"))
        for j, dilation in enumerate((1, 3, 9), 2):
            r = p + f"{j}.block."
            h = conv(snake(x, r + "0"), r + "1", dilation)
            x = g.add(x, conv(snake(h, r + "2"), r + "3"))
    pcm = g.unary("TANH", conv(snake(x, "model.8"), "model.9"))
    assert offset == size
    g.write(out / "vae.tflite", pcm=g.reshape(pcm, 7680), next_state=g.cat(0, *tails))
    return size

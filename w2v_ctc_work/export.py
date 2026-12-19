"""Static waveform frontend and encoder shards. Emit weights directly in storage precision."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

from tts.voxcpm2.graph import Graph, T, fb, quantize
from .layout import POS, OLD
from .run import frame_count


class Encoder(Graph):
    def __init__(self, weights, config, variant):
        super().__init__()
        self.weights, self.c, self.variant = weights, config, variant

    def get(self, name):
        f, key = self.weights[name]
        return f.get_tensor(key).float().numpy()

    def storage(self, w):
        if self.variant == "float32":
            return self.constant(w)
        if self.variant == "int8":
            q, scales = quantize(w.reshape(len(w), -1), 8)
            params = fb.QuantizationParametersT()
            params.scale, params.zeroPoint = scales, np.zeros(len(w), np.int64)
            source = self.tensor(w.shape, data=q.reshape(w.shape), dtype=T.INT8, quant=params)
            version = 5
        else:
            source = self.constant(w, T.FLOAT16)
            version = 3
        return self.op("DEQUANTIZE", [source], w.shape, "Dequantize", version=version)

    def dense(self, x, name):
        w = self.get(name + ".weight")
        b = self.constant(self.get(name + ".bias"))
        return self.op("FULLY_CONNECTED", [x, self.storage(w), b], [self.shape(x)[0], len(w)],
                       "FullyConnected", version=5)

    def activation(self, x, kind):
        if kind in ("swish", "silu"):
            return self.silu(x)
        if kind in ("relu", "tanh"):
            return self.unary(kind.upper(), x)
        # LiteRT 2.4.1 supports exact GELU in the OpenCL elementwise kernel.
        # The tanh approximation moves boundaries even on short utterances.
        if kind == "gelu":
            return self.op("GELU", [x], self.shape(x), "Gelu", approximate=False)
        # Only models explicitly trained with tanh GELU take this branch.
        half = self.mul(x, self.constant([0.5]))
        cubic = self.mul(self.mul(x, x), x)
        z = self.add(x, self.mul(self.constant([0.044715]), cubic))
        tanh = self.unary("TANH", self.mul(z, self.constant([np.sqrt(2 / np.pi)])))
        return self.mul(half, self.add(tanh, self.constant([1])))

    def norm(self, x, name, eps=None, group=False):
        # GroupNorm here has exactly one channel per group. Reduce the valid time
        # positions in NHWC, excluding the right pad from both moments.
        if group:
            mask = self.input("samples", 1, 1, self.shape(x)[2], 1)
            scale = self.input("scale", 1)

        def mean(a):
            if group:
                return self.mul(self.reduce("MEAN", self.mul(a, mask), [2]), scale)
            return self.reduce("MEAN", a, [len(self.shape(a)) - 1])

        centered = self.binary("SUB", x, mean(x))
        var = mean(self.mul(centered, centered))
        inv = self.unary("RSQRT", self.add(var, self.constant([eps or self.c["layer_norm_eps"]])))
        y = self.mul(self.mul(centered, inv), self.constant(self.get(name + ".weight")))
        return self.add(y, self.constant(self.get(name + ".bias")))

    def conv(self, x, w, name, stride):
        # PyTorch OIK -> LiteRT OHWI, grouped when I is smaller than the input depth.
        out, _, k = w.shape
        weights = self.storage(w.transpose(0, 2, 1)[:, None])
        bias = self.get(name + ".bias") if name + ".bias" in self.weights else np.zeros(out)
        width = (self.shape(x)[2] - k) // stride + 1
        return self.op("CONV_2D", [x, weights, self.constant(bias)], [1, 1, width, out], "Conv2D",
                       padding=fb.Padding.VALID, strideW=stride, strideH=1)

    def frontend(self, p):
        n = p["window"]
        x = self.reshape(self.input("audio", 1, n), 1, 1, n, 1)
        for i, s in enumerate(self.c["conv_stride"]):
            base = f"wav2vec2.feature_extractor.conv_layers.{i}."
            x = self.conv(x, self.get(base + "conv.weight"), base + "conv", s)
            if i == 0 or not p["group"]:
                x = self.norm(x, base + "layer_norm", eps=1e-5, group=p["group"])
            x = self.activation(x, self.c["feat_extract_activation"])
        t, width = self.shape(x)[2:]
        x = self.norm(self.reshape(x, t, width), "wav2vec2.feature_projection.layer_norm")
        x = self.dense(x, "wav2vec2.feature_projection.projection")
        # Padding must be zero before the positional convolution, even with a biased projection.
        x = self.mul(x, self.input("valid", t, 1))
        d = self.c["hidden_size"]
        g, v = [torch.from_numpy(self.get(POS + f"parametrizations.weight.original{i}")) for i in range(2)]
        w = torch._weight_norm(v, g, 2).numpy()
        left = w.shape[2] // 2
        right = w.shape[2] - 1 - left
        pads = self.constant([[0, 0], [0, 0], [left, right], [0, 0]], T.INT32)
        padded = self.op("PAD", [self.reshape(x, 1, 1, t, d), pads], [1, 1, t + left + right, d], "Pad")
        pos = self.conv(padded, w, POS.rstrip("."), 1)
        x = self.add(x, self.activation(self.reshape(pos, t, d), self.c["feat_extract_activation"]))
        return x if self.c["do_stable_layer_norm"] else self.norm(x, "wav2vec2.encoder.layer_norm")

    def attention(self, x, base, bias):
        t, d = self.shape(x)
        heads = self.c["num_attention_heads"]
        width = d // heads

        def project(k):
            y = self.dense(x, base + f"attention.{k}_proj")
            return self.transpose(self.reshape(y, t, heads, width), 1, 0, 2)

        q, k, v = map(project, "qkv")
        q = self.mul(q, self.constant([width ** -0.5]))
        scores = self.op("BATCH_MATMUL", [q, k], [heads, t, t], "BatchMatMul", adjY=True)
        a = self.op("SOFTMAX", [self.add(scores, bias)], [heads, t, t], "Softmax", beta=1.)
        y = self.op("BATCH_MATMUL", [a, v], [heads, t, width], "BatchMatMul")
        return self.dense(self.reshape(self.transpose(y, 1, 0, 2), t, d), base + "attention.out_proj")

    def encoder(self, p, layers, last):
        t = frame_count(p["window"], p)
        x = self.input("hidden", t, self.c["hidden_size"])
        if layers:
            bias = self.input("bias", 1, 1, t)
        stable = self.c["do_stable_layer_norm"]
        for i in layers:
            base = f"wav2vec2.encoder.layers.{i}."
            first, second = base + "layer_norm", base + "final_layer_norm"
            x = self.add(x, self.attention(self.norm(x, first) if stable else x, base, bias))
            if not stable:
                x = self.norm(x, first)
            z = self.dense(self.norm(x, second) if stable else x, base + "feed_forward.intermediate_dense")
            z = self.activation(z, self.c["hidden_act"])
            x = self.add(x, self.dense(z, base + "feed_forward.output_dense"))
            if not stable:
                x = self.norm(x, second)
        if not last:
            return x
        if stable:
            x = self.norm(x, "wav2vec2.encoder.layer_norm")
        return self.dense(x, "lm_head")


def export(source, out, plan):
    c, p = plan["config"], plan["params"]
    with ExitStack() as stack:
        weights = {}
        for filename in plan["weights"]:
            f = stack.enter_context(safe_open(source / filename, framework="pt", device="cpu"))
            weights.update({OLD.get(k, k): (f, k) for k in f.keys()})
        for i, file in enumerate(p["graphs"]):
            graph = Encoder(weights, c, plan["variant"])
            if i == 0:
                y = graph.frontend(p)
            else:
                layers = range((i - 1) * plan["chunk"], min(i * plan["chunk"], c["num_hidden_layers"]))
                y = graph.encoder(p, layers, i == len(p["graphs"]) - 1)
            graph.write(out / file, output=y)
            del graph


if __name__ == "__main__":
    source, out, plan = map(Path, sys.argv[1:])
    export(source, out, json.loads(plan.read_text()))

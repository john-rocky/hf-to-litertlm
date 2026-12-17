"""Static Caramel-2 float32 graphs with optional fp16 weight storage."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts.voxcpm2.export import Transformer
from tts.voxcpm2.graph import Graph, T
from tts.voxcpm2.vae import build_vae

CAPACITY = 512


class WeightStorage:
    """Store the large matrices in float32 or as scaled fp16 constants."""

    def linear(self, x, w, b=None, bits=None):
        if not self.half:
            return super().linear(x, w, b)
        # Move the exponent range of the BF16 matrix up before storing
        # in fp16. Undo the power of two before adding any bias.
        scale = 2.0 ** int(np.floor(np.log2(65504.0 / float(np.max(np.abs(w))))))
        weight = self.constant(w * scale, T.FLOAT16)
        weight = self.op("DEQUANTIZE", [weight], w.shape, "Dequantize", version=3)
        y = self.op("FULLY_CONNECTED", [x, weight, -1], self.shape(x)[:-1] + [len(w)],
                    "FullyConnected", version=5, keepNumDims=True)
        y = self.mul(y, self.constant([1 / scale]))
        return self.add(y, self.constant(b)) if b is not None else y


class Vocoder(WeightStorage, Graph):
    def __init__(self, half):
        super().__init__()
        self.half = half


class Acoustic(WeightStorage, Transformer):
    def __init__(self, weights, half):
        super().__init__(weights)
        self.half = half

    def rounded(self, x):
        # The original rounds between operators, even on CPU. Retain
        # float32 arithmetic and reproduce those rounding points explicitly.
        y = self.op("CAST", [x], self.shape(x), "Cast", inDataType=T.FLOAT32, outDataType=T.BFLOAT16)
        self.sg.tensors[y].type = T.BFLOAT16
        return self.op("CAST", [y], self.shape(x), "Cast", inDataType=T.BFLOAT16, outDataType=T.FLOAT32)

    def fc(self, x, key):
        y = self.linear(x, self.array(key + ".weight"))
        if key + ".bias" in self.weights:
            y = self.add(y, self.constant(self.array(key + ".bias")))
        return self.rounded(y)

    def total(self, x):
        # MLX CPU reduces left to right. A tree reduction can change
        # the next rounded value and hence every following audio patch.
        sums = self.op("CUMSUM", [x, self.constant([-1], T.INT32)], self.shape(x), "Cumsum")
        return self.cut(sums, -1, self.shape(x)[-1] - 1, 1)

    def norm(self, x, key):
        mean = self.mul(self.total(self.mul(x, x)), self.constant([1 / self.shape(x)[-1]]))
        # XNNPACK's approximate RSQRT can move activations across BF16 ties.
        ms = self.add(mean, self.constant([1e-5]))
        root = self.op("POW", [ms, self.constant([0.5])], self.shape(ms))
        scale = self.binary("DIV", self.constant([1]), root)
        unit = self.rounded(self.mul(x, scale))
        return self.rounded(self.mul(unit, self.constant(self.array(key + ".weight"))))

    def rotate(self, x, rope):
        return self.rounded(super().rotate(x, rope)) if rope else x

    def attend(self, q, k, v, mask):
        q = self.rounded(self.mul(q, self.constant([0.08837890625])))  # bf16(128**-0.5)
        scores = self.rounded(self.op("BATCH_MATMUL", [q, k], self.shape(q)[:-1] + [self.shape(k)[1]],
                                      "BatchMatMul", adjY=True))
        if mask is not None:
            scores = self.add(scores, mask)
        exp = self.softmax_exp(self.binary("SUB", scores, self.reduce("REDUCE_MAX", scores, [-1])))
        probs = self.rounded(self.mul(exp, self.binary("DIV", self.constant([1]), self.total(exp))))
        return self.rounded(self.op("BATCH_MATMUL", [probs, v], self.shape(q), "BatchMatMul"))

    def cast_index(self, x, op="CAST"):
        idx = self.op(op, [x], self.shape(x))
        self.sg.tensors[idx].type = T.INT32
        return idx

    def softmax_exp(self, x):
        # Tabulate the CPU exponential on the grid of differences of
        # bfloat16 scores. Keep native EXP for out-of-grid differences.
        scale = 65536
        limit = 64 * scale
        if not hasattr(self, "exp_table"):
            grid = mx.arange(limit + 1, dtype=mx.float32) / -scale
            self.exp_table = self.constant(np.array(mx.exp(grid)))
        z = self.mul(x, self.constant([-scale]))
        idx = self.op("MINIMUM", [self.unary("ROUND", z), self.constant([limit])], self.shape(z))
        on_grid = self.op("EQUAL", [idx, z], self.shape(z))
        self.sg.tensors[on_grid].type = T.BOOL
        val = self.op("GATHER", [self.exp_table, self.cast_index(idx)], self.shape(x), "Gather", axis=0)
        return self.op("SELECT_V2", [on_grid, val, self.unary("EXP", x)], self.shape(x))

    def silu(self, x):
        # Index all 65536 bfloat16 encodings by their signed upper half.
        if not hasattr(self, "silu_table"):
            bits = mx.arange(-32768, 32768, dtype=mx.int32).astype(mx.uint16)
            z = bits.view(mx.bfloat16)
            table = np.array((z * mx.sigmoid(z)).astype(mx.float32))
            self.silu_table = self.constant(np.nan_to_num(table))
        idx = self.op("RIGHT_SHIFT", [self.cast_index(x, "BITCAST"), self.constant([16], T.INT32)], self.shape(x))
        self.sg.tensors[idx].type = T.INT32
        idx = self.add(idx, self.constant([32768], T.INT32))
        self.sg.tensors[idx].type = T.INT32
        return self.op("GATHER", [self.silu_table, idx], self.shape(x), "Gather", axis=0)

    def flow(self, out, table):
        p = "feat_decoder.estimator."
        x = self.input("x", 1, 4, 64)
        cond = self.input("cond", 1, 4, 64)
        mu = self.input("mu", 1, 2, 1024)

        def embed(name, value):
            key = p + name
            return self.fc(self.silu(self.fc(value, key + ".linear_1")), key + ".linear_2")

        zero = self.constant(np.repeat([0, 1], 512).reshape(1, 1, -1))
        t = embed("time_mlp", self.input("time", 1, 1, 1024))
        t = self.rounded(self.add(t, embed("delta_time_mlp", zero)))
        tail = self.cat(1, t, self.fc(cond, p + "cond_proj"), self.fc(x, p + "in_proj"))
        prefix = self.cat(0, mu, self.constant(np.zeros((1, 2, 1024))))
        h = self.local(self.cat(1, prefix, self.cat(0, tail, tail)), p + "decoder", table)
        self.write(out / "flow.tflite", velocity=self.fc(self.cut(h, 1, 7, 4), p + "out_proj"))


def rotary(b):
    inv = 1 / (b["rope_theta"] ** (np.arange(0, 128, 2, dtype=np.float32) / 128))
    angles = np.outer(np.arange(CAPACITY, dtype=np.float32), 1 / np.array(b["rope_short_factor"], np.float32)) * inv
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def vocoder(model, out, half):
    # Caramel stores pre-normalized [out, kernel, in] filters and has
    # already selected the 48 kHz conditioning vectors.
    weights = load_file(model / "vocoder.safetensors")

    def param(key):
        if key.startswith("sr_cond_model."):
            _, i, kind, _ = key.split(".")
            return weights[f"b{int(i)-2}.sr_{kind.split('_')[0]}"].numpy().reshape(1, -1)
        return weights[translate(key)].numpy().reshape(-1)

    def translate(key):
        parts = key.split(".")
        i = int(parts[1])
        if i in (0, 1, 8, 9):
            return {0: "in0", 1: "in1", 8: "out.a", 9: "out"}[i]
        prefix = f"b{i-2}."
        j = int(parts[3])
        if j < 2:
            return prefix + ("up_a" if j == 0 else "up")
        k = int(parts[5])
        return prefix + f"r{j-2}." + ("a" if k % 2 == 0 else "w") + str(k)

    def kernel(key):
        k = translate(key)
        if ".r" in k:
            w, b = k, k.replace(".w", ".b")
        else:
            sep = "_" if k.endswith("up") else "."
            w, b = k + sep + "w", k + sep + "b"
        axes = (2, 0, 1) if k.endswith("up") else (0, 2, 1)
        return weights[w].numpy().transpose(axes), weights[b].numpy()

    return build_vae(Vocoder(half), out, param, kernel, bucket=0)


def export(model, out, recipe):
    mx.set_default_device(mx.cpu)
    w = load_file(model / "model.safetensors")
    half = recipe == "fp16"
    out.mkdir(parents=True, exist_ok=True)
    table = rotary(json.loads((model / "config.json").read_text())["backbone"])
    np.save(out / "rope.npy", table)
    w["base_lm.embed_tokens.weight"].view(torch.uint16).numpy().tofile(out / "embedding.bf16")
    voices = load_file(model / "voices.safetensors")
    np.savez(out / "voices.npz", **{k: voices[k].float().numpy() for k in sorted(voices)})
    Acoustic(w, half).flow(out, table)
    Acoustic(w, half).encoder(out, table)
    Acoustic(w, half).bridge(out)
    for p, depth in (("base_lm", 14), ("residual_lm", 4)):
        for start in range(0, depth, 4):
            Acoustic(w, half).cached(out, p, start, depth, CAPACITY)
    vocoder(model, out, half)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

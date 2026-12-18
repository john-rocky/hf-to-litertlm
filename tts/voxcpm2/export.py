"""Export a full VoxCPM2 checkpoint as single-step LiteRT graphs."""

import argparse
import json
import math
import shutil
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

if __package__:
    from .graph import Graph
    from .vae import export_vae
else:
    from graph import Graph
    from vae import export_vae

CAPACITY = 256
STEPS = 10
SEED = 42


def rotary(cfg):
    t = torch.arange(CAPACITY, dtype=torch.float32)
    factors = torch.tensor(cfg["rope_scaling"]["short_factor"])
    inv = 1 / (cfg["rope_theta"] ** (torch.arange(0, 128, 2).float() / 128))
    angles = torch.outer(t, 1 / factors) * inv
    return torch.stack([angles.cos(), angles.sin()], dim=1).numpy()


class Transformer(Graph):
    def __init__(self, weights, bits=None):
        super().__init__()
        self.weights = weights
        self.bits = bits

    def array(self, name):
        return self.weights[name].float().numpy()

    def fc(self, x, key):
        bias = self.array(key + ".bias") if key + ".bias" in self.weights else None
        return self.linear(x, self.array(key + ".weight"), bias, self.bits)

    def norm(self, x, key):
        mean = self.reduce("MEAN", self.mul(x, x), [-1])
        scale = self.unary("RSQRT", self.add(mean, self.constant([1e-5])))
        return self.mul(self.mul(x, scale), self.constant(self.array(key + ".weight")))

    def rotate(self, x, rope):
        if rope is None:
            return x
        cos, sin = rope
        a, b = self.cut(x, -1, 0, 64), self.cut(x, -1, 64, 64)
        return self.cat(
            -1,
            self.binary("SUB", self.mul(a, cos), self.mul(b, sin)),
            self.add(self.mul(b, cos), self.mul(a, sin)),
        )

    def attention(self, x, p, rope, history):
        # VieNeu layout: multiply eight query heads by each KV head without
        # expanding K/V. Local modules have full, bidirectional attention.
        batch, n, _ = self.shape(x)

        def project(name, heads):
            h = self.fc(x, p + name + "_proj")
            h = self.reshape(h, batch, n, heads, 128)
            if name != "v":
                h = self.rotate(h, rope)
            return self.transpose(h, 0, 2, 1, 3)

        q, k, v = project("q", 16), project("k", 2), project("v", 2)
        q = self.reshape(q, batch * 2, 8 * n, 128)
        k, v = self.reshape(k, batch * 2, n, 128), self.reshape(v, batch * 2, n, 128)
        if history:
            cache, mask, offset, rows = history
            rows.extend([k, v])
            k = self.cat(1, self.cut(cache, 0, offset, 2), k)
            v = self.cat(1, self.cut(cache, 0, offset + 2, 2), v)
        context = self.attend(q, k, v, mask if history else None)
        h = self.transpose(self.reshape(context, batch, 16, n, 128), 0, 2, 1, 3)
        return self.fc(self.reshape(h, batch, n, 2048), p + "o_proj")

    def attend(self, q, k, v, mask):
        q = self.mul(q, self.constant([128**-0.5]))
        scores = self.op(
            "BATCH_MATMUL", [q, k], self.shape(q)[:-1] + [self.shape(k)[1]], "BatchMatMul", adjY=True
        )
        if mask is not None:
            scores = self.add(scores, mask)
        probs = self.op("SOFTMAX", [scores], self.shape(scores), "Softmax", beta=1.0)
        return self.op("BATCH_MATMUL", [probs, v], self.shape(q), "BatchMatMul")

    def rounded(self, x):
        """VoxCPM2 keeps float32 activations. Caramel rounds at these boundaries."""
        return x

    def layer(self, x, p, rope, history=None):
        h = self.norm(x, p + "input_layernorm")
        x = self.rounded(self.add(x, self.attention(h, p + "self_attn.", rope, history)))
        h = self.norm(x, p + "post_attention_layernorm")
        gate = self.silu(self.fc(h, p + "mlp.gate_proj"))
        product = self.rounded(self.mul(gate, self.fc(h, p + "mlp.up_proj")))
        return self.rounded(self.add(x, self.fc(product, p + "mlp.down_proj")))

    def cached(self, out, p, start, depth, capacity=CAPACITY):
        count = min(4, depth - start)
        x = self.input("row", 1, 1, 2048)
        cache = self.input("cache", 4 * count, capacity - 1, 128)
        mask = self.input("mask", 1, 1, capacity)
        rope = None
        if p == "base_lm":
            rope = self.input("cos", 64), self.input("sin", 64)
        rows = []
        for i in range(count):
            x = self.layer(x, f"{p}.layers.{start + i}.", rope, (cache, mask, 4 * i, rows))
        if start + count == depth:
            x = self.norm(x, p + ".norm")
            if p == "residual_lm":
                self.bits = None
                x = self.fc(x, "res_to_dit_proj")
        self.write(out / f"{p}_{start}.tflite", hidden=x, kv=self.cat(0, *rows))

    def bridge(self, out):
        x = self.input("hidden", 1, 1, 2048)
        row = self.input("row", 1, 1, 2048)
        audio = self.input("audio", 1)
        code = self.rounded(self.unary("TANH", self.fc(x, "fsq_layer.in_proj")))
        code = self.unary("ROUND", self.rounded(self.mul(code, self.constant([9]))))
        fsq = self.fc(self.rounded(self.binary("DIV", code, self.constant([9]))), "fsq_layer.out_proj")
        text = self.binary("SUB", self.constant([1]), audio)
        h = self.add(self.mul(x, text), self.mul(fsq, audio))
        residual = self.fc(self.cat(-1, h, self.mul(row, audio)), "fusion_concat_proj")
        stop = self.fc(self.silu(self.fc(h, "stop_proj")), "stop_head")
        self.write(out / "bridge.tflite", residual=residual, stop=stop, left=self.fc(h, "lm_to_dit_proj"))

    def local(self, x, p, table):
        n = self.shape(x)[1]
        rope = tuple(self.constant(table[:n, i].reshape(1, n, 1, 64)) for i in range(2))
        for i in range(12):
            x = self.layer(x, f"{p}.layers.{i}.", rope)
        return self.norm(x, p + ".norm")

    def encoder(self, out, table):
        x = self.fc(self.input("frame", 1, 4, 64), "feat_encoder.in_proj")
        special = self.constant(self.array("feat_encoder.special_token").reshape(1, 1, 1024))
        h = self.local(self.cat(1, special, x), "feat_encoder.encoder", table)
        self.write(out / "encoder.tflite", row=self.fc(self.cut(h, 1, 0, 1), "enc_to_lm_proj"))

    def diffusion(self, out, table):
        p = "feat_decoder.estimator."
        x = self.input("x", 1, 4, 64)
        cond = self.input("cond", 1, 4, 64)
        mu = self.input("mu", 1, 2, 1024)
        time = self.input("time", 1, 1, 1024)
        dt = self.input("dt", 1)
        # CFG-Zero*: conditional and zero-mean branches share prefix and noise.
        tail = self.cat(1, time, self.fc(cond, p + "cond_proj"), self.fc(x, p + "in_proj"))
        prefix = self.cat(0, mu, self.constant(np.zeros((1, 2, 1024))))
        h = self.local(self.cat(1, prefix, self.cat(0, tail, tail)), p + "decoder", table)
        v = self.fc(self.cut(h, 1, 7, 4), p + "out_proj")
        pos, neg = self.cut(v, 0, 0, 1), self.cut(v, 0, 1, 1)

        def dot(a, b):
            return self.reduce("SUM", self.mul(a, b), [1, 2])

        scale = self.binary("DIV", dot(pos, neg), self.add(dot(neg, neg), self.constant([1e-8])))
        base = self.mul(neg, scale)
        velocity = self.add(base, self.mul(self.constant([2]), self.binary("SUB", pos, base)))
        self.write(out / "diffusion.tflite", next_x=self.binary("SUB", x, self.mul(dt, velocity)))


def schedule(w):
    # Constant-fold both timestep MLPs at the nine nonzero evaluations.
    def embedding(t, key):
        def linear(x, layer):
            p = f"feat_decoder.estimator.{key}.linear_{layer}"
            return torch.nn.functional.linear(x, w[p + ".weight"].float(), w[p + ".bias"].float())

        freq = torch.exp(torch.arange(512).float() * (-math.log(10000) / 511))
        theta = 1000 * t * freq
        a = linear(torch.cat((theta.sin(), theta.cos())).repeat(2, 1), 1)
        return linear(torch.nn.functional.silu(a), 2)[0]

    ts = torch.linspace(1, 0, STEPS + 1)
    ts = ts + (torch.cos(torch.pi / 2 * ts) - 1 + ts)
    t = ts[0]
    delta = embedding(0, "delta_time_mlp")
    for i in range(STEPS):
        dt = t - ts[i + 1]
        if i:
            yield torch.cat([dt[None], embedding(t, "time_mlp") + delta])
        t = t - dt


def export(model, out, recipe, license="apache-2.0"):
    cfg = json.loads((model / "config.json").read_text())
    if cfg["architecture"] != "voxcpm2":
        raise ValueError("expected VoxCPM2")
    out.mkdir(parents=True, exist_ok=True)
    w = load_file(model / "model.safetensors")
    bits = {"float32": None, "int8": 8, "int4": 4}[recipe]
    table = rotary(cfg["lm_config"])
    table.tofile(out / "rope.bin")
    torch.stack(list(schedule(w))).numpy().tofile(out / "schedule.bin")
    gen = torch.Generator().manual_seed(SEED)
    torch.stack([torch.randn(1, 64, 4, generator=gen)[0].T for _ in range(CAPACITY)]).numpy().tofile(
        out / "noise.bin"
    )
    embedding = w["base_lm.embed_tokens.weight"]
    if embedding.dtype == torch.float32:
        embedding.numpy().tofile(out / "embedding.f32")
    else:
        embedding.view(torch.uint16).numpy().tofile(out / "embedding.bf16")
    Transformer(w).bridge(out)
    Transformer(w).encoder(out, table)
    Transformer(w).diffusion(out, table)
    for p, depth in (("base_lm", 28), ("residual_lm", 8)):
        for start in range(0, depth, 4):
            Transformer(w, bits).cached(out, p, start, depth)

    state_size = export_vae(model, out)
    for name in ("tokenizer.json", "README.md"):
        shutil.copyfile(model / name, out / name)
    if license.startswith("LICENSE"):
        shutil.copyfile(model / license, out / "LICENSE")
    elif license == "apache-2.0":
        dist = metadata.distribution("voxcpm")
        license_file = next(f for f in dist.files if f.name == "LICENSE")
        shutil.copyfile(license_file.locate(), out / "LICENSE")
    else:
        # Preserve the MIT declaration and attribution in the original card.
        shutil.copyfile(model / "README.md", out / "LICENSE")
    shutil.copyfile(Path(__file__).with_name("speak.py"), out / "speak.py")
    (out / "NOTICE.txt").write_text(
        "VoxCPM2. See README.md and LICENSE for terms. Modified for LiteRT inference, "
        f"{recipe} LM weights. Label generated speech as AI-generated.\n"
    )
    (out / "voxcpm2.json").write_text(
        json.dumps(
            {
                "recipe": recipe,
                "capacity": CAPACITY,
                "state_size": state_size,
                "seed": SEED,
                "steps": STEPS,
                "sample_rate": 48000,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--recipe", choices=["float32", "int8", "int4"], default="float32")
    parser.add_argument("--license", choices=["LICENSE", "LICENSE.md", "LICENSE.txt", "apache-2.0", "mit"],
                        default="apache-2.0")
    export(**vars(parser.parse_args()))

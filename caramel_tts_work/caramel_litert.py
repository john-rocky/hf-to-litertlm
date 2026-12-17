"""Caramel-2 single-take synthesis from the LiteRT folder, offline.

Adapted from Cloudy's Caramel-2 inference code (Apache-2.0, see LICENSE
and NOTICE). Uses a NumPy sampler, LiteRT graphs and direct PCM output.
"""

import argparse
import math
from pathlib import Path
import re
from statistics import NormalDist
import wave

import numpy as np

VOICES = ("caramel-2-female", "caramel-2-male")
STEPS = 4
PAUSES = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}


def tokenize(tokenizer, text):
    text = " ".join(text.split())
    if not text:
        raise ValueError("empty prompt")
    ids = [1]
    for chunk in re.split("(" + "|".join(PAUSES) + ")", text):
        if chunk in PAUSES:
            ids.append(PAUSES[chunk])
        elif chunk.strip():
            ids.extend(tokenizer.encode(chunk.strip(), add_special_tokens=False).ids)
    return ids + [101]


def bf(x):
    """Round to nearest even at a bfloat16 boundary."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(32767) + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def threefry(key, count):
    """Threefry2x32 on the two halves of an even-length uint32 stream."""
    a, b = np.split(np.arange(count, dtype=np.uint32), 2)
    k = [int(key[0]), int(key[1]), int(key[0]) ^ int(key[1]) ^ 0x1BD11BDA]
    a += k[0]
    b += k[1]
    for i in range(5):
        for r in ((13, 15, 26, 6), (17, 29, 16, 24))[i % 2]:
            a += b
            b = ((b << r) | (b >> (32 - r))) ^ a
        a += k[(i + 1) % 3]
        b += (k[(i + 2) % 3] + i + 1) & 0xffffffff
    return np.concatenate([a, b])


def initial_noise(seed, cap):
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    key = threefry((seed >> 32, seed & 0xffffffff), 4)[2:]
    u = threefry(key, cap * 256).astype(np.float32) * (2.0 ** -32)
    upper = np.nextafter(np.float32(1), np.float32(0))
    signed = 2 * np.minimum(u, upper) - upper
    # MLX rounds erfinv and sqrt(2) separately. Recover the former
    # through the standard normal quantile, then round before scaling.
    quantile = NormalDist().inv_cdf
    z = np.array([quantile(p) for p in (signed.astype(float) + 1) / 2])
    return bf(bf(z / math.sqrt(2)) * bf(math.sqrt(2))).reshape(cap, 1, 4, 64)


def schedule():
    t = np.linspace(1, 0, STEPS + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2 * t) - 1 + t)
    freq = np.exp(np.arange(512, dtype=np.float32) * (-math.log(10000.) / 511))
    # cosine125_180 skips the first interval (zero guidance).
    for i in range(1, STEPS):
        theta = (1000 * float(t[i])) * freq
        time = bf(np.concatenate([np.sin(theta), np.cos(theta)])).reshape(1, 1, -1)
        weight = 1.25 + .55 * (1 - math.cos(math.pi * (i - 1) / (STEPS - 2))) / 2
        yield time, np.float32(weight), bf(t[i] - t[i + 1])


def step(x, velocity, weight, dt):
    pos, neg = np.split(velocity, 2)

    def dot(a, b):
        return np.cumsum(a * b)[-1]

    scale = bf(dot(pos, neg) / (dot(neg, neg) + 1e-8))
    base = bf(neg * scale)
    guided = bf(base + bf(weight * bf(pos - base)))
    return bf(x - bf(dt * guided))


class Graph:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.vm = Interpreter(model_path=str(path), num_threads=4)
        self.vm.allocate_tensors()
        self.inputs = {p["name"]: p["index"] for p in self.vm.get_input_details()}
        self.outputs = {p["name"]: p["index"] for p in self.vm.get_output_details()}

    def zeros(self, name):
        return np.zeros(next(p["shape"] for p in self.vm.get_input_details() if p["name"] == name), np.float32)

    def __call__(self, **values):
        if self.inputs.keys() != values.keys():
            raise ValueError(f"expected {list(self.inputs)}")
        for name, x in values.items():
            self.vm.set_tensor(self.inputs[name], x)
        self.vm.invoke()
        return {name: self.vm.get_tensor(i) for name, i in self.outputs.items()}


class Runner:
    def __init__(self, root):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.embed = np.memmap(root / "embedding.bf16", mode="r", dtype="<u2").reshape(-1, 2048)
        self.rope = np.load(root / "rope.npy")
        self.voices = np.load(root / "voices.npz")

        def graph(name):
            return Graph(root / (name + ".tflite"))

        self.base = [graph(f"base_lm_{i}") for i in range(0, 14, 4)]
        self.residual = graph("residual_lm_0")
        self.bridge, self.flow, self.encoder, self.vae = map(graph, ("bridge", "flow", "encoder", "vae"))

    def reset(self, voice):
        self.cache = np.zeros((18, 4, len(self.rope) - 1, 128), np.float32)
        for name, start in (("b", 0), ("r", 14)):
            k, v = (self.voices[f"{voice}.{name}{key}"] for key in "kv")
            self.pos = k.shape[3]
            self.cache[start:start+len(k), :, :self.pos] = np.concatenate([k[:, 0], v[:, 0]], axis=1)
        self.mask = np.full((1, 1, len(self.rope)), -1e9, np.float32)
        self.mask[..., :self.pos] = self.mask[..., -1] = 0

    def language(self, row, audio):
        def run(graph, row, start, end, **rope):
            cache = self.cache[start:end].reshape(-1, len(self.rope) - 1, 128)
            out = graph(row=row, cache=cache, mask=self.mask, **rope)
            cache[:, self.pos] = out["kv"][:, 0]
            return out["hidden"]

        cos, sin = self.rope[self.pos]
        hidden = row
        for i, graph in enumerate(self.base):
            hidden = run(graph, hidden, i * 4, min(14, i * 4 + 4), cos=cos, sin=sin)
        h = self.bridge(hidden=hidden, row=row, audio=np.array([audio], np.float32))
        right = run(self.residual, h["residual"], 14, 18)
        self.mask[..., self.pos] = 0
        self.pos += 1
        return np.concatenate([h["left"], right], axis=1), h["stop"].argmax() == 1

    def generate(self, text, voice, seed, check=None):
        self.reset(voice)
        ids = tokenize(self.tokenizer, text)
        cap = min(4096, 6 * (len(ids) - 1) + 10)
        if self.pos + len(ids) + cap > len(self.rope):
            raise ValueError("prompt too long for the 512-position cache")
        for token in ids:
            row = (self.embed[token].astype(np.uint32) << 16).view(np.float32)
            mu, stop = self.language(row.reshape(1, 1, -1), False)
        cond = np.zeros((1, 4, 64), np.float32)
        frames = []
        times = list(schedule())
        for i, x in enumerate(initial_noise(seed, cap)):
            for time, weight, dt in times:
                inputs = dict(x=x, cond=cond, mu=mu, time=time)
                v = self.flow(**inputs)["velocity"]
                if check is not None:
                    np.savez(check / "flow.input.npz", **inputs)
                    np.save(check / "flow.reference.npy", v)
                    check = None
                x = step(x, v, weight, dt)
            frames.append(x)
            if i > 2 and stop:
                break
            cond = x
            mu, stop = self.language(self.encoder(frame=x)["row"], True)
        return np.concatenate(frames)

    def decode(self, frames):
        state = self.vae.zeros("state")
        chunks = []
        for frame in frames:
            result = self.vae(frame=frame[None], state=state)
            chunks.append(result["pcm"])
            state = result["next_state"]
        return np.concatenate(chunks)


def write_wav(path, pcm):
    if not np.isfinite(pcm).all():
        raise ValueError("nonfinite audio")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes(np.rint(pcm.clip(-1, 1) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", choices=VOICES, default=VOICES[0])
    parser.add_argument("--seed", type=int, default=697)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runner = Runner(Path(__file__).resolve().parent)
    write_wav(args.out, runner.decode(runner.generate(args.text, args.voice, args.seed)))

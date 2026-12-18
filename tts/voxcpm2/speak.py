"""Synthesize default-voice VoxCPM2 speech offline, writing a 48 kHz WAV."""

import argparse
import json
from pathlib import Path

import numpy as np


class Graph:
    def __init__(self, path, threads):
        from ai_edge_litert.interpreter import Interpreter

        self.vm = Interpreter(model_path=str(path), num_threads=threads)
        self.vm.allocate_tensors()
        self.inputs = {p["name"]: p["index"] for p in self.vm.get_input_details()}
        self.outputs = {p["name"]: p["index"] for p in self.vm.get_output_details()}

    def __call__(self, **inputs):
        if inputs.keys() != self.inputs.keys():
            raise ValueError(f"Expected {list(self.inputs)}, got {list(inputs)}")
        for name, value in inputs.items():
            self.vm.set_tensor(self.inputs[name], value)
        self.vm.invoke()
        return {name: self.vm.get_tensor(i) for name, i in self.outputs.items()}


def tokenize(tokenizer, text):
    if not text.strip():
        raise ValueError("empty prompt")
    ids = []
    for token in tokenizer.encode(text, add_special_tokens=False).tokens:
        clean = token.replace("▁", "")
        if (
            len(clean) > 1
            and all("\u4e00" <= c <= "\u9fff" for c in clean)
            and tokenizer.token_to_id(clean) is not None
        ):
            ids.extend(tokenizer.token_to_id(c) or 0 for c in clean)
        else:
            ids.append(tokenizer.token_to_id(token))
    return ids + [101]


class History:
    """Cache excludes the current row, which always occupies the last score."""

    def __init__(self, capacity):
        self.cache = np.zeros((9, 16, capacity - 1, 128), np.float32)
        self.mask = np.full((1, 1, capacity), -1e4, np.float32)
        self.mask[..., -1] = 0
        self.pos = 0

    def advance(self):
        if self.pos >= self.mask.size:
            raise ValueError("cache exhausted")
        self.mask[..., self.pos] = 0
        self.pos += 1

    def apply(self, graphs, row, start, **rope):
        for j, graph in enumerate(graphs, start):
            out = graph(row=row, cache=self.cache[j], mask=self.mask, **rope)
            if self.pos < self.cache.shape[2]:
                self.cache[j, :, self.pos] = out["kv"][:, 0]
            row = out["hidden"]
        return row


class Runner:
    def __init__(self, root, threads=4):
        from tokenizers import Tokenizer

        self.cfg = json.loads((root / "voxcpm2.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.capacity = self.cfg["capacity"]
        f32 = (root / "embedding.f32").is_file()
        path = root / ("embedding.f32" if f32 else "embedding.bf16")
        self.embed = np.memmap(path, mode="r", dtype="<f4" if f32 else "<u2").reshape(-1, 2048)
        self.rope = np.fromfile(root / "rope.bin", "<f4").reshape(self.capacity, 2, 64)
        self.noise = np.fromfile(root / "noise.bin", "<f4").reshape(self.capacity, 1, 4, 64)
        self.schedule = np.fromfile(root / "schedule.bin", "<f4").reshape(self.cfg["steps"] - 1, 1025)

        def graph(name):
            return Graph(root / (name + ".tflite"), threads)

        self.base = [graph(f"base_lm_{i}") for i in range(0, 28, 4)]
        self.residual = [graph(f"residual_lm_{i}") for i in (0, 4)]
        self.bridge, self.encoder, self.diffusion, self.vae = map(
            graph, ("bridge", "encoder", "diffusion", "vae")
        )

    def language(self, history, row, audio):
        cos, sin = self.rope[history.pos]
        hidden = history.apply(self.base, row, 0, cos=cos, sin=sin)
        h = self.bridge(hidden=hidden, row=row, audio=np.array([audio], np.float32))
        right = history.apply(self.residual, h["residual"], 7)
        history.advance()
        return np.concatenate((h["left"], right), axis=1), h["stop"].argmax() == 1

    def diffuse(self, mu, cond, i):
        x = self.noise[i]
        steps = [x[0]]
        for row in self.schedule:
            x = self.diffusion(x=x, cond=cond, mu=mu, time=row[1:].reshape(1, 1, -1), dt=row[:1])["next_x"]
            steps.append(x[0])
        return np.stack(steps)

    def decode(self, frames):
        state = np.zeros(self.cfg["state_size"], np.float32)
        for frame in frames:
            out = self.vae(frame=frame[None], state=state)
            state = out["next_state"]
            yield out["pcm"]

    def generate(self, ids, force=None):
        if len(ids) + 3 > self.capacity:
            raise ValueError("prompt too long for the exported cache")
        history = History(self.capacity)
        for token in ids:
            row = self.embed[token]
            if row.dtype == np.uint16:
                row = (row.astype(np.uint32) << 16).view(np.float32)
            mu, stop = self.language(history, row.reshape(1, 1, -1), False)
        cond = np.zeros((1, 4, 64), np.float32)
        limit = len(force) if force is not None else 6 * (len(ids) - 1) + 10
        for i in range(limit):
            steps = self.diffuse(mu, cond, i)
            yield steps, mu.reshape(-1)
            if force is None and i > 2 and stop:
                return
            if i + 1 == limit:
                if force is not None:
                    return
                raise ValueError("no stop before the upstream duration limit")
            if history.pos >= self.capacity:
                raise ValueError("speech exceeds the exported cache")
            cond = steps[-1:] if force is None else force[i : i + 1]
            row = self.encoder(frame=cond)["row"]
            mu, stop = self.language(history, row, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("text")
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    import soundfile as sf

    runner = Runner(a.kit, a.threads)
    ids = tokenize(runner.tokenizer, a.text)
    frames = (steps[-1] for steps, _ in runner.generate(ids))
    pcm = np.concatenate(list(runner.decode(frames)))
    sf.write(a.output, pcm, 48000, subtype="FLOAT")

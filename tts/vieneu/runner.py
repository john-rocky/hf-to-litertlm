"""Speak one Vietnamese text chunk with the VieNeu LiteRT kit."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


class Graph:
    def __init__(self, path, threads=2):
        from ai_edge_litert.interpreter import Interpreter

        self.vm = Interpreter(model_path=str(path), num_threads=threads)
        self.vm.allocate_tensors()
        (signature,) = self.vm._get_full_signature_list().values()
        self.inputs = [signature["inputs"][f"args_{i}"] for i in range(len(signature["inputs"]))]
        self.outputs = [signature["outputs"][f"output_{i}"] for i in range(len(signature["outputs"]))]
        self.shapes = [tuple(self.vm.tensor(i)().shape) for i in self.inputs]

    def __call__(self, *values):
        for index, value in zip(self.inputs, values, strict=True):
            self.vm.set_tensor(index, value)
        self.vm.invoke()
        return tuple(self.vm.get_tensor(i) for i in self.outputs)


def prompt_rows(ids, refs, cfg):
    n = cfg["n_vq"]
    text = [
        cfg["default_style_token_id"],
        cfg["text_prompt_start_token_id"],
        *ids,
        cfg["text_prompt_end_token_id"],
    ]
    rows = np.full((len(text) + len(refs), n + 1), cfg["audio_pad_token_id"], dtype=np.int32)
    rows[: len(text), 0] = text
    rows[len(text) :, 0] = cfg["audio_ref_slot_token_id"]
    rows[len(text) :, 1:] = refs
    return rows


def frontend(text, tokenizer, refs, cfg):
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions
    from vieneu_utils.core_utils import max_expected_frames

    phones = phonemize_text_with_emotions(text)
    ids = tokenizer.encode(phones, add_special_tokens=False).ids
    return phones, prompt_rows(ids, refs, cfg), min(300, max_expected_frames(phones))


class State:
    def __init__(self, graph):
        self.graph = graph
        self.cache = np.zeros(graph.shapes[1], np.float32)
        self.mask = np.full(graph.shapes[2], -10000, np.float32)
        self.mask[..., -1] = 0
        self.pos = 0

    def step(self, row, *extra):
        if self.pos >= self.mask.shape[-1]:
            raise ValueError("prompt and generated frames exceed the backbone cache")
        hidden, kv = self.graph(row.reshape(1, -1), self.cache, self.mask, *extra)
        if self.pos < self.cache.shape[1]:
            self.cache[:, self.pos, :] = kv
            self.mask[..., self.pos] = 0
        self.pos += 1
        return hidden


class Runner:
    def __init__(self, root, precision="fp32"):
        from tokenizers import Tokenizer

        sdk = root / "frontend/vieneu-3.7.1-py3-none-any.whl"
        if sdk.is_file():
            sys.path.insert(0, str(sdk.resolve()))
        self.cfg = json.loads((root / "vieneu.json").read_text())
        self.tokens = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.refs = np.load(root / "voices/preset.npy")
        self.text, self.audio, self.slots = [
            np.load(root / "tables" / f"{name}.npy", mmap_mode="r") for name in ("text", "audio", "slots")
        ]
        self.bb = Graph(
            root / "talker" / {"int8": "model_quantized.tflite", "fp32": "model.tflite"}[precision]
        )
        self.pred = Graph(root / "mtp.tflite")
        self.stages = [Graph(root / s["file"]) for s in self.cfg["codec"]["stages"]]
        dim = self.cfg["head_dim"]
        angles = np.arange(self.cfg["cache"], dtype=np.float32)[:, None] * (
            1 / (self.cfg["rope_theta"] ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        )
        self.cos, self.sin = np.cos(angles), np.sin(angles)

    def embed(self, token, codes):
        x = self.text[token].copy()
        for ch, code in enumerate(codes):
            if code != self.cfg["audio_pad_token_id"]:
                x += self.audio[ch, code]
        return x

    def generate(self, prompt, cap, force=None):
        backbone = State(self.bb)

        def step(x):
            pos = backbone.pos
            return backbone.step(x, self.cos[pos : pos + 1], self.sin[pos : pos + 1])

        if len(prompt) > self.cfg["cache"]:
            raise ValueError("prompt exceeds backbone cache")
        for row in prompt:
            hidden = step(self.embed(row[0], row[1:]))
        start = self.cfg["speech_generation_start_token_id"]
        history, predicted = [], []
        limit = min(cap, self.cfg["cache"] - len(prompt) + 1)
        for t in range(limit):
            pred = State(self.pred)
            control = pred.step(hidden + self.slots[0])
            x = self.text[start]
            frame = []
            for ch, table in enumerate(self.audio):
                local = pred.step(x + self.slots[ch + 1])
                logits = table @ local[0]
                seen = list({int(row[ch]) for row in history[-64:]})
                vals = logits[seen]
                logits[seen] = np.where(vals < 0, vals * 1.2, vals / 1.2)
                code = int(logits.argmax())
                frame.append(code)
                x = table[code]
            predicted.append(frame)
            if (
                force is None
                and (self.text @ control[0]).argmax() == self.cfg["speech_generation_end_token_id"]
            ):
                break
            fed = frame if force is None else force[t]
            history.append(fed)
            if t + 1 == limit or (force is not None and t + 1 == len(force)):
                break
            hidden = step(self.embed(start, fed))
        return np.array(predicted, np.int32)

    def decode(self, codes):
        spec = self.cfg["codec"]
        chunk = spec["chunk"]
        if not len(codes):
            return np.empty(0, np.float32)
        padded = np.pad(codes.astype(np.int32), ((0, (-len(codes)) % chunk), (0, 0)))
        caches = [np.zeros(g.shapes[1], np.float32) for g in self.stages]
        wav = []
        for block, x in enumerate(padded.reshape(-1, chunk, codes.shape[1])):
            for i, (s, g, cache) in enumerate(zip(spec["stages"], self.stages, caches)):
                n, past = s["chunk"], s["context"] - 1
                pos = block * n + np.arange(n)
                keys = np.arange(pos[0] - past, pos[-1] + 1)
                delta = pos[:, None] - keys
                mask = np.where((keys >= 0) & (delta >= 0) & (delta <= past), 0, -10000).astype(np.float32)[
                    None
                ]
                dim = cache.shape[-1]
                freq = np.exp(np.arange(0, dim, 2, dtype=np.float32) * (-np.log(s["period"]) / dim)).astype(
                    np.float32
                )
                angle = pos.astype(np.float32)[:, None] * freq
                x, kv = g(x, cache, mask, np.cos(angle)[None], np.sin(angle)[None])
                caches[i] = np.concatenate((cache, kv), axis=1)[:, -past:, :].copy()
            wav.append(x)
        return np.concatenate(wav)[: len(codes) * spec["samples_per_frame"]]

    def speak(self, text):
        _, rows, cap = frontend(text, self.tokens, self.refs, self.cfg)
        codes = self.generate(rows, cap)
        return codes, self.decode(codes)


def main():
    from scipy.io import wavfile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("text")
    p.add_argument("--precision", choices=("fp32", "int8"), default="int8")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _, wav = Runner(args.model, args.precision).speak(args.text)
    wavfile.write(args.out, 48000, wav)


if __name__ == "__main__":
    main()

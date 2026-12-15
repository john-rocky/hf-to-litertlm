"""Synthesize mono 24 kHz PCM with the three Phonon LiteRT signatures."""

import argparse
import math
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from tokenizers import Tokenizer

RATE = 24000
INV_FREQ = 1 / (10000 ** (np.arange(0, 64, 2, dtype=np.float32) / 64))


def rotary(offset, count):
    angles = np.arange(offset, offset + count, dtype=np.float32)[:, None] * INV_FREQ
    angles = np.tile(angles, (1, 2))
    return np.cos(angles), np.sin(angles)


def codec_mask(offset):
    # Last 250 time steps right-aligned, then the 16 current subframes.
    queries = offset + np.arange(16)[:, None]
    keys = offset + np.arange(-250, 16)
    visible = (keys >= 0) & (keys <= queries) & (queries - keys <= 250)
    return np.where(visible, np.float32(0), np.float32(-30000))


class Phonon:
    def __init__(self, folder, threads=2):
        def load(name):
            interpreter = Interpreter(model_path=str(folder / (name + ".tflite")), num_threads=threads)
            return interpreter.get_signature_runner()

        self.backbone = load("backbone")
        self.flow = load("flow")
        self.mimi = load("mimi")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokens = np.fromfile(folder / "tokens.f32", "<f4").reshape(4001, 512)
        self.bos = np.fromfile(folder / "bos.f32", "<f4").reshape(512)
        voice = np.fromfile(folder / "voice.f32", "<f4").reshape(125, 512)
        self.prefix = np.zeros(self.backbone.get_input_details()["kv"]["shape"], np.float32)
        self.prefix_len = len(voice)
        for i, row in enumerate(voice):
            self._lm(row, i, self.prefix)

    def _lm(self, embedding, pos, kv):
        capacity = kv.shape[2]
        if pos >= capacity:
            raise ValueError(f"Phonon context exhausted at {capacity} positions; split the text.")
        mask = np.zeros((1, capacity + 1), np.float32)
        mask[:, pos:capacity] = -30000
        cos, sin = rotary(pos, 1)
        result = self.backbone(embedding=embedding.reshape(1, 512), kv=kv, cos=cos, sin=sin, mask=mask)
        kv[:, :, pos : pos + 1] = result["delta"]
        return result

    def latents(self, text, seed=42, noise=None):
        """Generate denormalized Mimi latents, optionally with shared N(0,1) draws."""
        text = text.strip()
        if not text or "\x00" in text or "<|audio_" in text:
            raise ValueError("Expected nonempty plain text without audio placeholders.")
        ids = self.tokenizer.encode(text).ids
        words = self.tokenizer.decode(ids).split()
        tail = 3 if len(words) <= 4 else 1
        budget = math.ceil((len(ids) / 3 + 2) * 12.5)
        kv = self.prefix.copy()
        pos = self.prefix_len
        if pos + len(ids) + budget > kv.shape[2]:
            raise ValueError("Text exceeds the exported context budget; split it into shorter sentences.")
        for token in ids:
            self._lm(self.tokens[token], pos, kv)
            pos += 1

        rng = np.random.default_rng(seed)
        embedding = self.bos
        stop = budget - 1
        for frame in range(budget):
            lm = self._lm(embedding, pos + frame, kv)
            normal = rng.standard_normal((1, 32), dtype=np.float32) if noise is None else noise[frame]
            sampled = self.flow(condition=lm["condition"], noise=normal * np.float32(math.sqrt(0.3)))
            embedding = sampled["embedding"]
            yield sampled["latent"]
            if lm["eos"].item() > 4:
                stop = min(stop, frame + tail)
            if frame >= stop:
                break

    def decode(self, latents):
        """Decode a fresh sequence, preserving the causal state across its frames."""
        details = self.mimi.get_input_details()
        codec_kv = np.zeros(details["kv"]["shape"], np.float32)
        state = np.zeros(details["state"]["shape"], np.float32)
        for frame, latent in enumerate(latents):
            offset = frame * 16
            cos, sin = rotary(offset, 16)
            result = self.mimi(
                latent=latent.reshape(1, 32),
                state=state,
                kv=codec_kv,
                cos=cos,
                sin=sin,
                mask=codec_mask(offset),
            )
            state = result["next_state"]
            codec_kv = np.concatenate([codec_kv[:, :, 16:], result["delta"]], axis=2)
            yield result["pcm"]

    def stream(self, text, seed=42, noise=None):
        """Yield successive 1,920-sample float32 PCM blocks."""
        return self.decode(self.latents(text, seed, noise))


def main():
    import wave

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("text")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=Path, help="reference noise.npy with shared standard normal draws")
    args = parser.parse_args()
    runner = Phonon(args.folder, args.threads)
    with wave.open(str(args.wav), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        noise = np.load(args.noise) if args.noise else None
        for block in runner.stream(args.text, args.seed, noise=noise):
            wav.writeframes(np.clip(np.rint(block * 32768), -32768, 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()

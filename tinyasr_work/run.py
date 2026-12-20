"""TinyASR full-context inference with NumPy and ai-edge-litert. GPL-3.0-or-later."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np

WINDOW = 2151
LANGS = ("en", "es", "it", "pt")
PARTS = ("encoder", "decoder", "joiner")
VARIANTS = ("fp32", "fp16")
VOCAB = 4128


def length(n):
    if type(n) is not int or not 16 <= n <= WINDOW:
        raise ValueError(f"expected 16..{WINDOW} fbank frames, got {n}")
    return ((n - 7) // 2 + 1) // 2


def waveform(raw):
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE" or len(raw) != int.from_bytes(raw[4:8], "little") + 8:
        raise ValueError("invalid WAV size or header")
    chunks = {}
    pos = 12
    while pos < len(raw):
        name, size = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        if pos + size > len(raw) or name in chunks:
            raise ValueError("duplicate or truncated WAV chunk")
        chunks[name] = raw[pos : pos + size]
        pos += size + (size % 2)
    fmt = struct.unpack_from("<HHIIHH", chunks[b"fmt "])
    if fmt != (3, 1, 16000, 64000, 4, 32):
        raise ValueError("expected 16 kHz mono IEEE float32 WAV")
    audio = np.frombuffer(chunks[b"data"], "<f4")
    length((len(audio) + 80) // 160)
    if not np.isfinite(audio).all():
        raise ValueError("nonfinite samples")
    return audio


def spectrum(w):
    """Vectorized port of fbank.rs fft_half and real spectrum reconstruction."""
    tw = -2 * np.pi * np.arange(256) / 512
    co, si = np.cos(tw).astype("f"), np.sin(tw).astype("f")
    bitrev = [int(f"{i:08b}"[::-1], 2) for i in range(256)]
    w = np.pad(w, ((0, 0), (0, 112)))
    re, im = (np.ascontiguousarray(w[:, j::2][:, bitrev]) for j in (0, 1))
    for power in range(1, 9):
        size = 2**power
        r, i = (a.reshape(len(w), -1, size) for a in (re, im))
        c, s = co[:: 512 // size], si[:: 512 // size]
        a, b = np.split(r, 2, axis=2)
        u, v = np.split(i, 2, axis=2)
        xr, xi = b * c - v * s, b * s + v * c
        b[:], v[:] = a - xr, u - xi
        a += xr
        u += xi
    power = np.empty_like(re)
    power[:, 0] = (re[:, 0] + im[:, 0]) ** 2
    power[:, 128] = re[:, 128] ** 2 + im[:, 128] ** 2
    r, i, nr, ni = re[:, 1:128], im[:, 1:128], re[:, :128:-1], im[:, :128:-1]
    er, ei, odd, oi = (r + nr) * 0.5, (i - ni) * 0.5, (i + ni) * 0.5, (nr - r) * 0.5
    c, s = co[1:128], si[1:128]
    tr, ti = odd * c - oi * s, odd * s + oi * c
    power[:, 1:128] = (er + tr) ** 2 + (ei + ti) ** 2
    power[:, :128:-1] = (er - tr) ** 2 + (ti - ei) ** 2
    return power


def fbank(audio):
    t = (len(audio) + 80) // 160
    padded = np.pad(audio, (120, 200), mode="symmetric")
    w = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:t].copy()
    w -= np.cumsum(w, axis=1)[:, -1:] / 400
    w[:, 1:] -= 0.97 * w[:, :-1]
    w[:, 0] -= 0.97 * w[:, 0]
    w *= ((0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85).astype("f")
    power = spectrum(w)

    def mel(f):
        return 1127 * np.log(1 + f / 700)

    bins = mel(np.arange(256) * 16000 / 512)
    edges = np.linspace(mel(20), mel(7600), 82)
    result = np.empty((t, 80), dtype="f")
    for j in range(80):
        left, c, r = edges[j : j + 3]
        take = (bins > left) & (bins < r)
        m = bins[take]
        weights = np.minimum((m - left) / (c - left), (r - m) / (r - c)).astype("f")
        result[:, j] = np.cumsum(power[:, take] * weights, axis=1)[:, -1]
    return np.log(np.maximum(result, np.finfo("f").eps))


def validate(x, shape, dtype=np.float32):
    if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
        raise ValueError(f"invalid tensor, expected finite {dtype} {shape}")
    return x


def allowed(lang):
    if type(lang) is not int or not 0 <= lang < len(LANGS):
        raise ValueError("invalid language id")
    # TZF3 permits the shared and English blocks plus only this language's block.
    base = 32 + 1024 * lang
    return np.r_[0:1056, base : base + 1024] if lang else np.arange(1056)


def greedy(frames, decoder, joiner, lang):
    candidates = allowed(lang)
    ctx = np.zeros((1, 2), np.int32)
    ids, times = [], []
    state = validate(decoder(ctx), (1, 512))
    for t in range(frames.shape[1]):
        for _ in range(3):
            logits = validate(joiner(frames[:, t], state), (1, VOCAB))
            token = int(candidates[logits[0, candidates].argmax()])
            if token == 0:
                break
            ids.append(token)
            times.append(t)
            ctx = np.array([[ctx[0, 1], token]], np.int32)
            state = validate(decoder(ctx), (1, 512))
    return dict(ids=ids, emission_frames=times)


def render(ids, pieces):
    words = []
    for k in ids:
        if k == 12:
            continue
        piece = pieces[k]
        if words and not piece.startswith("▁"):
            words[-1] += piece
        else:
            words.append(piece.replace("▁", ""))
    return " ".join(filter(None, words))


def infer(models, x, lang, pieces, padded=True):
    encoder, decoder, joiner = models
    n = len(x)
    valid = length(n)
    allowed(lang)
    validate(x, (n, 80))
    if padded:
        x = np.pad(x, ((0, WINDOW - n), (0, 0)))
    frames, count = encoder(x[None], np.array([n], np.int32), np.array([lang], np.int32))
    validate(frames, (1, length(WINDOW) if padded else valid, 512))
    if count.shape != (1,) or count.dtype not in (np.int32, np.int64) or count[0] != valid:
        raise ValueError("incorrect encoder output length")
    frames = frames[:, :valid]
    result = greedy(frames, decoder, joiner, lang)
    return dict(result, length=valid, text=render(result["ids"], pieces)), frames


class Lite:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter

        self.vm = Interpreter(model_path=str(path), num_threads=2)
        self.vm.allocate_tensors()
        self.invoke = self.vm.get_signature_runner("serving_default")

    def __call__(self, *args):
        out = self.invoke(**{f"args_{i}": np.ascontiguousarray(x) for i, x in enumerate(args)})
        result = tuple(out[f"output_{i}"] for i in range(len(out)))
        return result[0] if len(result) == 1 else result


def graphs(variant):
    if variant not in VARIANTS:
        raise ValueError("expected fp32 or fp16")
    return [f"{part}.{variant}.tflite" for part in PARTS]


def load(root, variant):
    return tuple(Lite(root / name) for name in graphs(variant))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("language", choices=LANGS)
    parser.add_argument("--variant", choices=VARIANTS, default="fp16")
    args = parser.parse_args()
    root = Path(__file__).absolute().parent
    try:
        x = fbank(waveform(args.wav.read_bytes()))
    except (OSError, ValueError, KeyError, struct.error) as exc:
        parser.error(f"Cannot read {args.wav}: {exc}")
    try:
        pieces = json.loads((root / "tokens.json").read_text())
        result, _ = infer(load(root, args.variant), x, LANGS.index(args.language), pieces)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as exc:
        parser.exit(1, f"TinyASR inference failed: {exc}\n")

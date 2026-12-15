"""Granite Speech NAR CPU host. One mono 16 kHz PCM16 WAV per invocation."""
import argparse
import math
from pathlib import Path
import wave

import numpy as np


BLANK = 100257
RATE = 16000


def features(samples):
    """Match torchaudio's default HTK triangles and centered 400-sample periodic Hann."""
    import torch

    if samples.ndim != 1 or not 320 <= len(samples) <= 30 * RATE:
        raise ValueError("expected 20 ms to 30 s of mono 16 kHz audio")
    frames = len(samples) // 320
    spectrum = torch.stft(torch.as_tensor(samples, dtype=torch.float32), n_fft=512, hop_length=160,
                          win_length=400, window=torch.hann_window(400), return_complex=True)
    mel = torch.linspace(0, 2595 * math.log10(1 + 8000 / 700), 82)
    edges = 700 * (10 ** (mel / 2595) - 1)
    freqs = torch.linspace(0, 8000, 257)[:, None]
    rising = (freqs - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - freqs) / (edges[2:] - edges[1:-1])
    filters = torch.minimum(rising, falling).clamp_min(0)
    power = spectrum.abs().pow(2).T
    logmel = (power @ filters)[:2 * frames].clamp_min(1e-10).log10()
    return (torch.maximum(logmel, logmel.max() - 8) / 4 + 1).reshape(frames, 160).numpy()


def collapse(logits):
    ids = logits.argmax(axis=-1)
    ids = ids[np.r_[True, ids[1:] != ids[:-1]]]
    return ids[ids != BLANK].astype(np.int32)


def slots(ids):
    result = np.full(max(8, len(ids) * 2 + 1), BLANK, np.int32)
    result[1:2 * len(ids):2] = ids
    return result


def padded(x, block):
    n = len(x)
    x = np.pad(x, ((0, -n % block), (0, 0)))
    return x, (np.arange(len(x))[:, None] < n).astype(np.float32)


def rotary(length):
    inv = 1 / 10000 ** (np.arange(0, 128, 2, dtype=np.float32) / 128)
    phase = np.arange(length, dtype=np.float32)[:, None, None] * inv
    return np.cos(phase), np.sin(phase)


class Recognizer:
    def __init__(self, folder, threads=4):
        import torch
        from ai_edge_litert.interpreter import Interpreter
        from tokenizers import Tokenizer

        torch.set_num_threads(threads)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))

        def load(name):
            return Interpreter(model_path=str(folder / (name + ".tflite")), num_threads=threads)

        self.encode = load("encoder").get_signature_runner()
        self.project = load("projector").get_signature_runner()
        vocab = load("vocabulary")
        self.embed = vocab.get_signature_runner("embed")
        self.classify = vocab.get_signature_runner("classify")
        self.edit = [load(f"edit{i}").get_signature_runner() for i in range(4)]

    def transcribe(self, samples, trace=None):
        f = features(samples)
        n = len(f)
        x, valid = padded(f, 200)
        enc = self.encode(features=x, valid=valid)
        logits = enc["logits"][:(n + 3) // 4]
        draft = collapse(logits)
        layers = enc["layers"][:n]
        x, valid = padded(layers, 15)
        projected = self.project(layers=x, valid=valid)["projected"]
        audio = projected[:n // 5]
        text = self.embed(ids=slots(draft))["embeddings"]
        # IBM divides projected embeddings by 12 before multiplying the joint input by 12.
        hidden = np.concatenate((audio, text * 12))
        cos, sin = rotary(len(hidden))
        for block in self.edit:
            hidden = block(hidden=hidden, cos=cos, sin=sin)["output"]
        edited = self.classify(hidden=hidden[len(audio):])["logits"]
        ids = collapse(edited)
        if trace is not None:
            trace.update(features=f, pooled=enc["pooled"][:len(logits)], encoder_logits=logits,
                         projected=projected, draft=draft, editor=hidden, logits=edited, preds=ids)
            for i, layer in enumerate(np.split(layers, 4, axis=1), 1):
                trace[f"layer{4*i}"] = layer
        return self.tokenizer.decode(ids.tolist(), skip_special_tokens=True)


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("expected a mono 16 kHz PCM16 WAV")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(Recognizer(args.folder, args.threads).transcribe(read_wav(args.wav)))

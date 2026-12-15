"""Synthesize a 24 kHz WAV with a Kokoro preset and the three LiteRT graphs."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np


class Stage:
    def __init__(self, path, threads):
        from ai_edge_litert.interpreter import Interpreter

        self.vm = Interpreter(model_path=str(path), num_threads=threads)
        self.inputs = self.vm.get_input_details()
        self.outputs = self.vm.get_output_details()

    def __call__(self, *values):
        for spec, value in zip(self.inputs, values, strict=True):
            self.vm.resize_tensor_input(spec["index"], value.shape, strict=True)
        self.vm.allocate_tensors()
        self.vm.reset_all_variables()  # reset fused LSTM states between utterances
        for spec, value in zip(self.inputs, values, strict=True):
            self.vm.set_tensor(spec["index"], value)
        self.vm.invoke()
        return [self.vm.get_tensor(spec["index"]) for spec in self.outputs]


def harmonics(f0, weight, bias, noise):
    """Kokoro's source oscillator and centered 20-point analysis STFT."""
    # Nearest upsampling followed by linear 1/300 downsampling selects the
    # middle of each repeated pitch frame, dropping the first-sample phase draw.
    scale = 300
    f0 = f0.reshape(-1, 1)
    steps = len(f0) * scale
    rad = (f0 * np.arange(1, 10, dtype=np.float32) / 24000) % 1
    phase = np.cumsum(rad, axis=0, dtype=np.float64).astype(np.float32) * (2 * np.float32(np.pi)) * scale
    pos = (np.arange(steps, dtype=np.float32) + 0.5) * np.float32(1 / scale) - 0.5
    pos = np.maximum(pos, 0)
    left = pos.astype(np.int32)
    frac = (pos - left).astype(np.float32)[:, None]
    phase = (1 - frac) * phase[left] + frac * phase[np.minimum(left + 1, len(f0) - 1)]
    voiced = np.repeat(f0 > 10, scale, axis=0)
    source = np.sin(phase) * 0.1 * voiced + noise * np.where(voiced, np.float32(0.003), np.float32(0.1 / 3))
    merged = np.tanh(source @ weight + bias)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(merged, 10, mode="reflect"), 20)[::5]
    spectrum = np.fft.rfft(frames * np.hanning(21)[:-1].astype(np.float32))
    # DC and Nyquist are real; upstream's real FFT returns +0 for their imaginary parts.
    spectrum.imag[:, (0, -1)] = 0.0
    return np.concatenate([np.abs(spectrum), np.angle(spectrum)], axis=-1).astype(np.float32)


def inputs(phones, vocab, pack):
    if not 1 <= len(phones) <= 510:
        raise ValueError("expected 1 to 510 phonemes per segment")
    ids = np.array([0, *(vocab[p] for p in phones if p in vocab), 0], np.int32)
    return ids, pack[len(phones) - 1]


class Kokoro:
    def __init__(self, folder, threads=4, voice_pack=None):
        folder = Path(folder)
        self.config = json.loads((folder / "kokoro.json").read_text())
        self.pack = np.fromfile(voice_pack or folder / "voice.f32", dtype="<f4").reshape(-1, 1, 256)
        if len(self.pack) < 510 or not np.isfinite(self.pack).all():
            raise ValueError("expected at least 510 finite Kokoro style rows")
        source = np.fromfile(folder / "source.f32", dtype="<f4")
        self.weight, self.bias = source[:-1], source[-1]
        self.text, self.prosody, self.decoder = [
            Stage(folder / (s + ".tflite"), threads) for s in ("text", "prosody", "decoder")
        ]

    def synthesize(self, phones, speed=1.0, seed=42, noise=None):
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        ids, style = inputs(phones, self.config["vocab"], self.pack)
        steps = len(ids)
        raw, d, t = self.text(ids, np.arange(steps, dtype=np.int32), np.repeat(style[:, 128:], steps, axis=0))
        durations = np.maximum(np.rint(raw.ravel() / speed), 1).astype(np.int32)
        f0, n = self.prosody(np.repeat(d, durations, axis=0), style[:, 128:])
        shape = (len(f0) * 300, 9)
        if noise is None:
            noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
        if noise.shape != shape:
            raise ValueError(f"paired noise {noise.shape} differs from predicted excitation {shape}")
        h = harmonics(f0, self.weight, self.bias, noise)
        (audio,) = self.decoder(np.repeat(t, durations, axis=0), f0, n, style[:, :128], h)
        return audio, durations


def phonemize(text, voice):
    from kokoro import KPipeline

    pipe = KPipeline(lang_code=voice[0], repo_id="hexgrad/Kokoro-82M", model=False)
    return [segment.phonemes for segment in pipe(text)]


def write_wav(path, samples):
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 24000, len(pcm), "NONE", ""))
        stream.writeframes(pcm.tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("wav", type=Path)
    kind = ap.add_mutually_exclusive_group(required=True)
    kind.add_argument("--text")
    kind.add_argument("--phonemes")
    ap.add_argument("--voice-pack", type=Path, help="use this enrolled little-endian float32 pack")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    runner = Kokoro(args.model, args.threads, args.voice_pack)
    segments = [args.phonemes] if args.phonemes is not None else phonemize(args.text, runner.config["voice"])
    if not segments:
        ap.error("input produced no phonemes")
    write_wav(args.wav, np.concatenate([runner.synthesize(s, args.speed, args.seed)[0] for s in segments]))

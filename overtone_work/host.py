"""Overtone stereo 48 kHz inference with NumPy and the LiteRT CPU interpreter."""
from pathlib import Path

import numpy as np

from .fft import rfft

FFT = 2048
HOP = 512
CHUNK = 254 * HOP
STRIDE = CHUNK * 3 // 4
SHAPE = (1, 4, FFT // 2, 255)
SIGMA = (0.08 + 0.2 * np.linspace(1, 0, FFT // 2, dtype=np.float32) ** 1.5)[:, None]


def noise(seed):
    # CPU torch.randn uses MT19937's low 24 bits, with eight Box-Muller
    # radii followed by eight angles in each contiguous block of 16 floats.
    rng = np.random.RandomState(seed % 2**32)
    bits = rng.randint(0, 2**24, size=(np.prod(SHAPE) // 16, 16), dtype=np.uint32)
    u = bits.astype(np.float32) / 2**24
    radius = np.sqrt(-2 * np.log(1 - u[:, :8]))
    angle = (2 * np.pi) * u[:, 8:]
    return np.concatenate((radius * np.cos(angle), radius * np.sin(angle)), axis=1).reshape(SHAPE)


def mid_side(wav):
    return np.stack((wav[0] + wav[1], wav[0] - wav[1])) * (2 ** -0.5)


def gain_for_chunk(wav):
    # Four 65,024-sample partitions. Match the reference's four groups of
    # eight lanes, with partial sums carried every 16 rows (127 = 7*16 + 15).
    rows = (wav**2).reshape(4, 127, 16, 4, 8).sum(axis=2)
    blocks = rows[:, :112].reshape(4, 7, 16, 4, 8).sum(axis=2)
    lanes = (blocks.sum(axis=1) + rows[:, 112:].sum(axis=1)).sum(axis=1)
    energy = np.cumsum(lanes, axis=1)[:, -1].sum()
    rms = np.sqrt(energy / wav.size).clip(min=1e-4)
    return 0.1 * (1 / rms)


def encode(wav, window):
    gain = gain_for_chunk(wav)
    ms = mid_side(wav * gain)
    padded = np.pad(ms, ((0, 0), (FFT // 2, FFT // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT, axis=-1)[:, ::HOP]
    z = rfft(frames * window).swapaxes(1, 2)
    z *= (np.abs(z) + 1e-7) ** (-2 / 3)
    y = np.stack((z.real, z.imag), axis=1).reshape(SHAPE)
    return y, gain


def decode(spec, window):
    packed = np.clip(spec[0], -12, 12)
    z = packed[::2] + 1j * packed[1::2]
    z *= z.real**2 + z.imag**2
    # n=FFT appends a zero Nyquist bin to each half-spectrum.
    frames = np.fft.irfft(z.swapaxes(1, 2), n=FFT) * window
    signal = np.zeros((2, CHUNK + FFT), np.float32)
    weight = np.zeros(CHUNK + FFT, np.float32)
    for i, frame in enumerate(frames.transpose(1, 0, 2)):
        section = slice(i * HOP, i * HOP + FFT)
        signal[:, section] += frame
        weight[section] += window**2
    center = slice(FFT // 2, -FFT // 2)
    return mid_side(signal[:, center] / weight[center])


def restore(chunk, forward, seed):
    y, gain = encode(chunk, forward.window)
    x = y + SIGMA * noise(seed)
    first = forward(x, y, np.array([0], np.float32))
    x = x + 0.5 * (first - x)
    last = forward(x, y, np.array([0.5], np.float32))
    return decode(last, forward.window) / gain


def enhance(wav, forward, seed=42):
    """Restore float32 [2, samples] audio. The last chunk is reflected to the fixed length."""
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    if wav.ndim != 2 or wav.shape[0] != 2 or not wav.size or not np.isfinite(wav).all():
        raise ValueError("Expected finite, nonempty stereo audio [2, samples]")
    n = wav.shape[1]
    out = np.zeros_like(wav, dtype=np.float64)
    weights = np.zeros(n)
    fade = CHUNK - STRIDE
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade)))
    for i, start in enumerate(range(0, n, STRIDE)):
        end = min(start + CHUNK, n)
        size = end - start
        chunk = np.pad(wav[:, start:end], ((0, 0), (0, CHUNK - size)), mode="reflect")
        restored = restore(chunk, forward, seed + i)
        win = np.ones(size)
        if start:
            win[:fade] = ramp
        if end < n:
            win[-fade:] = ramp[::-1]
        else:
            # The final right edge overrides the left ramp on short tails.
            win[-fade:] = 1
        out[:, start:end] += restored[:, :size] * win
        weights[start:end] += win
        if end == n:
            break
    return (out / weights).astype(np.float32)


class Forward:
    """The learned spectral forward, callable twice per chunk."""

    def __init__(self, path, threads=4):
        from ai_edge_litert.interpreter import Interpreter

        self.window = np.load(Path(path).with_name("hann.npy"))
        if self.window.shape != (FFT,) or self.window.dtype != np.float32 or not np.isfinite(self.window).all():
            raise ValueError("Expected a finite 2048-point float32 window")
        self.runtime = Interpreter(model_path=str(path), num_threads=threads)
        self.runtime.allocate_tensors()
        self.run = self.runtime.get_signature_runner("serving_default")
        inputs = self.run.get_input_details()
        outputs = self.run.get_output_details()
        tensors = [inputs[f"args_{i}"] for i in range(3)] + [outputs["output_0"]]
        if (len(inputs) != 3 or len(outputs) != 1 or
                any(d["dtype"] != np.float32 or tuple(d["shape_signature"]) != shape
                    for d, shape in zip(tensors, (SHAPE, SHAPE, (1,), SHAPE)))):
            raise ValueError("Unexpected Overtone signature")

    def __call__(self, x, y, t):
        prediction = self.run(args_0=x, args_1=y, args_2=t)["output_0"]
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite Overtone prediction")
        return prediction

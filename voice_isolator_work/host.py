"""48 kHz mono host for the pinned Inworld Voice Isolator LiteRT graphs.

Adapted from model.py and streaming.py (Copyright 2026 Inworld AI, Apache-2.0).
Implements framing, spectral correction and overlap-add in NumPy.
"""
import numpy as np

RATE = 48000
FFT = 2048
HOP = 480
BINS = FFT // 2 + 1
WINDOW = np.hanning(FFT + 1)[:-1].astype(np.float32)
BLOCK = 50
CACHE = 1200
DELAY = 2
# One pair per block in network order. Unrotated keys prevent repeated
# rotary roundoff as old frames move through the sliding window.
KV = (46, 8, CACHE, 64)
ATTENTION = (KV, KV)
MAMBA = ((46, 1024, 3), (46, 1024, 16))
STATE = (ATTENTION + MAMBA) * 3 + ATTENTION


def audio_array(samples):
    x = np.asarray(samples)
    if x.ndim != 1 or x.dtype != np.float32 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite mono float32 samples at 48 kHz")
    return x


def analyze(padded):
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    return np.fft.rfft(frames * WINDOW).astype(np.complex64)


def synthesize(spectra, predictions, overlap, final=False):
    a, b, r, i = np.tanh(predictions).transpose(2, 0, 1)
    residual = r + 1j * i
    delta = 2 * (a + 1j * b) * spectra
    delta += residual / np.maximum(1, np.abs(residual)) * (0.5 * np.abs(spectra))
    frames = np.fft.irfft(delta, n=FFT) * WINDOW
    length = len(frames) * HOP
    accum = np.pad(overlap, ((0, 0), (0, length)))
    squared = WINDOW**2
    for j, frame in enumerate(frames):
        span = slice(j * HOP, j * HOP + FFT)
        accum[0, span] += frame
        accum[1, span] += squared
    overlap[:] = accum[:, length:]
    if final:
        length += FFT // 2
    return accum[0, :length] / np.maximum(accum[1, :length], 1e-11)


def attention_mask(past):
    key = np.arange(-CACHE, BLOCK)
    query = np.arange(BLOCK)[:, None]
    visible = (key >= -past) & (key <= query) & (key > query - CACHE)
    return np.where(visible, 0, -1e9).astype(np.float32)


class Runner:
    def __init__(self, path, threads=4):
        from ai_edge_litert.interpreter import Interpreter

        self.engine = Interpreter(model_path=str(path), num_threads=threads)
        self.engine.allocate_tensors()
        signature = self.engine.get_signature_runner()
        inputs = signature.get_input_details()
        outputs = signature.get_output_details()
        self.streaming = len(inputs) > 1
        frames = BLOCK if self.streaming else 101
        ins = [(1, BINS, frames, 2)]
        outs = [(1, BINS, frames, 4)]
        if self.streaming:
            ins += [(BLOCK, CACHE + BLOCK), *STATE]
            outs += STATE

        def indices(details, prefix, shapes):
            if len(details) != len(shapes):
                raise ValueError(f"Wrong number of {prefix} tensors")
            result = []
            for i, shape in enumerate(shapes):
                tensor = details[f"{prefix}_{i}"]
                if tuple(tensor["shape_signature"]) != shape or tensor["dtype"] != np.float32:
                    raise ValueError(f"Unexpected {prefix}_{i} contract")
                result.append(tensor["index"])
            return result

        self.inputs = indices(inputs, "args", ins)
        self.outputs = indices(outputs, "output", outs)

    def step(self, spectra, *state):
        pairs = np.stack((spectra.T.real, spectra.T.imag), axis=-1)[None]
        for index, value in zip(self.inputs, (pairs, *state), strict=True):
            self.engine.set_tensor(index, np.ascontiguousarray(value))
        self.engine.invoke()
        raw, *updated = [self.engine.get_tensor(index) for index in self.outputs]
        return raw[0].transpose(1, 0, 2), updated

    def offline(self, samples):
        if self.streaming:
            raise ValueError("Expected the offline graph")
        x = audio_array(samples)
        padded = np.pad(x, (0, max(0, RATE - len(x))))
        results = []
        for offset in range(0, len(x), RATE):
            start = min(offset, len(padded) - RATE)
            block = padded[start:start + RATE]
            spectra = analyze(np.pad(block, FFT // 2, mode="reflect"))
            raw, _ = self.step(spectra)
            delta = synthesize(spectra, raw, np.zeros((2, FFT), np.float32), final=True)
            y = block + delta[FFT // 2:FFT // 2 + RATE]
            results.append(y[offset - start:])
        return np.concatenate(results)[:len(x)]


class Stream:
    """One continuous session. Push arbitrary pieces, then flush once."""

    def __init__(self, runner):
        if not runner.streaming:
            raise ValueError("Expected the realtime graph")
        self.runner = runner
        self.state = [np.zeros(shape, np.float32) for shape in STATE]
        self.frames = 0
        self.pending = np.empty((0, BINS), np.complex64)
        self.overlap = np.zeros((2, FFT), np.float32)
        self.audio = np.zeros(FFT // 2, np.float32)
        self.skip = FFT // 2
        self.closed = False

    def _emit(self, raw, final=False):
        count = len(raw)
        if not count:
            return np.empty(0, np.float32)
        delta = synthesize(self.pending[:count], raw, self.overlap, final)
        self.pending = self.pending[count:].copy()
        size = min(len(self.audio), len(delta))
        result = self.audio[self.skip:size] + delta[self.skip:size]
        self.skip = max(0, self.skip - size)
        self.audio = self.audio[size:]
        return result

    def _advance(self, final):
        # audio starts at the next frame to synthesize. Already analyzed
        # frames remain pending until their look-ahead predictions arrive.
        pieces = []
        while True:
            start = len(self.pending) * HOP
            available = len(self.audio) - start
            # Flush includes every frame centered at or before the end.
            # Normal pushes wait for a complete right half-window.
            frames = (available - (FFT // 2 if final else FFT)) // HOP + 1
            if frames < (1 if final else BLOCK):
                break
            count = min(frames, BLOCK)
            needed = (count - 1) * HOP + FFT
            block = self.audio[start:start + needed]
            spectra = analyze(np.pad(block, (0, needed - len(block))))
            # The final block may be short. Causality keeps its padding
            # out of valid predictions. Never feed that padded state back.
            padded = np.pad(spectra, ((0, BLOCK - count), (0, 0)))
            raw, self.state = self.runner.step(padded, attention_mask(self.frames), *self.state)
            self.last = raw[count - 1].copy()
            skip = max(0, DELAY - self.frames)
            self.frames += count
            self.pending = np.concatenate((self.pending, spectra))
            pieces.append(self._emit(raw[skip:count]))
        if final and len(self.pending):
            pieces.append(self._emit(np.repeat(self.last[None], len(self.pending), axis=0), final=True))
        self.audio = self.audio.copy()
        return np.concatenate(pieces) if pieces else np.empty(0, np.float32)

    def push(self, samples):
        if self.closed:
            raise ValueError("Stream already flushed")
        self.audio = np.concatenate((self.audio, audio_array(samples)))
        return self._advance(False)

    def flush(self):
        if self.closed:
            return np.empty(0, np.float32)
        self.closed = True
        return self._advance(True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph")
    parser.add_argument("input", help="mono 48 kHz float32 .npy")
    parser.add_argument("output", help="isolated .npy")
    args = parser.parse_args()
    runner = Runner(args.graph)
    audio = audio_array(np.load(args.input))
    if runner.streaming:
        session = Stream(runner)
        isolated = np.concatenate((session.push(audio), session.flush()))
    else:
        isolated = runner.offline(audio)
    np.save(args.output, isolated)

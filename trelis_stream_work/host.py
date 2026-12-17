"""Greedy clean English transcription. Runtime dependencies are NumPy and ai-edge-litert."""
import argparse
import json
import struct
import wave
from collections import deque
from pathlib import Path

import numpy as np

MASK_VALUE = -30000.0
START, END = 151669, 151670
EOS = (151643, 151645)
NAMES = ["audio", "embed", "head", *(f"block{i}" for i in range(7))]


class Graph:
    def __init__(self, folder, name):
        from ai_edge_litert.interpreter import Interpreter
        self.model = Interpreter(model_path=str(folder / f"{name}.tflite"), num_threads=4)
        self.signatures = {}
        for key in self.model.get_signature_list():
            # Fixed shapes. Allocate each subgraph once instead of resizing on every call.
            runner = self.model.get_signature_runner(key)
            index = runner._subgraph_index
            runner._interpreter_wrapper.AllocateTensors(index)
            self.signatures[key] = index, runner._inputs, dict(runner._outputs)

    def __call__(self, key, *args):
        index, inputs, outputs = self.signatures[key]
        rt = self.model._interpreter
        for i, arg in enumerate(args):
            rt.SetTensor(inputs[f"args_{i}"], np.ascontiguousarray(arg), index)
        rt.Invoke(index)
        return tuple(rt.GetTensor(outputs[f"output_{i}"], index) for i in range(len(outputs)))


class Recognizer:
    def __init__(self, folder, graph=Graph, language="English", mode="clean"):
        folder = Path(folder)
        self.ids = json.loads((folder / "prompts.json").read_text())[mode][language]
        self.auto = language == "auto"
        with (folder / "tokens.bin").open("rb") as f:
            self.tokens = [f.read(struct.unpack("<H", f.read(2))[0]) for _ in range(151936)]
        with (folder / "tables.bin").open("rb") as f:
            self.window = np.fromfile(f, "<f4", 400)
            self.filters = np.fromfile(f, "<f4", 128 * 201).reshape(128, 201)
            self.freq = np.fromfile(f, "<f4", 64)
        self.graphs = {key: graph(folder, key) for key in NAMES}

    def features(self, samples):
        """Centered Hann STFT with a recording-wide log floor and two silent tail chunks."""
        if not len(samples) or samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError("expected a nonempty finite mono waveform")
        x = np.pad(samples.astype(np.float32), (0, -len(samples) % 7680 + 15360))
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 200, mode="reflect"), 400)[::160][:-1]
        power = np.abs(np.fft.rfft((frames * self.window).astype(np.float64))) ** 2
        mel = self.filters @ power.astype(np.float32).T
        db = np.log10(np.maximum(mel, 1e-10))
        mel = (np.maximum(db, db.max() - 8) + 4) / 4
        return mel.reshape(128, -1, 48).transpose(1, 0, 2).copy()

    def decode(self, tokens):
        text = b"".join(self.tokens[t] for t in tokens).decode(errors="replace")
        return text.split("<asr_text>", 1)[-1] if self.auto else text

    def embed(self, ids):
        padded = np.zeros(8, np.int32)
        padded[:len(ids)] = ids
        return self.graphs["embed"]("embed", padded)[0][:len(ids)]

    def audio(self, mel, chunk):
        mask = np.zeros((1, 1, 102), np.float32)
        mask[..., :max(0, 96 - 6 * chunk)] = MASK_VALUE
        y, new = self.graphs["audio"]("encode", mel, self.audio_kv, mask)
        self.audio_kv = np.concatenate((self.audio_kv[:, :, 6:], new), axis=2)
        return y

    def step(self, x):
        width = len(x)
        prefix = len(self.ids)
        if self.pos >= prefix:
            if width == 8:
                self.lengths.append(0)
            if self.pos + width > 128:
                if len(self.lengths) < 2:
                    raise ValueError("cannot evict active chunk")
                drop = self.lengths.popleft()
                self.kv[:, :, :, prefix:self.pos-drop] = self.kv[:, :, :, prefix+drop:self.pos].copy()
                self.pos -= drop
                self.dropped += drop
                self.evictions += 1
            self.lengths[-1] += width
        # Cache compaction preserves both the prompt and absolute rotary positions.
        p = self.pos
        angle = np.outer(np.arange(p, p + width, dtype=np.float32) + self.dropped, np.tile(self.freq, 2))
        cos, sin = np.cos(angle)[None], np.sin(angle)[None]
        mask = np.zeros((1, width, 128 + width), np.float32)
        mask[..., p:128] = MASK_VALUE
        mask[..., 128:] = np.triu(np.full((width, width), MASK_VALUE, np.float32), 1)
        key = "prefill" if width == 8 else "decode"
        for i in range(7):
            x, new = self.graphs[f"block{i}"](key, x, self.kv[i], mask, cos, sin)
            self.kv[i, :, :, p:p+width] = new
        self.pos += width
        return x[-1:]

    def stream(self, chunks):
        """Consume 128 by 48 float32 features. Yield all decisions for each accepted chunk."""
        self.kv = np.zeros((7, 8, 8, 128, 128), np.float32)
        self.audio_kv = np.zeros((48, 16, 96, 64), np.float32)
        self.pos = self.dropped = self.evictions = 0
        self.lengths = deque()
        while self.pos < len(self.ids):
            width = 8 if len(self.ids) - self.pos >= 8 else 1
            self.step(self.embed(self.ids[self.pos:self.pos + width]))
        start, end = self.embed([START]), self.embed([END])
        for chunk, mel in enumerate(chunks):
            x = np.concatenate((start, self.audio(mel, chunk), end))
            decisions = []
            for _ in range(32):
                logits = self.graphs["head"]("head", self.step(x))[0][0]
                if not np.isfinite(logits).all():
                    raise ValueError("non-finite logits")
                token = int(np.argmax(logits))
                decisions.append(token)
                if token == START or token in EOS:
                    break
                x = self.embed([token])
            else:
                raise RuntimeError("32 decisions without yield or EOS")
            yield decisions
            if token in EOS:
                return

    def generate(self, chunks):
        decisions = list(self.stream(chunks))
        tokens = [t for group in decisions for t in group[:-1]]
        return dict(transcript=self.decode(tokens), tokens=tokens, decisions=decisions,
                    chunks_used=len(decisions), evictions=self.evictions, dropped_positions=self.dropped,
                    positions=self.pos + self.dropped, stop="eos" if decisions[-1][-1] in EOS else "yield")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16 kHz mono signed 16-bit PCM WAV")
    parser.add_argument("--language", default="English", help="language name in prompts.json, or auto")
    parser.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    args = parser.parse_args()
    with wave.open(str(args.wav), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
            parser.error("expected 16 kHz mono PCM16 WAV")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
    engine = Recognizer(Path(__file__).resolve().parent, language=args.language, mode=args.mode)
    print(engine.generate(engine.features(samples))["transcript"])

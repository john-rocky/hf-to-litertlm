"""Synthesize one fixed-length clip on the LiteRT CPU interpreter."""
import argparse
from pathlib import Path
import sys
import wave

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parler_work.contract import (BOS, CACHE, CODEBOOKS, CODEBOOK_SIZE, DESCRIPTION_LENGTH, EOS, FRAMES,
                                  HOP, LAYERS, MAX_LENGTH, PROMPT_LIMIT, SAMPLE_RATE)


class Graph:
    def __init__(self, path, threads):
        self.it = Interpreter(model_path=str(path), num_threads=threads)
        self.it.allocate_tensors()
        self.inputs = {d["name"]: d["index"] for d in self.it.get_input_details()}
        self.outputs = {d["name"]: d["index"] for d in self.it.get_output_details()}

    def run(self, **inputs):
        for name, value in inputs.items():
            self.it.set_tensor(self.inputs[name], value)
        self.it.invoke()
        return {name: self.it.get_tensor(idx) for name, idx in self.outputs.items()}


class Speaker:
    def __init__(self, folder, precision="f32", threads=4):
        if precision != "f32" or not 1 <= threads <= 8:
            raise ValueError("expected float32 (f32) and 1–8 threads")
        self.encoder = Graph(folder / "encoder-f32.tflite", threads)
        self.prompt = Graph(folder / "prompt-f32.tflite", threads)
        self.audio = Graph(folder / "audio-f32.tflite", threads)
        self.step = Graph(folder / "step-f32.tflite", threads)
        self.codec = Graph(folder / "dac.tflite", threads)
        self.tokenizers = [Tokenizer.from_file(str(folder / (key + "-tokenizer.json")))
                           for key in ("description", "prompt")]

    def tokenize(self, text, voice):
        desc = self.tokenizers[0].encode(voice).ids
        prompt = self.tokenizers[1].encode(text).ids
        if len(desc) > DESCRIPTION_LENGTH or len(prompt) > PROMPT_LIMIT:
            raise ValueError(f"input exceeds {DESCRIPTION_LENGTH} description or {PROMPT_LIMIT} prompt tokens")
        mask = np.arange(DESCRIPTION_LENGTH) < len(desc)
        return np.pad(desc, (0, DESCRIPTION_LENGTH - len(desc))), mask, np.asarray(prompt)

    def encode(self, ids, mask):
        result = self.encoder.run(description_ids=ids.astype(np.int32),
                                  valid=mask.astype(np.float32).reshape(-1, 1))
        return result.pop("hidden"), result

    def generate(self, context, mask, prompt):
        desc_mask = np.where(mask, 0, -1e9).astype(np.float32).reshape(1, 1, 1, -1)
        for key, value in context.items():
            self.step.it.set_tensor(self.step.inputs[key], value)
        self.step.it.set_tensor(self.step.inputs["description_mask"], desc_mask)
        past = {f"past_{key}{i}": np.zeros((1, 16, CACHE - 1, 64), np.float32)
                for i in range(LAYERS) for key in "kv"}
        position = 0

        def advance(hidden):
            nonlocal position
            bias = np.full((1, 1, 1, CACHE), -1e9, np.float32)
            bias[..., :position] = 0
            bias[..., -1] = 0
            result = self.step.run(hidden=hidden, history_mask=bias, **past)
            logits = result.pop("logits")
            for key, value in result.items():
                past[key.replace("current_", "past_")][:, :, position:position + 1] = value
            position += 1
            return logits

        for token in prompt:
            inputs = dict(token=np.array([token], np.int32), position=np.array([position], np.int32))
            advance(self.prompt.run(**inputs)["hidden"])
        books = np.arange(CODEBOOKS)
        ids = np.full((CODEBOOKS, MAX_LENGTH), BOS, np.int32)
        finished = np.zeros(CODEBOOKS, bool)
        first = 0
        for t in range(1, MAX_LENGTH):
            # Source generation tracks EOS on the unmasked argmax history.
            if finished[first]:
                first = min(first + 1, CODEBOOKS - 1)
            inputs = {f"code{b}": ids[b, t-1:t] for b in books}
            hidden = self.audio.run(position=np.array([position], np.int32), **inputs)["hidden"]
            logits = advance(hidden)
            logits[first + 1:, EOS] = -np.inf
            selected = np.where(finished, EOS, logits.argmax(axis=-1))
            finished |= selected == EOS
            ids[:, t] = selected
            ids[t <= books, t] = BOS
            ids[t >= FRAMES + 1 + books, t] = EOS
            if finished.all():
                break
        length = t + 1
        if length < 2 * CODEBOOKS - 1:
            # The source returns an unconstrained undo mask for a very early EOS.
            aligned = ids[:, :length]
        else:
            frames = length - CODEBOOKS
            aligned = np.stack([ids[b, b + 1:b + 1 + frames] for b in books])
        return aligned[:, (aligned < CODEBOOK_SIZE).all(axis=0)]

    def decode(self, codes):
        if codes.ndim != 2 or codes.shape[0] != CODEBOOKS or codes.dtype.kind not in "iu":
            raise ValueError("DAC expects nine rows of integer codes")
        n = codes.shape[1]
        if n == 0:
            return np.zeros(1, np.float32)
        if n > FRAMES or np.any((codes < 0) | (codes >= CODEBOOK_SIZE)):
            raise ValueError("invalid DAC codes")
        inputs = {f"codes{i}": np.pad(row.astype(np.int32), (0, FRAMES - n))
                  for i, row in enumerate(codes)}
        masks = {f"mask{i}": (np.arange(FRAMES * scale) < n * scale).astype(np.float32)[None, None, :, None]
                 for i, scale in enumerate((1, 8, 64, 256, 512))}
        return self.codec.run(**inputs, **masks)["waveform"].reshape(-1)[:n * HOP]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("description")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=("f32",), default="f32")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    model = Speaker(args.folder, args.precision, args.threads)
    desc, mask, prompt = model.tokenize(args.prompt, args.description)
    _, context = model.encode(desc, mask)
    samples = model.decode(model.generate(context, mask, prompt))
    with wave.open(str(args.out), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()

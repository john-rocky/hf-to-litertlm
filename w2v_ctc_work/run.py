"""Greedy CTC and word alignment. Only NumPy and ai-edge-litert are needed."""
import argparse
import json
import math
from pathlib import Path
import unicodedata
import wave

import numpy as np


def normalize(text, vocab, params):
    """Return target ids and word spans in target space, with exclusive ends."""
    blank, sep = params["blank_id"], params["word_separator"]
    ids, spans = [], []

    def letter(c):
        for key in (c, c.lower(), c.upper()):
            if len(key) == 1 and key in vocab and key != sep and vocab[key] != blank:
                return key
        return ""

    for word in unicodedata.normalize("NFC", text).split():
        chars = "".join(letter(c) or "".join(letter(b) for b in unicodedata.normalize("NFD", c))
                        for c in word)
        if chars:
            if ids and sep is not None:
                ids.append(vocab[sep])
            start = len(ids)
            ids.extend(vocab[c] for c in chars)
            spans.append((chars, start, len(ids)))
    return ids, spans


def greedy(frames, vocab, params):
    tokens = {i: t for t, i in vocab.items()}
    previous = None
    text = []
    for i in frames:
        if i != previous and i != params["blank_id"]:
            token = tokens[i]
            text.append(" " if token == params["word_separator"] else token)
        previous = i
    return "".join(text).strip()


def viterbi(logp, target, blank):
    """Exact CTC DP. Recompute blocks during traceback for O(states * sqrt(frames)) storage."""
    n = len(logp)
    if not len(target):
        return np.zeros(n, np.int32)
    if n < len(target) + sum(a == b for a, b in zip(target, target[1:])):
        raise ValueError("transcript needs more frames, including blanks between repeats")
    labels = np.full(2 * len(target) + 1, blank, np.int32)
    labels[1::2] = target
    skip = np.zeros(len(labels), bool)
    skip[3::2] = labels[3::2] != labels[1:-2:2]
    block = max(64, 2 * math.isqrt(n))
    score = np.full(len(labels), -np.inf, np.float32)
    score[0] = 0
    checkpoints = []
    step = np.full_like(score, -np.inf)
    jump = np.full_like(score, -np.inf)

    def advance(old, frame, trace=None):
        step[1:] = old[:-1]
        jump[2:] = old[:-2]
        jump[~skip] = -np.inf
        best = np.maximum(old, step)
        if trace is not None:
            trace[:] = step > old
            trace[jump > best] = 2
        return np.maximum(best, jump) + frame[labels]

    for t, row in enumerate(logp):
        if t % block == 0:
            checkpoints.append(score)
        score = advance(score, row)
    state = len(labels) - (1 if score[-1] > score[-2] else 2)
    if not np.isfinite(score[state]):
        raise ValueError("no finite alignment")
    path = np.empty(n, np.int32)
    trace = np.empty((block, len(labels)), np.uint8)
    for b in reversed(range(len(checkpoints))):
        score = checkpoints[b]
        start = b * block
        rows = logp[start:start + block]
        for i, row in enumerate(rows):
            score = advance(score, row, trace[i])
        for i in reversed(range(len(rows))):
            path[start + i] = state
            state -= int(trace[i, state])
    return path


def align(logp, ids, spans, columns, params):
    """The log probabilities are indexed by the retained vocabulary columns."""
    index = {v: i for i, v in enumerate(columns)}
    blank = params["blank_id"]
    path = viterbi(logp, [index[i] for i in ids], index[blank])
    labels = np.full(2 * len(ids) + 1, blank, np.int32)
    labels[1::2] = ids
    boundaries = [[int(path.searchsorted(2 * first + 1)), int(path.searchsorted(2 * end))]
                  for _, first, end in spans]
    return labels[path], np.array(boundaries, dtype=np.int32).reshape(-1, 2)


def frame_count(samples, p):
    return max(0, (samples - p["receptive_field"]) // p["stride"] + 1)


def windows(audio, p):
    """Advance on the frame grid and splice in the middle of the overlap."""
    width, stride = p["window"], p["stride"]
    count = frame_count(len(audio), p)
    capacity = frame_count(width, p)
    overlap = p["overlap_frames"]
    start = 0
    while start < count:
        x = audio[start * stride:start * stride + width]
        valid = frame_count(len(x), p)
        last = start + valid == count
        yield x, slice(overlap // 2 if start else 0,
                       valid if last else capacity - overlap + overlap // 2)
        if last:
            break
        start += capacity - overlap


def inputs(x, p):
    n = len(x)
    if p["do_normalize"]:
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    valid = frame_count(n, p)
    mask = np.arange(frame_count(p["window"], p)) < valid
    result = dict(audio=np.pad(x.astype(np.float32), (0, p["window"] - n))[None, :],
                  valid=mask.astype(np.float32)[:, None],
                  bias=np.where(mask, 0, -1e4).astype(np.float32)[None, None, :])
    if p["group"]:
        k, s = p["first_conv"]
        length = (n - k) // s + 1
        positions = np.arange((p["window"] - k) // s + 1)
        result["samples"] = (positions < length).astype(np.float32).reshape(1, 1, -1, 1)
        result["scale"] = np.array([len(positions) / length], np.float32)
    return result


def emissions(audio, p, columns, predict):
    frames, scores = [], []
    for x, keep in windows(audio, p):
        logits = predict(x)
        if logits.shape != (frame_count(len(x), p), p["vocab_size"]) or not np.isfinite(logits).all():
            raise ValueError("invalid window logits")
        logits = logits[keep]
        frames.append(logits.argmax(1))
        if columns:
            centered = logits - logits.max(1, keepdims=True)
            scores.append(centered[:, columns] - np.log(np.exp(centered).sum(1, keepdims=True)))
    if not frames:
        raise ValueError("audio shorter than the feature extractor receptive field")
    return np.concatenate(frames), np.concatenate(scores) if scores else None


class Runner:
    def __init__(self, root, params):
        from ai_edge_litert.interpreter import Interpreter
        self.p = params
        self.graphs = []
        for file in params["graphs"]:
            vm = Interpreter(model_path=str(root / file), num_threads=4)
            vm.allocate_tensors()
            self.graphs.append(vm)

    def __call__(self, x):
        values = inputs(x, self.p)
        for vm in self.graphs:
            for d in vm.get_input_details():
                vm.set_tensor(d["index"], values[d["name"]])
            vm.invoke()
            values["hidden"] = vm.get_tensor(vm.get_output_details()[0]["index"])
        return values["hidden"][:frame_count(len(x), self.p)]


def transcribe(root, audio, transcript=None):
    p = json.loads((root / "params.json").read_text())
    vocab = json.loads((root / "vocab.json").read_text())
    ids, spans = normalize(transcript or "", vocab, p)
    columns = sorted(set(ids) | {p["blank_id"]}) if ids else []
    frames, logp = emissions(audio, p, columns, Runner(root, p))
    result = {"text": greedy(frames, vocab, p)}
    if transcript is not None:
        if transcript.strip() and not ids:
            raise ValueError("no transcript characters in the vocabulary")
        step = p["frame_step"]
        bounds = align(logp, ids, spans, columns, p)[1] if ids else []
        result["words"] = [dict(word=word, start=int(a) * step, end=int(b) * step)
                           for (word, _, _), (a, b) in zip(spans, bounds, strict=True)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--text")
    group.add_argument("--transcript", type=Path, help="UTF-8 text file")
    args = parser.parse_args()
    root = Path(__file__).absolute().parent
    rate = json.loads((root / "params.json").read_text())["sample_rate"]
    with wave.open(str(args.wav)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (rate, 1, 2):
            parser.error(f"expected mono PCM16 WAV at {rate} Hz")
        audio = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    text = args.transcript.read_text(encoding="utf-8") if args.transcript else args.text
    print(json.dumps(transcribe(root, audio, text), ensure_ascii=False))

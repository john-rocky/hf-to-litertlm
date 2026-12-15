"""CPU host loop for the four static Mirage graphs. Requires NumPy, Pillow and ai-edge-litert."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps


class Graph:
    def __init__(self, path, threads):
        from ai_edge_litert.interpreter import Interpreter

        self.engine = Interpreter(model_path=str(path), num_threads=threads)
        self.engine.allocate_tensors()
        self.inputs = {d["name"]: d["index"] for d in self.engine.get_input_details()}
        self.outputs = [d["index"] for d in self.engine.get_output_details()]

    def set(self, name, value):
        self.engine.set_tensor(self.inputs[name], value)

    def __call__(self, *args):
        for name, value in zip(self.inputs, args, strict=True):
            self.set(name, value)
        self.engine.invoke()
        return [self.engine.get_tensor(i) for i in self.outputs]


def letterbox(image):
    scale = 512 / max(image.size)
    w, h = [max(1, round(d * scale)) for d in image.size]
    pixels = np.zeros((1, 512, 512, 3), "f")
    pixels[0, :h, :w] = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR), "f") / 127.5 - 1
    masks = []
    for s in (2, 4, 8, 16, 32):
        mask = np.zeros((1, 512//s, 512//s, 1), "f")
        mask[:, :math.ceil(h/s), :math.ceil(w/s)] = 1
        masks.append(mask)
    return pixels, masks, (w, h)


def iou(a, b):
    def area(x):
        return max(0, x[2]-x[0]) * max(0, x[3]-x[1])

    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.


def proposals(raw, size, channel):
    w, h = size
    heat = 1 / (1 + np.exp(-raw[..., channel]))
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(heat, 1), (3, 3))
    score = .35 if channel else .5
    peaks = (heat >= score) & (heat == neighbors.max((2, 3)))
    peaks[math.ceil(h/8):] = False
    peaks[:, math.ceil(w/8):] = False
    result = []
    for i, j in sorted(zip(*np.nonzero(peaks)), key=lambda ij: -heat[ij]):
        k = 2 * channel
        dx, dy = np.abs(raw[i, j, 2+k:4+k].astype(float)) / 2
        x, y = [j, i] + raw[i, j, 6+k:8+k].astype(float)
        box = np.clip(np.array([x-dx, y-dy, x+dx, y+dy]) / 64, 0, np.array([w, h]*2)/512)
        if any(iou(box, b) > .5 for b, _ in result):
            continue
        result.append((box, (i, j)))
        if len(result) == (32 if channel else 64):
            break
    return result


def windows(image, box):
    x, y, r, b = [v / 1000 * d for v, d in zip(box, image.size * 2)]
    crop = image.crop((math.floor(x), math.floor(y), math.ceil(r), math.ceil(b)))
    if not all(crop.size):
        return
    width = max(1, round(48 * crop.width / crop.height))
    strip = np.asarray(crop.resize((width, 48), Image.Resampling.BILINEAR), "f")
    # Match reference.Mirage.read's start and overlap conventions exactly.
    for start in range(0, max(1, width - 320 + 223), 224):
        window = np.full((1, 48, 320, 3), 127., "f")
        segment = strip[:, start:start+320]
        window[0, :, :segment.shape[1]] = segment
        lo = 12 if start else 0
        hi = math.ceil((width-start)/4) if start + 320 >= width else 68
        yield window / 127.5 - 1, slice(lo, hi)


def ctc(labels, alphabet):
    previous = 0
    text = []
    for label in labels:
        if label and label != previous:
            text.append(alphabet[label - 1])
        previous = label
    return "".join(text)


class Mirage:
    def __init__(self, folder, threads=4, describe=True):
        self.vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self.vision = Graph(folder / "vision.tflite", threads)
        self.reader = Graph(folder / "reader.tflite", threads)
        self.describe = describe
        if describe:
            self.cross = Graph(folder / "cross.tflite", threads)
            self.step = Graph(folder / "decode.tflite", threads)
            self.tables = np.load(folder / "engrams.npy", mmap_mode="r")
            self.scales = np.load(folder / "scales.npy") if self.tables.dtype == np.int8 else None

    def page(self, image):
        start = perf_counter()
        image = ImageOps.exif_transpose(image).convert("RGB")
        pixels, masks, size = letterbox(image)
        raw, cells, dense = self.vision(pixels, *masks)
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite detection output")
        texts = proposals(raw[0], size, 1)
        lines = []
        # Keep the reference's order of operations at half-pixel boundaries.
        scale = 512 / max(image.size)
        factors = [512 / scale / d * 1000 for d in image.size] * 2
        for b, _ in texts:
            box = [round(float(x * s)) for x, s in zip(b, factors)]
            labels = []
            for window, keep in windows(image, box):
                logits, = self.reader(window)
                if not np.isfinite(logits).all():
                    raise ValueError("Non-finite reader output")
                labels.extend(logits[keep].argmax(-1))
            lines.append(dict(box=box, string=ctc(labels, self.vocab["alphabet"])))
        result = dict(lines=lines, ocr_ms=round(1000 * (perf_counter() - start), 2))
        if self.describe:
            objects = proposals(raw[0], size, 0)
            result.update(generate(self, cells, dense[0], masks[-1].reshape(-1), objects, texts))
        result["total_ms"] = round(1000 * (perf_counter() - start), 2)
        return result


def slot_inputs(valid, objects, texts):
    pool = np.zeros((96, 256), "f")
    fourier = np.zeros((96, 64), "f")
    indices = np.zeros(96, np.int32)
    active = np.zeros(96, bool)
    centers = (np.arange(16) + .5) / 16
    for offset, boxes in ((0, objects), (64, texts)):
        for row, (b, (i, j)) in enumerate(boxes, offset):
            indices[row] = i * 64 + j
            active[row] = True
            angles = b.astype("f")[:, None] * (2. ** np.arange(8, dtype="f") * np.pi)
            fourier[row] = np.hstack([np.sin(angles), np.cos(angles)]).ravel()
            xs = (centers >= b[0]) & (centers <= b[2])
            ys = (centers >= b[1]) & (centers <= b[3])
            inside = (ys[:, None] & xs).ravel()
            ci = min(15, int((b[1]+b[3])*8)) * 16 + min(15, int((b[0]+b[2])*8))
            inside[ci] = True
            inside &= valid.astype(bool)
            if not inside.any():
                inside[ci] = True
            pool[row] = inside / inside.sum()
    return pool, fourier, indices, active


def engram_indices(tokens):
    indices = []
    for i in range(4):
        order = 2 + i//2
        if len(tokens) < order:
            indices.append(None)
            continue
        h = (0x9E3779B9 * (i+1)) & 0xffffffff
        for token in reversed(tokens[-order:]):
            h = ((h ^ token) * 0x01000193) & 0xffffffff
        indices.append((h ^ (h >> 15)) % 18432)
    return indices


def detokenize(ids, vocab):
    data = bytearray()
    for token in ids:
        if token >= 8203:
            ref = token - 8203
            piece = f"<obj{ref}>" if ref < 64 else f"<txt{ref-64}>"
        elif str(token) in vocab["byte_ids"]:
            data.append(vocab["byte_ids"][str(token)])
            continue
        else:
            piece = vocab["pieces"][token]
        data.extend(piece.encode())
    return data.decode(errors="replace")


def generate(model, cells, dense, valid, objects, texts):
    pool, fourier, indices, active = slot_inputs(valid, objects, texts)
    regions = np.hstack([dense.reshape(-1, 128)[indices], fourier])
    cross = model.cross(cells, pool, regions)
    step = model.step
    for i, value in enumerate(cross):
        step.set(f"cross_{i//2}_{'kv'[i%2]}", value)
    step.set("memory_mask", np.where(np.r_[valid, active], 0., -1e9).astype("f"))
    # The last attention key is always the current token. Older keys
    # occupy a contiguous prefix that grows by one after each invocation.
    mask = np.full(512, -1e9, "f")
    mask[-1] = 0
    # Taps use values three, six and nine steps back.
    history = np.zeros((2, 10, 512), "f")
    state = {k: step.engine.tensor(v) for k, v in step.inputs.items()
             if k.startswith(("keys_", "values_", "raw_"))}
    for view in state.values():
        view().fill(0)
    # Position zero is BOS. Force English next, then decode greedily.
    tokens = [2]
    freq = 100000. ** (-np.arange(24, dtype="f") / 24)
    for pos in range(512):
        step.set("token", np.array(tokens[-1:], np.int32))
        step.set("mask", mask)
        step.set("cos", np.cos(pos * freq))
        step.set("sin", np.sin(pos * freq))
        rows = np.zeros((2, 4, 128), "f")
        for j, index in enumerate(engram_indices(tokens)):
            if index is not None:
                rows[:, j] = model.tables[:, j, index]
                if model.scales is not None:
                    scales = model.scales[:, j, index]
                    groups = rows[:, j].reshape(2, 2, 64)
                    groups *= scales[..., None]
        for site, layer in enumerate((3, 7)):
            step.set(f"engram_{layer}", rows[site].reshape(1, 512))
            step.set(f"history_{layer}", history[site, [(pos-d) % 10 for d in (3, 6, 9)]])
        step.engine.invoke()
        updates = iter(step.engine.get_tensor(i) for i in step.outputs)
        logits = next(updates)[0]
        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite decoder logits at position {pos}")
        logits[8192:8203] = -np.inf
        logits[8203:][~active] = -np.inf
        token = int(logits.argmax()) if pos else 8192
        if token == 1:
            break
        tokens.append(token)
        if pos == 511:
            break
        for i in range(8):
            if i in (3, 7):
                history[i//4, pos % 10] = next(updates)[0]
            for key in "qkv":
                raw = state[f"raw_{i}_{key}"]()
                raw[1] = raw[0]
                raw[0] = next(updates)[0]
                del raw
            for key in ("keys", "values"):
                state[f"{key}_{i}"]()[:, pos] = next(updates)
        mask[pos] = 0
    ids = tokens[2:]
    return dict(ids=ids, eos=token == 1, description=detokenize(ids, model.vocab))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ocr-only", action="store_true", help="skip the separate scene decoder")
    args = parser.parse_args()
    model = Mirage(args.folder, args.threads, not args.ocr_only)
    for path in args.images:
        with Image.open(path) as image:
            print(json.dumps(dict(image=str(path), **model.page(image)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

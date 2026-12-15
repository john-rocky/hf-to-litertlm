"""Run the document graphs sequentially on CPU, one page per inference."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
WIDTH, HEIGHT = 1024, 1280


def geometry(width, height):
    w, h = width, height
    if h > HEIGHT:
        w, h = int(HEIGHT * (width / height)), HEIGHT
    if w > WIDTH:
        w, h = WIDTH, int(WIDTH / (width / height))
    if not min(w, h):
        raise ValueError("Page too narrow or short to resize")
    return w, h, (WIDTH - w) // 2, (HEIGHT - h) // 2


def pixels(image):
    w, h, left, top = geometry(*image.size)
    page = Image.new("RGB", (WIDTH, HEIGHT), "white")
    page.paste(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), (left, top))
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    x = (np.asarray(page, np.float32) / 255 - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def parse(layout, size):
    w, h, left, top = geometry(*size)
    width, height = size
    blocks = []
    pair = r"<x_(\d+(?:\.\d+)?)><y_(\d+(?:\.\d+)?)>"
    for x1, y1, text, x2, y2, label in re.findall(pair + "(.*?)" + pair + "<class_([^>]+)>", layout, re.S):
        box = [max(0, min(bound, (float(v) * canvas - pad) * bound / resized))
               for v, canvas, pad, bound, resized in zip(
                   (x1, y1, x2, y2), (WIDTH, HEIGHT) * 2, (left, top) * 2, (width, height) * 2, (w, h) * 2)]
        blocks.append(dict(label="Formula" if label == "Inline-formula" else label, box=box, text=text))
    return blocks


def load(path, threads):
    from ai_edge_litert.interpreter import Interpreter

    model = Interpreter(model_path=str(path), num_threads=threads)
    model.allocate_tensors()
    return model


def apply(path, x, threads):
    model = load(path, threads)
    model.set_tensor(model.get_input_details()[0]["index"], x)
    model.invoke()
    return [model.get_tensor(o["index"]) for o in model.get_output_details()]


def vision(folder, x, threads):
    for first in range(0, 32, 4):
        x, = apply(folder / f"vision_encoder_{first:02}.tflite", x, threads)
    page, = apply(folder / "vision_adapter.tflite", x, threads)
    return page


def next_id(scores, ids):
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite decoder logits")
    seen = np.unique(ids)
    s = scores[seen]
    scores[seen] = np.where(s < 0, s * 1.1, s / 1.1)
    return int(scores.argmax())


def generate(folder, page, threads, prompt):
    cross = apply(folder / "cross.tflite", page, threads)
    step = load(folder / "decode.tflite", threads)
    inputs = {v["name"]: v["index"] for v in step.get_input_details()}
    outputs = [v["index"] for v in step.get_output_details()]
    slots = []
    for i in range(10):
        for key in ("k", "v"):
            step.set_tensor(inputs[f"cross_{i}_{key}"], cross[len(slots)])
            slot = step.tensor(inputs[f"self_{i}_{key}"])
            slot().fill(0)
            slots.append(slot)
    del cross
    mask = step.tensor(inputs["mask"])
    mask().fill(-1e9)
    mask()[..., -1] = 0
    capacity = mask().shape[-1]
    ids = list(prompt)
    for pos in range(capacity):
        step.set_tensor(inputs["token"], np.array([ids[pos]], np.int32))
        step.invoke()
        if pos >= len(prompt) - 1:
            token = next_id(step.get_tensor(outputs[0])[0], ids)
            ids.append(token)
            if token == 2:
                break
        if pos + 1 < capacity:
            for slot, out in zip(slots, outputs[1:], strict=True):
                slot()[:, pos:pos+1] = step.tensor(out)()
            mask()[..., pos] = 0
    return ids


def document(folder, image, threads=4):
    start = time.perf_counter()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    # The saved tokenizer enables fixed-length padding. Generation starts
    # with just the six control tokens, as in the NVIDIA processor.
    tokenizer.no_padding()
    prompt = tokenizer.encode(PROMPT, add_special_tokens=False).ids
    page = vision(folder, pixels(image), threads)
    end_vision = time.perf_counter()
    ids = generate(folder, page, threads, prompt)
    layout = tokenizer.decode(ids, skip_special_tokens=True)
    blocks = parse(layout, image.size)
    return dict(size=image.size, ids=ids, eos=ids[-1] == 2, layout=layout, blocks=blocks,
                text="\n".join(b["text"] for b in blocks), encoder_s=end_vision-start,
                seconds=time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = document(args.folder, image, args.threads)
    print(json.dumps(result, ensure_ascii=False))
    if not result["eos"] or not result["blocks"]:
        raise SystemExit(1)

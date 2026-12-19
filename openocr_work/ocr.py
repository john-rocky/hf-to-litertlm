"""Image to lines with LiteRT. All neural network computation is in the files."""

import argparse
import json
from pathlib import Path

import cv2
import helpers as H
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

cv2.setNumThreads(1)

REC_INPUTS = [
    "rgb",
    "mask2",
    "mask4",
    *(f"{key}{stage}" for stage in (1, 2) for key in ("positions", "inverse", "local", "lines")),
    "pool",
]


def prepare(rgb, shape):
    h, w = rgb.shape[:2]
    Ht, W = shape
    ratio = min(Ht / h, W / w)
    nh, nw = max(1, round(h * ratio)), max(1, round(w * ratio))
    x = np.zeros((1, Ht, W, 3), np.float32)
    content = x[0, :nh, :nw]
    content[:] = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    content -= H.MEAN
    content /= H.STD
    return x, np.float32([nw / w, nh / h]), (nh, nw)


def decode(y, scale, hw, basis, config):
    stride = config["stride"]
    n = basis.shape[0]
    with np.errstate(over="ignore"):
        conf = 1 / (1 + np.exp(-y[0, :, :, :2]))
    conf = conf[:, :, 0] * conf[:, :, 1]
    conf[(hw[0] + stride - 1) // stride :] = 0
    conf[:, (hw[1] + stride - 1) // stride :] = 0
    iy, ix = np.nonzero(conf > config["score_threshold"])
    scores = conf[iy, ix]
    if len(scores) > config["max_candidates"]:
        k = np.argsort(-scores, kind="stable")[: config["max_candidates"]]
        iy, ix, scores = iy[k], ix[k], scores[k]
    if not len(scores):
        return dict(polygons=np.empty((0, 2 * n), np.float32), scores=scores)
    p = (y[0, iy, ix, 2 : 2 + n] @ basis).reshape(-1, n, 2)
    p += np.stack([ix, iy], 1).astype(np.float32)[:, None, :]
    p *= stride
    lo, hi = p.min(1), p.max(1)
    k = H._nms_numpy(np.concatenate([lo, hi], axis=1), scores, config["nms_threshold"])
    k = k[np.all(hi[k] - lo[k] >= config["min_box_side"], axis=1)]
    p = np.clip(p[k], 0, np.float32(hw[::-1]) - 1) / scale
    return dict(polygons=p.reshape(-1, 2 * n), scores=scores[k])


def regions(raw, shape):
    out = []
    for p, s in zip(raw["polygons"], raw["scores"]):
        q = H.polygon_to_quad(p, shape)
        if q is not None:
            out.append(dict(polygon=p, quad=q, det_score=float(s)))
    return sorted(out, key=lambda r: tuple(r["quad"][0, ::-1]))


def crop(rgb, rows):
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    return [H.get_rotate_crop_image(bgr, np.float32(r["quad"])) for r in rows]


def batches(crops):
    # First-fit decreasing by pixel width, with 12 pixels between crops.
    # Spatial masks follow the stem and local blocks and guard downsampling.
    # Attention uses line IDs and pooling gives padding zero weight.
    images = []
    for c in crops:
        if min(c.shape[:2]) < 2:
            c = np.full((4, 4, 3), 255, np.uint8)
        images.append(Image.fromarray(c[:, :, ::-1]))
    sizes = [H.recognition_shape(im) for im in images]
    bins = []
    for i in sorted(range(len(images)), key=lambda i: -sizes[i][1]):
        h, w = sizes[i]
        for b in bins:
            if b[0] + w <= 640 and b[1] + h * w <= 32 * 640:
                break
        else:
            b = [0, 0, []]
            bins.append(b)
        b[2].append((i, b[0], h, w))
        b[0] += w + 12
        b[1] += h * w
    for _, _, batch in bins:
        x = np.zeros((1, 64, 640, 3), np.float32)
        mask = np.zeros((1, 32, 320, 1), np.float32)
        for i, left, h, w in batch:
            z = x[0, :h, left : left + w]
            z[:] = np.asarray(images[i].resize((w, h), Image.BICUBIC))
            z /= 255
            z -= 0.5
            z /= 0.5
            mask[0, : h // 2, left // 2 : (left + w) // 2] = 1
        args = [x, mask, mask[:, ::2, ::2]]
        pool = np.zeros((1, 8, 160, 1), np.float32)
        for height, stride in [(16, 4), (8, 8)]:
            count = height * 80
            positions, inv, local, ids = [np.zeros(n, np.int32) for n in (count, count * 2, count, count)]
            cursor = 0
            for i, left, h, w in batch:
                hh, ww = h // stride, w // 4
                ij = (np.arange(hh)[:, None] * 160 + np.arange(ww)).ravel()
                sl = slice(cursor, cursor + len(ij))
                positions[sl] = ij + left // 4
                inv[positions[sl]] = np.arange(cursor, cursor + len(ij))
                local[sl] = ij
                ids[sl] = i + 1
                cursor += len(ij)
                if stride == 8:
                    pool[0, :hh, left // 4 : left // 4 + ww] = 1 / hh
            args.extend([positions, inv, local, ids])
        yield batch, dict(zip(REC_INPUTS, args + [pool], strict=True))


def read_strip(probs, batch, chars):
    result = []
    for _, left, _, w in batch:
        row = probs[:, left // 4 : (left + w) // 4]
        texts, scores = H.decode_ctc(row.argmax(-1), row.max(-1), chars)
        result.append((H._clean(texts[0], scores[0]), scores[0]))
    return result


def run(runner, inputs):
    (result,) = runner(**inputs).values()
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite LiteRT output")
    return result


class OCR:
    def __init__(self, folder, threads=4):
        folder = Path(folder)
        self.config = json.loads((folder / "ocr.json").read_text())
        self.chars = json.loads((folder / "characters.json").read_text())
        self.basis = np.load(folder / "basis.npy")
        self.det = Interpreter(model_path=str(folder / "det.tflite"), num_threads=threads)
        rec = Interpreter(model_path=str(folder / "rec.tflite"), num_threads=threads)
        self.rec = rec.get_signature_runner("ctc")

    def detect(self, rgb, profile, observe=None):
        x, scale, hw = prepare(rgb, self.config["shapes"][profile])
        inputs = dict(rgb=x)
        y = run(self.det.get_signature_runner(profile), inputs)
        raw = decode(y, scale, hw, self.basis, self.config["decode"])
        boxes = regions(raw, rgb.shape)
        if observe:
            observe(inputs, y, dict(scale=scale, hw=hw, shape=rgb.shape, count=len(boxes)))
        return boxes

    def recognize(self, crops, observe=None):
        out = [None] * len(crops)
        for batch, inputs in batches(crops):
            probs = run(self.rec, inputs)
            lines = read_strip(probs, batch, self.chars)
            if observe and any(text.strip() for text, _ in lines):
                observe(inputs, probs, dict(batch=batch, count=len(lines)))
            for (i, *_), item in zip(batch, lines, strict=True):
                out[i] = item
        return out

    def __call__(self, image, profile=None):
        rgb = H._read(image, "rgb")
        rows = self.detect(rgb, profile or self.config["default"])
        for r, (txt, s) in zip(rows, self.recognize(crop(rgb, rows)), strict=True):
            r.update(text=txt, rec_score=s)
        return dict(text=[r["text"] for r in rows], regions=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--profile", choices=["scene", "document", "full"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", action="store_true")
    a = parser.parse_args()
    ocr = OCR(a.folder, a.threads)
    for image in a.images:
        result = ocr(image, a.profile)
        print(
            json.dumps(
                dict(image=image, **result), ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()
            )
            if a.json
            else "\n".join(result["text"])
        )

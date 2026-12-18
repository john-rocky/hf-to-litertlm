"""Adapted from Waraqa src/waraqa/ocr.py (Apache-2.0, see NOTICE).

Single-line crop with the default contrast and thin-stroke settings.
"""
import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)


def scale_to_height(gray: np.ndarray, line_height: int, max_width: int) -> np.ndarray:
    h, w = gray.shape
    new_width = max(8, min(max_width, round(w * line_height / h)))
    interp = cv2.INTER_CUBIC if h < line_height else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_width, line_height), interpolation=interp)
    return 1.0 - resized.astype(np.float32) / 255.0


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent images (RGBA, LA, PA, RGBa, or transparent palette/key) onto white."""
    has_alpha = image.mode in ("RGBA", "LA", "PA", "RGBa") or (
        image.mode in ("P", "RGB", "L") and "transparency" in image.info
    )
    if not has_alpha:
        return image
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(bg, rgba)
    return composited.convert("L") if image.mode == "LA" else composited.convert("RGB")


def to_luma_image(image: Image.Image) -> Image.Image:
    """Convert any PIL image (including 16-bit grayscale and transparent images) cleanly to 8-bit ``L``."""
    image = flatten_alpha(image)
    if image.mode.startswith("I;16"):
        arr = np.asarray(image, dtype=np.float32)
        return Image.fromarray(np.clip(np.rint(arr / 257.0), 0, 255).astype(np.uint8), mode="L")
    if image.mode == "I":
        arr = np.asarray(image, dtype=np.float32)
        hi = float(arr.max()) if arr.size else 0.0
        lo = float(arr.min()) if arr.size else 0.0
        if hi > 255.0:
            arr = arr / 257.0 if lo >= 0.0 and hi <= 65535.0 else (arr - lo) * (255.0 / max(1.0, hi - lo))
        return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")
    if image.mode == "F":
        arr = np.asarray(image, dtype=np.float32)
        if arr.size:
            lo, hi = float(arr.min()), float(arr.max())
            if lo >= 0.0 and hi <= 1.0:
                arr = arr * 255.0
            elif hi > 255.0 or lo < 0.0:
                arr = (arr - lo) * (255.0 / max(1e-6, hi - lo))
        return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")
    return image.convert("L")


def _paper(gray: np.ndarray) -> np.ndarray:
    """The paper without text: wide morphological closing and blur."""
    k = max(3, (min(gray.shape) // 3) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.blur(paper, (k, k))


def _stretch(gray: np.ndarray) -> np.ndarray:
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    if hi - lo < 25:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _is_dark(gray: np.ndarray) -> bool:
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    return hi - lo >= 25 and (gray > (lo + hi) / 2).mean() < 0.5


def normalize_contrast(gray: np.ndarray, gentle: bool = False) -> np.ndarray:
    """Dark text on light paper: invert dark mode, flatten uneven paper, stretch faint print."""
    if min(gray.shape) < 4:
        return gray
    if _is_dark(gray):
        gray = 255 - gray
    if min(gray.shape) >= 8:
        paper = _paper(gray)
        p_lo, p_hi = (float(v) for v in np.percentile(paper, (5, 95)))
        if not gentle or p_hi - p_lo > 40:
            flat = gray.astype(np.float32) / np.maximum(paper.astype(np.float32), 1) * 255
            gray = np.clip(flat, 0, 255).astype(np.uint8)
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    if not gentle or hi - lo < 100:
        gray = _stretch(gray)
    return gray


def _preserve_thin_strokes(raw_ink: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Keep components of ``raw_ink`` connected to ``seeds`` plus thin isolated strokes (not 1–3px speckles)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw_ink.astype(np.uint8), connectivity=8)
    if n <= 1:
        return seeds
    keep = np.zeros(n, bool)
    keep[np.unique(labels[seeds & raw_ink])] = True
    for comp_id in range(1, n):
        if keep[comp_id]:
            continue
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area >= 4 and (w >= 4 or h >= 4):
            keep[comp_id] = True
    keep[0] = False
    out = keep[labels] | seeds
    if out.mean() > 0.3 and out.sum() > 3 * max(1, int(seeds.sum())):
        return _joined(raw_ink, seeds) if seeds.any() else out
    return out


def _joined(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Parts of ``mask`` connected to a seed pixel; falls back to ``seeds`` if it would flood the image."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return seeds
    keep = np.zeros(n, bool)
    keep[np.unique(labels[seeds & mask])] = True
    keep[0] = False
    out = keep[labels] | seeds
    if out.mean() > 0.3 and out.sum() > 3 * max(1, seeds.sum()):
        return seeds
    return out


def text_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    """Row ranges [top, bottom) holding text lines, attaching nearby dots and Arabic harakat to their line."""
    h, w = ink.shape
    rows = ink.sum(axis=1) > max(1, 0.003 * w)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    if not runs:
        return []
    tallest = max(b - a for a, b in runs)
    joined = [list(runs[0])]
    for a, b in runs[1:]:
        if a - joined[-1][1] <= max(1, 0.18 * tallest):
            joined[-1][1] = b
        else:
            joined.append([a, b])
    runs = [(a, b) for a, b in joined]
    tallest = max(b - a for a, b in runs)
    bands = [[a, b] for a, b in runs if b - a >= 0.4 * tallest]
    lines = []
    for a, b in sorted((r for r in runs if r[1] - r[0] < 0.4 * tallest), key=lambda r: r[0] - r[1]):
        near = min(bands, key=lambda r: max(a - r[1], r[0] - b))
        if max(a - near[1], near[0] - b) <= 0.55 * (near[1] - near[0]):  # dots, shadda, stacked harakat
            near[0], near[1] = min(near[0], a), max(near[1], b)
        elif b - a >= 0.25 * tallest:
            lines.append([a, b])
    bands += lines
    bands.sort()
    full = [r for r in bands if not ((r[0] == 0 or r[1] == h) and r[1] - r[0] < 0.75 * tallest)]
    return [(a, b) for a, b in (full or bands)]


def crop_line(gray: np.ndarray) -> np.ndarray:
    g, read = normalize_contrast(gray), normalize_contrast(gray, gentle=True)
    if min(g.shape) < 4 or int(g.max()) - int(g.min()) < 25:
        return read
    blurred = g if min(g.shape) < 36 else cv2.medianBlur(g, 3)
    if int(blurred.max()) - int(blurred.min()) < 25:
        blurred = g
    otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    lo, hi = float(blurred.min()), float(np.percentile(blurred, 99))
    strict, loose = min(otsu, lo + 0.5 * (hi - lo)), min(otsu, lo + 0.8 * (hi - lo))
    ink = blurred <= strict
    ink = _preserve_thin_strokes(g <= strict, ink)
    soft = _joined(g <= loose, ink)
    bands = text_bands(ink)
    if not bands:
        return read
    top, bottom = max(bands, key=lambda r: r[1] - r[0])
    height, width = g.shape
    cols = np.flatnonzero(ink[top:bottom].any(axis=0))
    if len(cols) == 0:
        return read
    th = bottom - top
    up = 0
    down = height
    grow = max(1, round(0.35 * th))
    left, right = cols[0], cols[-1] + 1
    need = max(1, 0.003 * (right - left))
    t, b = top, bottom
    while t > max(up, top - grow) and soft[t - 1, left:right].sum() >= need:
        t -= 1
    while b < min(down, bottom + grow) and soft[b, left:right].sum() >= need:
        b += 1
    while left > max(0, cols[0] - grow) and soft[t:b, left - 1].any():
        left -= 1
    while right < min(width, cols[-1] + 1 + grow) and soft[t:b, right].any():
        right += 1
    th = b - t
    pv, ph = max(2, round(0.2 * th)), max(2, round(0.4 * th))
    y0_want, y1_want = t - pv, b + pv
    x0_want, x1_want = left - ph, right + ph
    y0, y1 = max(up, y0_want), min(down, y1_want)
    x0, x1 = max(0, x0_want), min(width, x1_want)
    crop = read[y0:y1, x0:x1]
    # Pad with paper color if ink sits right against the image edge (matches training margins)
    pad_t = max(0, y0 - y0_want)
    pad_b = max(0, y1_want - y1)
    pad_l = max(0, x0 - x0_want)
    pad_r = max(0, x1_want - x1)
    if crop.size and (pad_t or pad_b or pad_l or pad_r):
        paper = int(np.percentile(crop, 90))
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=paper)
    return crop


def prepare(path, spec, signature=None):
    with Image.open(path) as source:
        gray = crop_line(np.asarray(to_luma_image(source)))
    height = spec["line_height"]
    pixels = scale_to_height(gray, height, spec["max_width"])
    width = pixels.shape[1]
    # Prefer room for the training margin of 16 paper columns.
    shapes = spec["signatures"]
    key = signature or ("line" if "line" in shapes and width + 16 <= shapes["line"][-1] else "long_line")
    image = np.zeros(shapes[key], np.float32)
    image[0, 0, :, :width] = pixels
    return key, dict(image=image, width=np.array([width], np.int32))

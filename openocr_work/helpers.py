"""Selected and adapted Apache-2.0 host functions from the OpenOCRv2 detector
and CTC modeling modules at e315659c76f611c02b1062e11cc95d4d71aab605.
"""

import cv2
import numpy as np


def _nms_numpy(boxes, scores, iou_threshold):
    lower, upper = boxes[:, :2], boxes[:, 2:]
    size = np.maximum(upper - lower, 0)
    area = size[:, 0] * size[:, 1]
    order = np.argsort(-scores, kind="stable")
    threshold = boxes.dtype.type(iou_threshold)
    keep = np.empty(len(order), dtype=np.int64)
    count = 0
    while order.size:
        first, rest = order[0], order[1:]
        keep[count] = first
        count += 1
        if not rest.size:
            break
        common = np.maximum(np.minimum(upper[rest], upper[first]) - np.maximum(lower[rest], lower[first]), 0)
        inter = common[:, 0] * common[:, 1]
        union = area[rest] + area[first] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= threshold]
    return keep[:count]


def polygon_to_quad(polygon, image_shape):
    """Return TL/TR/BR/BL float32 corners compatible with OpenOCR's cropper.

    Uses OpenOCR's minAreaRect corner convention (sort by x, then split into
    left/right pairs), without the int16 coordinate limit.
    """
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2).copy()
    height, width = image_shape[:2]
    if len(points) < 3 or not np.isfinite(points).all() or min(height, width) < 2:
        return None
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    rect = cv2.minAreaRect(points)
    if min(rect[1]) < 2:
        return None
    corners = cv2.boxPoints(rect)
    corners = corners[np.argsort(corners[:, 0], kind="stable")]
    left = corners[:2][np.argsort(corners[:2, 1], kind="stable")]
    right = corners[2:][np.argsort(corners[2:, 1], kind="stable")]
    quad = np.asarray([left[0], right[0], right[1], left[1]], dtype=np.float32)
    quad[:, 0] = np.clip(quad[:, 0], 0, width - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, height - 1)
    crop_width = max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[2] - quad[3]))
    crop_height = max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2]))
    if min(crop_width, crop_height) < 2 or abs(cv2.contourArea(quad)) < 1:
        return None
    return quad


def get_rotate_crop_image(img, points):
    """Four-point perspective crop, identical to the frozen OpenOCR cropper.

    Tall crops (height / width >= 1.5) are rotated 90 degrees so vertical text
    is fed horizontally; dropping that step costs accuracy on vertical samples.
    """
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    img_crop_width = int(max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3])))
    img_crop_height = int(max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2])))
    pts_std = np.float32(
        [
            [0, 0],
            [img_crop_width, 0],
            [img_crop_width, img_crop_height],
            [0, img_crop_height],
        ]
    )
    matrix = cv2.getPerspectiveTransform(points, pts_std)
    cropped = cv2.warpPerspective(
        img,
        matrix,
        (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    height, width = cropped.shape[0:2]
    if width and height * 1.0 / width >= 1.5:
        cropped = np.rot90(cropped)
    return cropped


def _read(image, color):
    from PIL import Image, ImageOps

    def _to_rgb(im):
        """Composite alpha over white, apply EXIF orientation, return RGB."""
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or "A" in im.mode:
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
        elif im.mode == "P":
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im).convert("RGB")
        else:
            im = im.convert("RGB")
        return im

    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        if color == "bgr":
            return np.ascontiguousarray(image[:, :, ::-1])
        return np.ascontiguousarray(image)
    if isinstance(image, (bytes, bytearray)):
        import io

        with Image.open(io.BytesIO(image)) as im:
            return np.asarray(_to_rgb(im))
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        with Image.open(image) as im:
            return np.asarray(_to_rgb(im))
    return np.asarray(_to_rgb(image))


def _collapse_repeats(text, min_run=4, max_period=3, min_total=8):
    """Keep one copy of the longest qualifying repeated suffix.

    By default a unit of up to three characters must repeat at least four
    times, covering at least eight characters and 60% of the text.
    """
    length = len(text)
    if length < min_run:
        return text
    best = None
    for period in range(1, max_period + 1):
        if length < period * min_run:
            continue
        unit = text[-period:]
        count, pos = 0, length
        while pos - period >= 0 and text[pos - period : pos] == unit:
            count += 1
            pos -= period
        if count >= min_run and count * period >= min_total and count * period >= 0.6 * length:
            if best is None or count * period > best[2]:
                best = (pos, unit, count * period)
    if best is None:
        return text
    pos, unit, _run = best
    return text[:pos] + unit


def _junk(text, score):
    """True for output that should not become a label.

    Empty or collapsed-to-nothing text always goes.  A run of bare symbols is
    dropped only when the model is unsure -- a confident ``(c)`` or ``#1`` is
    real content.
    """
    stripped = text.strip()
    if not stripped:
        return True
    if score is not None and not np.isnan(score) and score < 0.5:
        if not any(character.isalnum() for character in stripped):
            return True
    return False


def _clean(raw, score):
    """Fold degenerate loops and drop output that cannot be a label.

    Folding keeps the content: dropping a box loses a line the annotator cannot
    recover, whereas a folded one they can fix.  Only a loop that collapses to a
    single character (``********`` -> ``*``) is thrown away, and a bare symbol run is
    dropped only when the model is unsure.
    """
    collapsed = _collapse_repeats(raw)
    text = collapsed.strip()
    if collapsed != raw and len(text) < 2:
        return ""
    return "" if _junk(collapsed, score) else collapsed


def decode_ctc(tokens, probabilities, characters):
    """Greedy CTC collapse. ``tokens``/``probabilities`` are [B, T] arrays."""
    texts, scores = [], []
    for row, values in zip(tokens, probabilities):
        row = np.asarray(row)
        keep = row != 0
        keep[1:] &= row[1:] != row[:-1]
        texts.append("".join(characters[int(t)] for t in row[keep]))
        scores.append(float(np.asarray(values)[keep].mean()) if keep.any() else 0.0)
    return texts, scores


RECOGNITION_PREPROCESS = {
    "base_shape": [[64, 64], [96, 48], [112, 40], [128, 32]],
    "base_h": 32,
    "ceil": False,
    "max_ratio": 20,
}


def recognition_shape(image, config=None):
    """Pick the ladder size for one crop (h, w)."""
    config = RECOGNITION_PREPROCESS if config is None else config
    width, height = image.size
    ratio = (int(width / height) + 1) if config.get("ceil", False) else max(1, round(width / height))
    ratio = min(ratio, config["max_ratio"])
    if ratio <= len(config["base_shape"]):
        # The ladder stores (width, height) pairs, e.g. [128, 32].
        width, height = config["base_shape"][ratio - 1]
    else:
        width, height = config["base_h"] * ratio, config["base_h"]
    return height, width


MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)

STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

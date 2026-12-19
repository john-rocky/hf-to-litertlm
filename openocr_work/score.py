"""One-to-one crop boxes, same-crop CER and strict ordered-line comparisons."""

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment
from shapely import Polygon


def match(ref, lite):
    a, b = ([Polygon(r["quad"]).buffer(0) for r in page] for page in (ref, lite))
    iou = np.zeros((len(a), len(b)))
    bounds = [p.bounds for p in b]
    for i, x in enumerate(a):
        left, top, right, bottom = x.bounds
        for j, (l, t, r, d) in enumerate(bounds):
            if left >= r or l >= right or top >= d or t >= bottom:
                continue
            y = b[j]
            inter = x.intersection(y).area
            union = x.area + y.area - inter
            if union > 0:
                iou[i, j] = inter / union
    # Maximize the number above the threshold, then maximize total IoU.
    pairs = linear_sum_assignment((iou >= 0.9) * (1 + min(len(a), len(b))) + iou, maximize=True)
    return int(np.count_nonzero(iou[pairs] >= 0.9))


def errors(expected, actual):
    edits = sum(Levenshtein.distance(x, y) for x, y in zip(expected, actual, strict=True))
    chars = sum(map(len, expected))
    return dict(edits=edits, chars=chars, cer=edits / max(chars, 1))


def page_error(page, lines):
    return errors([" ".join(page["units"])], [" ".join(lines)])


def combined(rows):
    edits = sum(r["edits"] for r in rows)
    chars = sum(r["chars"] for r in rows)
    return dict(edits=edits, chars=chars, cer=edits / max(chars, 1))


def summary(rows, accuracy_pages):
    matched = sum(r["matched"] for r in rows)
    ref = sum(r["ref_boxes"] for r in rows)
    lite = sum(r["lite_boxes"] for r in rows)
    total = max(ref, lite)
    exact = sum(r["exact"] for r in rows)
    same_crop = combined([r["same_crop"] for r in rows])
    passed = (
        total > 0
        and matched * 100 >= 95 * total
        and same_crop["chars"] > 0
        and same_crop["edits"] * 100 <= same_crop["chars"]
        and exact * 10 >= 9 * len(rows)
    )
    return dict(
        passed=passed,
        matched=matched,
        ref_boxes=ref,
        lite_boxes=lite,
        total=total,
        box_rate=matched / max(total, 1),
        same_crop=same_crop,
        exact=exact,
        pages=len(rows),
        exact_rate=exact / len(rows),
        truth=combined([r["truth"] for r in rows if r["file"] in accuracy_pages]),
    )

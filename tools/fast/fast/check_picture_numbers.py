"""The half-precision decision uses the actual packed operators and the source checkpoint."""
import math
from dataclasses import replace

import numpy as np

from . import check_dots_eye, check_pictures, check_qwen_eye, dots_eye, qwen_eye
from .container import Source
from .errors import Refused
from .old_graph import Model
from .picture_numbers import ACCUM, HALF, LIMIT, HalfSums, Replay, half


def samples(c):
    height = math.isqrt(c.cells)
    width = c.cells // height
    rows, cols = 2*c.patch*height, 2*c.patch*width
    rng = np.random.default_rng(42)
    # A page of 3 by 5 type with one pixel between letters and two between lines.
    alphabet = np.array([[7, 4, 6, 4, 7], [5, 5, 7, 5, 5], [2, 5, 7, 5, 5], [7, 2, 2, 2, 2],
                         [6, 5, 6, 5, 5], [4, 4, 4, 4, 7], [7, 5, 5, 5, 7], [0, 0, 0, 0, 0]])
    y, x = np.indices((rows, cols))
    letters = rng.integers(len(alphabet), size=(rows//7+1, cols//4+1))
    ink = alphabet[letters[y//7, x//4], np.minimum(y % 7, 4)]
    black = ((ink >> (3 - x % 4)) & 1).astype(bool) & (y % 7 < 5)
    page = np.repeat(np.where(black, 0, 255).astype("u1")[..., None], 3, axis=2)
    yield "small print", page
    # Correlated colour and luminance on several spatial scales.
    photo = np.full(page.shape, 127., "f4")
    for size, strength in ((32, 46), (8, 26), (2, 15), (1, 7)):
        field = rng.normal(0, strength, (rows//size+1, cols//size+1, 4)).astype("f4")
        photo += (field[..., :3] * .6 + field[..., 3:])[y//size, x//size]
    yield "photo", photo.clip(0, 255).astype("u1")
    # Exercise masked scores even when the chosen grid fills the signature.
    yield "black", np.zeros_like(page[:max(1, height-1) * 2*c.patch])
    yield "white", np.full_like(page, 255)
    yield "edge", np.repeat(np.where(x*rows >= y*cols, 255, 0).astype("u1")[..., None], 3, axis=2)


def precision(c):
    return ACCUM if ACCUM in c.forms else HALF


def refuse(label, reason, form):
    raise Refused(f"Leave out --form {form} because {label} {reason}.")


def safe(trace, label, form=HALF):
    for name, value in trace.ranges.items():
        if not value < LIMIT:
            refuse(label, f"reaches {value:.5g} at {name} (limit {LIMIT:g})", form)


def cells(c, features, height, width):
    rows = features.reshape(c.slots, -1)
    if isinstance(c, qwen_eye.Vision):
        return rows[:height*width, :c.width - c.tail]
    lines = rows[:height*(width+1)].reshape(height, width+1, c.text)
    return lines[:, :-1].reshape(-1, c.text)


def check_rows(c, packed, result, height, width, label, form=HALF):
    """The runtime uses the mask to select rows, including the end of each line."""
    qwen = isinstance(c, qwen_eye.Vision)
    length = height*(width if qwen else width+1)
    if not np.array_equal(result["mask"], np.arange(c.slots)[None] < length):
        refuse(label, "changes the picture mask", form)
    small = result["features"]
    if qwen:
        vectors = c.width - c.tail
        if not np.array_equal(small[..., vectors:], packed[..., vectors:]):
            refuse(label, "changes the token positions", form)
    else:
        marks = slice(width, length, width+1)
        expected = half(packed.reshape(c.slots, c.text)[marks])
        if not np.array_equal(small.reshape(c.slots, c.text)[marks], expected):
            refuse(label, "changes the picture marks", form)


def errors(c, original, packed, narrow, label):
    """Check each cell, and every DeepStack vector separately, before taking maxima."""
    def lengths(delta):
        return np.linalg.norm(delta.reshape(len(original), -1, c.text), axis=-1)

    size = np.maximum(lengths(original), 1e-12)
    weights = lengths(packed - original) / size
    extra = lengths(narrow - packed) / size
    bad = ~(extra <= 2 * weights)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        refuse(label, f"cell {i} vector {j} changes by {extra[i,j]:.4g} in half precision against {weights[i,j]:.4g} from weights", precision(c))
    return float(weights.max()), float(extra.max())


def factor(value, squared=False, form=HALF):
    if not np.isfinite(value):
        refuse("the encoder", "has a nonfinite intermediate", form)
    divisor = 1
    while value >= LIMIT:
        divisor *= 2
        value /= 4 if squared else 2
    return divisor


def fit(c, path):
    """Choose one coordinate system for all signatures, before checking the final bytes."""
    model = Model(Source(path))
    form = precision(c)
    state = projector = gate = 1
    for name, size in c.graphs():
        signature = model.signature(name)
        for _, rgb in samples(size):
            h, w = (n // (2*size.patch) for n in rgb.shape[:2])
            images, xy = check_pictures.inputs(size, rgb, h, w)
            single = Replay()
            single.run(signature, images=images, positions_xy=xy)
            squares = single.squares
            if not isinstance(size, qwen_eye.Vision):
                # The first norm precedes the state. The projector follows the
                # row selector, whose nonzero coefficient can absorb a second factor.
                projector = max(projector, factor(squares[-1], True, form))
                squares = squares[1:-1]
                last = f"vision_tower.transformer.layers.{c.layers - 1}.feed_forward.down_proj.weight"
                gate = max(gate, factor(single.linear_inputs[last], form=form))
                # The last residual must fit before the selector too.
                state = max(state, factor(math.sqrt(single.squares[-1]), form=form))
            state = max(state, factor(max(squares), True, form))
    if isinstance(c, qwen_eye.Vision):
        return replace(c, divisor=state)
    return replace(c, divisor=state, route=max(1, projector // state), up_divisor=gate)


def verify(c, weights, path):
    """Accept only a finished encoder that clears both thresholds on every picture."""
    model = Model(Source(path))
    results = []
    for name, size in c.graphs():
        signature = model.signature(name)
        for what, rgb in samples(size):
            h, w = (n // (2*size.patch) for n in rgb.shape[:2])
            label = f"{what} in {size.cells} cells"
            images, xy = check_pictures.inputs(size, rgb, h, w)
            single = Replay()
            packed = single.run(signature, images=images, positions_xy=xy)["features"]
            safe(single, label, precision(c))
            if isinstance(size, qwen_eye.Vision):
                plain = check_dots_eye if isinstance(size, dots_eye.Vision) else check_qwen_eye
                original = check_pictures.measured(size, weights, rgb, None, plain.reference)
            else:
                raster = check_pictures.measured(size, weights, rgb, None, check_pictures.reference)
                original = check_pictures.projector(size, weights, raster, False)
            row = dict(cells=size.cells, sample=what, peak=max(single.ranges.values()))
            trials = [("half", Replay(narrow=True))]
            if precision(c) == HALF:
                trials.append(("half_sums", HalfSums()))
            for key, trial in trials:
                result = trial.run(signature, images=images, positions_xy=xy)
                small = result["features"]
                case = label + (" with half sums" if key == "half_sums" else "")
                safe(trial, case, precision(c))
                check_rows(size, packed, result, h, w, case, precision(c))
                row["weights"], row[key] = errors(size, original, cells(size, packed, h, w), cells(size, small, h, w), case)
                row["peak"] = max(row["peak"], max(trial.ranges.values()))
            results.append(row)
    return results

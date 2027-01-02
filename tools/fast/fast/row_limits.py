"""Keep text rounding within the limits of the weights check, before writing the file."""
import numpy as np

from . import check_expert_weights, check_rounding
from .errors import Unusable
from .quantize import LARGEST_BLOCK_SCALE, LARGEST_COMMON_SCALE, LEAST_COMMON_SCALE, as_stored, floor_count, unpacked_codes

MARGIN = .9


def pack(codes):
    return (codes[..., ::2] & 15) | (codes[..., 1::2] << 4)


def stored_scales(scales, inputs, name):
    half = inputs.block or inputs.half
    limit = LARGEST_COMMON_SCALE if inputs.minimum == LEAST_COMMON_SCALE else LARGEST_BLOCK_SCALE
    if not np.isfinite(scales).all() or half and scales.max() > limit:
        raise Unusable(f"{name} holds values that are not finite numbers, or too large for the chosen scales.")
    return scales.astype("<f2" if half else "<f4", copy=False)


def proposals(w, codes, scales, inputs):
    """Keep a plain alternative only for rows that could put the matrix over its mean."""
    expert, minimum = inputs.half, inputs.minimum
    block = (inputs.block or w.shape[1]) if expert else inputs.block
    energy = np.einsum("ij,ij->i", w, w, dtype="f8").mean() if expert else None
    mean = check_expert_weights.MEAN_LIMIT if expert else check_rounding.WHOLE

    def ratios(x, q, s, with_scales=False):
        y = (q.reshape(*s.shape, -1) * s[:, :, None]).reshape(x.shape)
        return check_rounding.text_ratios(block, x, y, minimum, energy, experts=expert, stored=s, with_scales=with_scales)

    for start in range(0, len(w), check_rounding.ROWS):
        part = slice(start, start + check_rounding.ROWS)
        x, s = w[part], scales[part].astype("f4", copy=False)
        q = codes[part].view("i1")
        if q.shape != x.shape:
            q = np.stack(((q << 4) >> 4, q >> 4), -1).reshape(x.shape)
        times, plain = ratios(x, q, s, True)
        rows = np.flatnonzero(~(times <= MARGIN * mean))
        if not len(rows):
            yield times, None
            continue
        x, steps = x[rows], plain[rows]
        if block:
            steps = np.maximum(as_stored(steps), minimum)
        q = unpacked_codes(x, steps, 4, block).astype("i1")
        after = ratios(x, q, steps)
        yield times, (rows, pack(q) if codes.shape != w.shape else q, steps, after)


def apply(codes, scales, parts, inputs):
    """Decide the mean across all runs of one matrix, independent of the worker batch size."""
    limit, mean = (check_expert_weights.ROW_LIMIT, check_expert_weights.MEAN_LIMIT) if inputs.half else (check_rounding.FURTHER, check_rounding.WHOLE)
    times = np.concatenate([t for t, _ in parts])
    take = ~(times <= MARGIN * limit)
    if not take.any() and times.mean() <= MARGIN * mean:
        return 0
    after = times.copy()
    offset, choices = 0, []
    for t, alternative in parts:
        if alternative:
            rows, q, steps, plain = alternative
            rows = rows + offset
            choices.append((rows, q, steps))
            after[rows] = plain
        offset += len(t)
    times[take] = after[take]
    excess = times.sum() - MARGIN * mean * len(times)
    if excess > 0:
        gain = times - after
        order = np.argsort(-gain, kind="stable")
        count = np.searchsorted(np.cumsum(gain[order]), excess)
        take[order[:count + 1]] = True
    for rows, q, steps in choices:
        keep = take[rows]
        if keep.any():
            scales[rows[keep]] = stored_scales(steps[keep], inputs, "A row") if scales.dtype == np.float16 else steps[keep]
            codes[rows[keep]] = q[keep]
    return int(take.sum())


def protect(w, codes, scales, inputs):
    return apply(codes, scales, list(proposals(w, codes, scales, inputs)), inputs)


def run(w, codes, scales, inputs):
    if inputs.half:
        return codes, scales, w, None
    review = list(proposals(w, codes, scales, inputs))
    # Count scales at the floor only after settling the mean.
    peaks = None
    if (scales == inputs.minimum).any() or any(a and (a[2] == inputs.minimum).any() for _, a in review):
        peaks = np.abs(w.reshape(*scales.shape, -1)).max(2)
    return codes, scales, peaks, review


def finish(runs, inputs, pieces=1, down=False):
    codes, scales, values, reviews = zip(*runs)
    q, s = np.concatenate(codes), np.concatenate(scales)
    if inputs.half:
        # Dense projections share one factor but go into separate expert slots.
        split = (np.split(a, pieces, axis=int(down)) for a in (np.concatenate(values), q, s))
        taken = sum(protect(x, rows, steps, inputs) for x, rows, steps in zip(*split))
        return q, s, {}, taken
    taken = apply(q, s, [part for review in reviews for part in review], inputs)
    floors, start = {}, 0
    for peaks, steps in zip(values, scales):
        stop = start + len(steps)
        floors[start] = (0, len(steps)) if peaks is None else floor_count(peaks, s[start:stop], 4, inputs.minimum)
        start = stop
    return q, s, floors, taken

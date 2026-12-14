"""Host transforms for one numeric series at the pinned Chronos-3 default horizon."""
from statistics import NormalDist
import math

import numpy as np

CONTEXT = 32768
PATCH = 16
PAST = CONTEXT // PATCH
HORIZON = 1024
FUTURE = HORIZON // PATCH
TOKENS = 3 + PAST + 1 + FUTURE
LEVELS = [0.001, 0.005, *(i / 100 for i in range(1, 100)), 0.995, 0.999]
MEDIAN = LEVELS.index(0.5)
GAPS = np.insert(np.diff([NormalDist().inv_cdf(q) for q in LEVELS]) / math.log(2), MEDIAN, 0).astype("f4")


def _iqr(window):
    if window.size < 2:
        return np.float32(0)
    ordered = np.sort(window)
    positions = np.array([0.25, 0.75], dtype=np.float32) * np.float32(window.size - 1)
    lo = positions.astype(np.intp)
    hi = np.minimum(lo + 1, window.size - 1)
    quartiles = ordered[lo] + (ordered[hi] - ordered[lo]) * (positions - lo.astype(np.float32))
    return quartiles[1] - quartiles[0]


def prepare(values):
    context = np.asarray(values, dtype=np.float32)
    if context.ndim != 1 or not context.size or np.isinf(context).any():
        raise ValueError("expected a nonempty univariate series with finite observations or NaN")
    context = context[-CONTEXT:]
    observed = context[~np.isnan(context)]
    loc, scale = np.float32(0), np.float32(1)
    if observed.size:
        loc = np.nan_to_num(observed.mean(), nan=0.0)
        scale = np.nan_to_num(np.sqrt(np.square(observed - loc).mean()), nan=1.0)
    if observed.size and observed.min() == observed.max():
        loc, scale = observed[0], np.float32(1e-5)
    elif scale == 0:
        scale = np.float32(1e-5)
    frame_scale = np.maximum(scale, np.float32(1e-3))
    frame = [np.arcsinh(loc / frame_scale), np.sign(loc) * np.log1p(abs(loc)), np.log(frame_scale), scale < 1e-3]
    finite = np.isfinite(context)
    length = len(context) - finite.argmax() if finite.any() else 0
    for fraction in (1, 0.5, 0.25, 0.125):
        width = int(length * fraction)
        window = context[len(context) - width:]
        window = window[np.isfinite(window)]
        if fraction < 1:
            spread = window.std() if window.size >= 2 else 0
            frame.append(np.log(max(spread / frame_scale, 1e-3)))
        iqr = _iqr(window)
        frame.append(np.log(max(iqr / frame_scale, 1e-3)))

    padded = np.pad(context, (CONTEXT - len(context), 0), constant_values=np.nan)
    mask = np.isfinite(padded).reshape(PAST, PATCH)
    values = np.arcsinh((padded.reshape(PAST, PATCH) - loc) / scale)
    values = np.where(mask, values, np.float32(0))
    clock = np.arange(-CONTEXT, 0, dtype="f4").reshape(PAST, PATCH) / 8192
    patches = np.concatenate([clock, values, mask], axis=1)
    valid = mask.any(axis=1)
    keep = np.r_[np.ones(3), valid, np.ones(1 + FUTURE)].astype("f4")
    # Use the positions of the fixed, left-padded source call.
    position = np.arange(PAST + 1 + FUTURE)
    first = valid.argmax() if valid.any() else 0
    position = np.r_[np.full(3, first - 1), position].astype("f4")
    speeds = 1 / (10000 ** (np.arange(0, 64, 2, dtype="f4") / 64))
    speeds[1::2] = 0
    angle = position[:, None] * np.tile(speeds, 2)
    logn = 1 + np.log(keep[:-FUTURE].sum() / np.float32(129)) / math.log(129)
    return dict(patches=patches, frame=np.array([frame], dtype="f4"),
                mask=((1 - keep) * np.finfo("f4").min).reshape(1, 1, 1, TOKENS),
                cos=np.cos(angle)[None, None], sin=np.sin(angle)[None, None],
                length_scale=np.array([logn], dtype="f4")), (loc, scale)


def head_channels(head):
    return head.reshape(FUTURE, len(LEVELS), PATCH).transpose(1, 0, 2).reshape(len(LEVELS), HORIZON)


def decode(head, stats):
    if not np.isfinite(head).all():
        raise ValueError("nonfinite raw quantile head")
    out = head_channels(head)
    inc = np.logaddexp(np.float32(0), out) * GAPS[:, None]
    lo = np.cumsum(inc[:MEDIAN][::-1], axis=0, dtype=np.float64)[::-1].astype("f4")
    hi = np.cumsum(inc[MEDIAN + 1:], axis=0, dtype=np.float64).astype("f4")
    median = out[MEDIAN:MEDIAN + 1]
    quantiles = np.concatenate([median - lo, median, median + hi])
    loc, scale = stats
    forecast = np.sinh(quantiles) * scale + loc
    if not np.isfinite(forecast).all():
        raise ValueError("nonfinite decoded quantile in signed forecast")
    return np.maximum.accumulate(forecast, axis=0)


def run_head(interpreter, tensors):
    for detail in interpreter.get_input_details():
        interpreter.set_tensor(detail["index"], tensors[detail["name"]])
    interpreter.invoke()
    output, = interpreter.get_output_details()
    return interpreter.get_tensor(output["index"])


def predict(interpreter, values):
    """Run the allocated LiteRT interpreter and return [1, 103, 1024] in source units."""

    def forward(context):
        tensors, stats = prepare(context)
        return decode(run_head(interpreter, tensors), stats)

    values = np.asarray(values, dtype="f4")[-CONTEXT:]
    finite = values[np.isfinite(values)]
    contexts = [values, -values] if finite.size and finite.min() != 0 else [values]
    return combine(values, [forward(context) for context in contexts])


def combine(values, forecasts):
    """Apply the source pipeline adjustments to the signed, decoded forecasts."""
    result = forecasts[0]
    if len(forecasts) == 2:
        result = (result - forecasts[1][::-1]) / 2
    if not np.isfinite(result).all():
        raise ValueError("nonfinite combined forecast")
    finite = values[np.isfinite(values)]
    if not finite.size:
        result.fill(0)
    elif finite.min() >= 0:
        np.maximum(result, 0, out=result)
    if np.equal(finite, np.rint(finite)).all():
        np.rint(result, out=result)
    return result[None]

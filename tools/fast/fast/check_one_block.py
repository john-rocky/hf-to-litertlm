"""Limits for an INT4 block that occupies a whole row."""
import numpy as np

from .quantize import LEAST, LEAST_BLOCK_SCALE


def one_block(block, width):
    return block == width or not block and width in (32, 64, 128)


def half(scales, minimum):
    with np.errstate(over="ignore"):
        return (scales >= minimum) & (scales == scales.astype("f2").astype("f4"))


def enlarged(peak, scales, floor):
    # For a tiny row the first trial has zero codes. No larger scale can improve it.
    return ((peak < floor / 2) & (scales > floor)) | ((peak <= 7 * floor) & (scales >= 2 * floor))


def row_search(x, ordinary):
    """Recognize ordinary row rounding with the optional full-precision search."""
    def codes(step):
        return np.clip(np.rint(x / step), -8, 7)

    def cost(step):
        return np.square(x - codes(step) * step).sum(1, keepdims=True)

    best, error = ordinary, cost(ordinary)
    for factor in (.94, .88, .82, .76, .70, None, None):
        if factor is None:
            q = codes(best)
            size = np.square(q).sum(1, keepdims=True)
            trial = np.divide((x * q).sum(1, keepdims=True), size, out=best.copy(), where=size > 0)
        else:
            trial = ordinary * np.float32(factor)
        candidate = cost(trial)
        best = np.where(candidate < error, trial, best)
        error = np.minimum(error, candidate)
    return best


def plain_rows(x, y, scales, block, minimum):
    """Check the search against its first trial, independently of the writer."""
    largest = np.maximum(np.abs(x).max(1, keepdims=True), LEAST)
    ordinary = largest / np.float32(7)
    floor = minimum if minimum is not None else LEAST_BLOCK_SCALE
    # Expert tables also store ordinary row rounding in half precision.
    with np.errstate(over="ignore"):
        row = np.maximum(ordinary, floor).astype("f2").astype("f4") if minimum is not None else ordinary
    if enlarged(largest, scales, floor).any():
        return False
    if not np.array_equal(y, np.clip(np.rint(x / scales), -8, 7) * scales):
        return False
    # Round the significand to eight bits, ties to even, then apply the floor.
    fraction, exponent = np.frexp(ordinary)
    first = np.maximum(np.ldexp(np.rint(fraction * 256), exponent - 8), floor)
    baseline = np.clip(np.rint(x / first), -8, 7) * first
    error = lambda z: np.square(z - x, dtype="f8").sum(1)
    # A native half can be subnormal on a CPU. Widened scales must meet the block floor.
    good = half(scales, 0 if block else floor).ravel() & (error(y) <= error(baseline) * (1 + 1e-6))
    other = ~(good | (scales == row).ravel())
    if not other.any():
        return True
    if block and minimum is None:
        return False
    # Row scales can also have been fitted in float32. Only accept the exact result.
    fitted = row_search(x[other], ordinary[other])
    if block:
        fitted = np.maximum(fitted, floor).astype("f2").astype("f4")
    return np.array_equal(scales[other], fitted)


def text_bounds(block, x, y, scales, floor=LEAST_BLOCK_SCALE):
    """Return the scale floor, rows that must round to zero, and invalid rows."""
    peak = np.abs(x).max(1)
    silent = peak == 0
    minimum = floor if block else LEAST / np.float32(7)
    wrong = silent & y.any(1)
    if one_block(block, x.shape[1]):
        if not block:
            minimum = np.where(half(scales, floor), floor, minimum)
        # A scale below the block floor can belong to ordinary row rounding.
        silent |= (peak < floor / 2) & (scales[:, 0] >= floor)
        # A text may still move a number of such a row by one step, and no further.
        wrong |= enlarged(peak, scales[:, 0], floor) | silent & (np.abs(y).max(1) > scales[:, 0])
    return minimum, silent, wrong

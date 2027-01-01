"""An exact change of origin for sigmoid rankings."""
import math

import numpy as np

from .errors import Refused

FORM = "expert_bias.centred"


def units(values):
    """Integer multiples of the smallest binary32 subnormal, even across a wide exponent gap."""
    def integer(x):
        numerator, denominator = float(x).as_integer_ratio()
        return (numerator << 149) // denominator

    return [integer(v) for v in values.ravel()]


def same(a, b):
    """Compare the translations exactly. Even double subtraction can hide a tiny changed entry."""
    if a is None or b is None:
        return a is b
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return False
    return len({x - y for x, y in zip(units(a), units(b))}) == 1


def nearest(values):
    """Choose the closest binary32 offset to the midrange with exact binary32 residuals."""
    low, high = float(values.min()), float(values.max())
    mid = np.float32((low + high) / 2)
    if low > 0 and high <= 2 * low or high < 0 and low >= 2 * high:
        # The nearest float to the midpoint lies within a factor of two of every entry.
        return mid
    # In a wider interval the midpoint can round away a low bit of a small entry.
    # Work in subnormal units. Include zero to require an exact offset too.
    points = set(units(values))
    target = min(points) + max(points)
    points.add(0)
    best = 0

    def distance(x):
        return abs(2*x - target)

    def spacing(x):
        return 1 << max(0, abs(x).bit_length() - 24)

    def visit(a, b):
        nonlocal best
        if a > b or max(2*a - target, target - 2*b) >= distance(best):
            return
        # The least possible spacing of each difference imposes a congruence
        # throughout this interval. All moduli are powers of two.
        step, base = 1, 0
        for p in points:
            need = spacing(max(a - p, p - b, 0))
            if (base - p) % min(need, step):
                return
            if need > step:
                step, base = need, p
        a += (base - a) % step
        b -= (b - base) % step
        if a > b:
            return
        x = min(b, max(a, a + (target - 2*a + step) // (2*step) * step))
        if distance(x) >= distance(best):
            return
        if all((x - p) % spacing(x - p) == 0 for p in points):
            best = x
            return
        cut = (a + b) // 2
        halves = [(a, cut), (cut + 1, b)]
        for left, right in halves if target <= 2*cut else reversed(halves):
            visit(left, right)

    # Zero always works. A better offset must be between zero and twice the midpoint.
    visit(max(min(0, target), -max(map(abs, points))), min(max(0, target), max(map(abs, points))))
    return np.float32(math.ldexp(best, -149))


def step(peak):
    """FP16 step at the largest magnitude, including the subnormal floor."""
    return max(-24, math.frexp(peak)[1] - 11)


def centred(values, *, automatic=False):
    if not np.isfinite(values).all():
        raise Refused("Use one finite router correction per expert.")
    if automatic and np.max(np.abs(values)) < 1:
        return values
    offset = nearest(values)
    if not offset:
        return values
    result = values - offset
    if automatic:
        # The sigmoid ranges from zero to one. Compare the worst step over that interval.
        peak = lambda row: max(abs(float(row.min())), 1 + float(row.max()))
        if step(peak(values)) <= step(peak(result)):
            return values
    if not same(values, result):
        raise Refused("The router corrections cannot be shifted exactly.")
    return result


def bounded(row):
    """The multiplier used for ranking must also leave room for pairwise differences."""
    if np.max(np.abs(row)) < 8:
        return True
    low, high = float(row.min()), float(row.max())
    # A common offset can be removed. Keep the range check on isolated outliers.
    return (0 < low <= high <= 2*low or 2*high <= low <= high < 0) and np.max(np.abs(centred(row, automatic=True))) < 8


def prepare(plan, matrices, report):
    """Apply the form only after the actual rows are available."""
    from .bias_proof import planned
    from .condition import Row

    if "expert_bias" not in plan.form["decode"]:
        return
    names = [name for name in matrices if name.endswith(".expert_bias")]
    if not names:
        raise Refused("This model has no expert ranking bias.")
    changed = []
    for name in names:
        row = np.frombuffer(matrices[name].codes(0, 1), "<f4")
        new = centred(row)
        if new is not row:
            matrices[name] = Row(new)
            changed.append(name)
    if changed:
        planned(plan.graph, {name: matrices[name] for name in changed})
        report["centred_biases"] = changed
        for parts in report["form"].values():
            parts["expert_bias"] = "centred"
        print(f"experts   {FORM} in {len(changed)} layers")


def rewrite(old, switches, activation):
    """Prepare exact replacement bytes before testing the range of the rank multiplier."""
    from copy import copy
    from . import bias_proof

    if FORM not in switches:
        if activation:
            bias_proof.guard(old.model)
        return {}
    if not old.experts:
        raise Refused("This model has no expert ranking bias.")
    patches = bias_proof.translations(old.model)
    changed = {}
    for name, matrix in old.matrices.items():
        if name.endswith(".expert_bias") and (key := matrix.tensor.place[:2]) in patches:
            replacement = changed[name] = copy(matrix)
            replacement.codes = lambda start, count, data=patches[key]: data if count else b""
    return changed


def stand_ins(weights, graph, replacements):
    """Use the same origin in the plain router and the proof of the new graph."""
    if replacements:
        from .bias_proof import planned

        planned(graph, replacements)
        for name, row in replacements.items():
            key = weights.same[name]
            weights.made[key] = np.frombuffer(row.codes(0, 1), "<f4").astype("f8").reshape(row.tensor.shape)

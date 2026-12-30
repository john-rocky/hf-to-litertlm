"""The two scales of a squared ReLU expert and the multiplier after down."""
from math import frexp
from typing import NamedTuple

import numpy as np

from .errors import Refused


class Factors(NamedTuple):
    gate: float
    up: float
    weight: float

    @property
    def minimum(self):
        return 2.**-14 / min(self.up, self.gate)

    @property
    def maximum(self):
        return float(np.finfo("f2").max) / max(self.up, self.gate)

    def split(self, codes, scales):
        return codes, scales * self.up, scales * self.gate


class Folded(Factors):
    """Only the combined multiplier survives. Use stored up units until a checkpoint supplies the routing total."""

    def separate(self, combined, total):
        return factors(self.gate, combined / total)


LABEL = "moe.output_factor="
SQUARE = Factors(128., 1 / 8, 1 / 16)
INVALID = "The expert up, gate and output factors must be powers of two with product one."


def factors(ratio, weight):
    base, power = frexp(ratio)
    if weight is None and base == .5:
        return Folded(ratio, 1., 1 / ratio)
    mantissa, exponent = frexp(weight or 0.)
    if base != .5 or mantissa != .5 or (power - exponent) % 2:
        raise Refused(INVALID)
    gate = 2.**((power - exponent) // 2)
    return Factors(gate, gate / ratio, weight)


def recover(gate, up, weight):
    """gate/up fixes the ratio, and the reciprocal of weight fixes the product."""
    if gate.shape != up.shape or not gate.size or float(up.flat[-1]) <= 0:
        raise Refused(INVALID)
    ratio = float(gate.flat[-1]) / float(up.flat[-1])
    result = factors(ratio, weight)
    for start in range(0, len(up), 32):
        rows = slice(start, start + 32)
        a, b = gate[rows], up[rows]
        if not (np.isfinite(a).all() and np.isfinite(b).all() and min(a.min(), b.min()) >= 2.**-14):
            raise Refused("The expert up and gate scales must be finite and at least 2^-14.")
        if not np.array_equal(a, b.astype("f8") * ratio):
            raise Refused(f"The expert up scales must have a constant gate ratio of {ratio:g}.")
    return result


def routed(factors, inside, total, prompt, name):
    """Short decode folds the routing total into the routed slots alone."""
    values = factors.ravel()
    n = len(values) - inside
    if total is not None:
        weight = float(values[0])
        valid = np.all(values == weight)
    else:
        weight = float(values[n]) if inside else prompt()
        if weight is None and name.startswith(LABEL):
            try:
                weight = float(name[len(LABEL):])
            except ValueError:
                raise Refused(INVALID) from None
        if weight == 0:
            raise Refused(INVALID)
        total = float(values[0]) if weight is None else float(values[0]) / weight
        valid = np.all(values[:n] == values[0]) and (not inside or np.all(values[n:] == weight))
    if not valid or not 0 < total <= float(np.finfo("f4").max):
        raise Refused("Apply one finite positive routing factor only to routed experts.")
    return total, weight

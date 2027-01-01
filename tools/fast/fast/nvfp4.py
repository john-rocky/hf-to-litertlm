"""Decode packed NVFP4 weights. Each byte holds the earlier column in its low nibble."""
import numpy as np

from . import fp8
from .errors import Refused, Unusable

POSITIVE = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], "f4")
VALUES = np.r_[POSITIVE, -POSITIVE]


def read(tensor, dtype, first, count):
    path, _, _, offset = tensor
    try:
        data = np.fromfile(path, dtype, count, offset=offset + first * np.dtype(dtype).itemsize)
    except OSError as e:
        raise Unusable(f"Cannot read the NVFP4 weights from {path}: {e}") from None
    if data.size != count:
        raise Unusable(f"The NVFP4 weights in {path} end early.")
    return data


class Coded:
    """A matrix as ModelOpt writes it: two codes to a byte, one 8-bit scale for 16 columns, and one factor for all of it."""

    def __init__(self, name, codes, scales, factor):
        (self.path, kind, (count, half), _), self.name, self.codes, self.scales = codes, name, codes, scales
        self.shape = count, 2 * half
        if scales[1] != "F8_E4M3" or tuple(scales[2]) != (count, half // 8) or half % 8:
            raise Refused(f"{name} needs one F8_E4M3 scale for each group of 16 columns.")
        if factor[1] != "F32" or tuple(factor[2]) not in ((), (1,)):
            raise Refused(f"{name} needs one 32-bit factor.")
        self.factor = read(factor, "<f4", 0, 1)[0]
        if not np.isfinite(self.factor) or self.factor <= 0:
            raise Refused(f"The factor of {name} must be positive and finite.")

    def checked(self, shape):
        if self.shape != tuple(shape):
            raise Refused(f"{self.name} has the shape {list(self.shape)}; config.json asks for {list(shape)}.")
        return self

    def rows(self, start, count):
        groups = self.shape[1] // 16
        data = read(self.codes, "u1", start * 8 * groups, count * 8 * groups).reshape(count, groups, 8)
        scales = fp8.VALUES[read(self.scales, "u1", start * groups, count * groups)].reshape(count, groups, 1)
        if not np.isfinite(scales).all() or (scales < 0).any():
            raise Refused(f"The scales of {self.name} must be finite and nonnegative.")
        x = np.empty((count, groups, 16), "f4")
        x[..., ::2], x[..., 1::2] = VALUES[data & 15], VALUES[data >> 4]
        return (x * (scales * self.factor)).reshape(count, self.shape[1])


def joined(tensors):
    """Each matrix of codes takes its scales and its factor along."""
    found = dict(tensors)
    for name, entry in tensors.items():
        parts = name + "_scale", name + "_scale_2"
        if entry[1] == "U8" and len(entry[2]) == 2 and all(x in tensors for x in parts):
            found[name] = Coded(name, entry, *(found.pop(x) for x in parts))
    return found

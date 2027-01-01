"""Decode packed NVFP4 expert weights. Each byte holds the earlier column in its low nibble."""
import numpy as np

from .errors import Unusable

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

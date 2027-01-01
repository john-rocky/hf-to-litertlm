"""The two expert formats of the original Inkling 2 checkpoint."""
import numpy as np

from . import fp8, nvfp4
from .errors import Refused
from .expert_weights import Bank
from .read_hf import NUMBERS, weight_at


def take(tensors, name, shape, types):
    entry = tensors.pop(name, None)
    if entry is None or entry[1] not in types or tuple(entry[2]) != shape:
        raise Refused(f"Give {name} with shape {shape} and type {' or '.join(types)}.")
    return entry


class Rows:
    """One expert. The rows of w13 alternate gate, up, gate, up."""
    def __init__(self, source, first, shape, stride, factor):
        self.name, self.data, self.scale, self.whole = source
        self.first, self.shape, self.stride, self.factor = first, shape, stride, factor
        self.path = self.data[0]
        self.offset = self.data[3] + first * self.data[2][-1] * (1 if self.scale else np.dtype(NUMBERS[self.data[1]]).itemsize)

    def rows(self, start, count):
        width = self.shape[1]
        first = self.first + start * self.stride
        n = count * self.stride - (self.stride - 1) if count else 0
        if not self.scale:
            w = weight_at(self.name, self.data, first, self.whole, (n, width), 1.)
            return w.rows(0, n)[::self.stride]

        def read(entry):
            columns = entry[2][-1]
            return nvfp4.read(entry, "u1", first * columns, n * columns).reshape(n, columns)[::self.stride]

        data, scales = read(self.data), read(self.scale)
        with np.errstate(over="ignore", invalid="ignore"):
            if self.factor is None:
                values = fp8.VALUES[data].reshape(count, width // 32, 32)
                values *= np.exp2(scales.astype("f4") - 127)[..., None]
            else:
                values = np.empty((count, width // 16, 16), "f4")
                values[..., ::2] = nvfp4.VALUES[data & 15].reshape(count, width // 16, 8)
                values[..., 1::2] = nvfp4.VALUES[data >> 4].reshape(count, width // 16, 8)
                group = fp8.VALUES[scales]
                if (group < 0).any():
                    raise Refused(f"Use nonnegative group scales for {self.name}.")
                values *= group[..., None]
                values *= self.factor
        if not np.isfinite(values).all():
            raise Refused(f"Check the codes and scales of {self.name}. They give nonfinite weights.")
        return values.reshape(count, width)


def banks(tensors, name, shape, roles, quantized):
    n, rows, width = shape
    kind = tensors.get(name, (None, None))[1]
    scale, factors = None, [None] * n
    if quantized:
        packed = kind == "U8"
        group = 16 if packed else 32
        if kind not in ("U8", "F8_E4M3") or width % group:
            raise Refused(f"Give NVFP4 or MXFP8 weights in complete groups for {name}.")
        shape = (n, rows, width // 2 if packed else width)
        scale = take(tensors, name + "_scale", (n, rows, width // group), ("F8_E4M3" if packed else "U8",))
        if packed:
            high = take(tensors, name + "_amax", (n,), ("F32",))
            divisor = take(tensors, name + "_outer_scale_denominator", (1,), ("F32",))
            high = nvfp4.read(high, "<f4", 0, n)
            divisor = nvfp4.read(divisor, "<f4", 0, 1)[0]
            if not np.isfinite(divisor) or divisor <= 0 or not np.isfinite(high).all() or (high < 0).any():
                raise Refused(f"Check the expert maxima and outer scale denominator of {name}.")
            factors = high / divisor
    data = take(tensors, name, shape, (kind,) if quantized else NUMBERS)
    source = name, data, scale, shape
    each = rows // len(roles), width
    return {role: Bank(Rows(source, e * rows + j, each, len(roles), factors[e]) for e in range(n))
            for j, role in enumerate(roles)}

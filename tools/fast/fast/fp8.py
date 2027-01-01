"""Decode E4M3FN checkpoint rows with scalar, expert or 128 by 128 scales."""
from dataclasses import dataclass
from math import prod

import numpy as np

from .errors import Refused, Unusable


def policy(outer):
    c = outer.get("text_config") or outer
    q = outer.get("quantization_config")
    other = c.get("quantization_config")
    if q is not None and other is not None and q != other:
        raise Refused("The two quantization_config settings disagree.")
    return other if q is None else q


def supported(outer):
    c = outer.get("text_config") or outer
    q = policy(outer)
    if not isinstance(q, dict) or q.get("quant_method") != "fp8":
        return False
    skip = q.get("modules_to_not_convert", [])
    if not isinstance(skip, list) or any(not isinstance(k, str) or not k.strip(". ") for k in skip):
        raise Refused("Give a list of module names for quantization_config.modules_to_not_convert.")
    if q.get("fmt", "e4m3") not in ("e4m3", "float8_e4m3fn"):
        return False
    if c.get("model_type") == "minimax_m2":
        return q.get("weight_block_size") == [128, 128] and q.get("activation_scheme", "dynamic") == "dynamic"
    return (c.get("model_type") in ("mistral4", "ministral3") and q.get("weight_block_size") is None
            and q.get("activation_scheme", "static") == "static")


def excluded(name, modules):
    path = "." + name.removesuffix(".weight") + "."
    return any("." + key.strip(".") + "." in path for key in modules)


def table():
    code = np.arange(256)
    exponent, fraction = (code >> 3) & 15, code & 7
    significand = np.where(exponent == 0, 0, 1) + fraction / 8
    value = np.ldexp(significand, np.maximum(exponent, 1) - 7)
    value[code >= 128] *= -1
    value[(code & 127) == 127] = np.nan
    return value.astype("<f4")


VALUES = table()
FLOATS = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}


@dataclass(frozen=True)
class Scales:
    """The row offset belongs to the entire tensor, including fused expert banks."""
    path: object
    kind: str
    shape: tuple
    offset: int
    start: int
    rows: int

    def decode(self, raw, offset):
        first = (offset - self.start) // raw.shape[1]
        dtype = FLOATS[self.kind]
        data = np.fromfile(self.path, dtype, prod(self.shape), offset=self.offset)
        if data.size != prod(self.shape):
            raise Unusable("The checkpoint ends inside the FP8 scales. Copy it again.")
        if self.kind == "BF16":
            data = (data.astype("<u4") << 16).view("<f4")
        scales = data.astype("<f4", copy=False)
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise Refused("Use positive finite FP8 weight scales.")
        x = VALUES[raw]
        if len(self.shape) == 3:
            x *= scales[(first + np.arange(len(x))) // self.rows, None]
        elif scales.size == 1:
            x *= scales[0]
        else:
            blocks = scales.reshape(self.shape)
            columns = np.arange(x.shape[1]) // 128
            for i in range(first // 128, (first + len(x) + 127) // 128):
                x[max(0, i*128-first):(i+1)*128-first] *= blocks[i, columns]
        if not np.isfinite(x).all():
            raise Refused("The FP8 matrix has a nonfinite value.")
        return x


def dtype(kind, numbers):
    return "u1" if isinstance(kind, Scales) else numbers[kind]


def paired(raw, outer=None):
    """Match names across shards before the writer or checker slices any bank."""
    # Standalone tensor fixtures have no config.json.
    q = policy(outer) if outer is not None and supported(outer) else None
    found = dict(raw)
    for name, (path, kind, shape, start) in raw.items():
        if kind != "F8_E4M3":
            continue
        if outer is not None and q is None:
            raise Refused(f"Give a supported FP8 quantization_config for {name}.")
        if q and excluded(name, q.get("modules_to_not_convert", ())):
            raise Refused(f"{name} is FP8 despite modules_to_not_convert.")
        key = name + "_scale_inv"
        if key not in found or len(shape) not in (2, 3):
            raise Refused(f"Give {key} for the FP8 matrix {name}.")
        file, number, size, offset = found.pop(key)
        blocks = tuple((n + 127) // 128 for n in shape)
        if q and q.get("weight_block_size"):
            valid = len(shape) == 2 and tuple(size) == blocks
        elif len(shape) == 3:
            valid = tuple(size) == (shape[0], 1, 1)
        else:
            valid = not size or q is None and tuple(size) == blocks
        if not valid or number not in FLOATS:
            raise Refused(f"Check the shape and type of {key}.")
        # These are calibration data for a runtime that also rounds activations.
        activation = name.removesuffix("weight") + "activation_scale" if name.endswith(".weight") else name + "_activation_scale"
        if activation in found:
            _, fmt, dims, _ = found.pop(activation)
            if q and q.get("weight_block_size") or fmt not in FLOATS or tuple(dims) != tuple(shape[:-2]):
                raise Refused(f"Check the shape and type of {activation}.")
        scales = Scales(file, number, tuple(size), offset, start, shape[-2])
        found[name] = path, scales, shape, start
    return found

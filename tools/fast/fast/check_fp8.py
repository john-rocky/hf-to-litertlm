"""Check the declared FP8 modules and scale layout against the original headers."""
import math

import numpy as np

from . import fp8
from .errors import Refused, Unusable


def layout(outer):
    text = outer.get("text_config") or outer
    policies = [c["quantization_config"] for c in (text, outer) if c.get("quantization_config") is not None]
    if not policies:
        return None
    q = policies[0]
    if any(p != q for p in policies):
        raise Refused("Check quantization_config inside and outside text_config.")
    if not isinstance(q, dict) or q.get("quant_method") != "fp8":
        return False
    modules = q.get("modules_to_not_convert", [])
    if not isinstance(modules, list) or any(type(s) is not str or not s.strip(". ") for s in modules):
        raise Refused("Check modules_to_not_convert in the original quantization_config.")
    if q.get("fmt", "e4m3") not in ("float8_e4m3fn", "e4m3"):
        return False
    kind = text.get("model_type")
    if kind == "minimax_m2":
        blocks, activation = [128, 128], "dynamic"
    elif kind in ("mistral4", "ministral3"):
        blocks, activation = None, "static"
    else:
        return False
    if q.get("weight_block_size") != blocks or q.get("activation_scheme", activation) != activation:
        return False
    return q


def value(code):
    sign = -1 if code & 128 else 1
    exp, tail = divmod(code & 127, 8)
    if exp == 15 and tail == 7:
        return math.nan
    return sign * (tail / 512 if exp == 0 else (8 + tail) * 2. ** (exp - 10))


VALUES = np.array([value(i) for i in range(256)], dtype="f4")
TYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}


class CheckedScales(fp8.Scales):
    """Use the checkpoint row number for the block or expert index."""

    def decode(self, raw, offset):
        stored = np.fromfile(self.path, TYPES[self.kind], math.prod(self.shape), offset=self.offset)
        if stored.size != math.prod(self.shape):
            raise Unusable("The checkpoint ends inside the FP8 scales. Copy it again.")
        if self.kind == "BF16":
            stored = np.left_shift(stored.astype("<u4"), 16).view("<f4")
        scale = stored.astype("f4", copy=False).reshape(self.shape)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise Refused("The original FP8 weight scales must be positive and finite.")
        first = (offset - self.start) // raw.shape[1]
        rows = np.arange(first, first + len(raw))
        result = VALUES[raw]
        if scale.ndim == 2:
            columns = np.arange(raw.shape[1]) // 128
            result *= scale[rows[:, None] // 128, columns]
        elif scale.ndim == 3:
            result *= scale[rows // self.rows, 0]
        else:
            result *= scale
        if not np.isfinite(result).all():
            raise Refused("The original FP8 weight is not finite.")
        return result


def paired(raw, outer):
    policy = layout(outer) if outer is not None else None
    if policy is False:
        raise Refused("Check quantization_config for FP8 weight_block_size, fmt and activation_scheme.")
    result = raw.copy()
    for name, (path, dtype, shape, start) in raw.items():
        if dtype != "F8_E4M3":
            continue
        if outer is not None and not policy:
            raise Refused(f"The original has FP8 weights without a supported quantization_config at {name}.")
        if policy:
            parts = name.removesuffix(".weight").split(".")
            for excluded in policy.get("modules_to_not_convert", []):
                keys = excluded.strip(".").split(".")
                if any(parts[i:i+len(keys)] == keys for i in range(len(parts))):
                    raise Refused(f"The original modules_to_not_convert excludes {name} from FP8.")
        key = name + "_scale_inv"
        if key not in result or len(shape) not in (2, 3):
            raise Refused(f"Check the FP8 scale {key}.")
        file, fmt, dims, offset = result.pop(key)
        size = tuple(dims)
        blocks = tuple(math.ceil(n / 128) for n in shape)
        if policy and policy.get("weight_block_size"):
            allowed = {blocks} if len(shape) == 2 else set()
        elif len(shape) == 3:
            allowed = {(shape[0], 1, 1)}
        else:
            allowed = {()} if policy else {(), blocks}
        if fmt not in TYPES or size not in allowed:
            raise Refused(f"Check the original FP8 scale {key} against weight_block_size.")
        calibration = name[:-6] + "activation_scale" if name.endswith(".weight") else name + "_activation_scale"
        if calibration in result:
            _, number, counts, _ = result.pop(calibration)
            if number not in TYPES or tuple(counts) != tuple(shape[:-2]) or policy and policy.get("weight_block_size"):
                raise Refused(f"Check the activation scale {calibration}.")
        result[name] = path, CheckedScales(file, fmt, size, offset, start, shape[-2]), shape, start
    return result

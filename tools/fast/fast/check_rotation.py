"""Read decoder rotation directly from the original, including its position limit."""
import math

import numpy as np

from .errors import Refused
from .given import opened
from .hf_rotation import Rotation


F32_MAX = float(np.finfo(np.float32).max)
F32_MIN = float(np.finfo(np.float32).smallest_subnormal)


def number(key, value, positive=True):
    if type(value) not in (float, int) or not 0 <= value < math.inf or positive and value == 0:
        raise Refused(f"Check {key} in the original.")
    return value


def rotary_number(key, value, positive=True):
    number(key, value, positive)
    if value and not F32_MIN <= value <= F32_MAX:
        raise Refused(f"Check {key} for a value that fits in float32.")
    return value


def declarations(c):
    def normalized(group, compare=False):
        p = {k: v for k, v in group.items() if v is not None}
        if "type" in p and p.setdefault("rope_type", p["type"]) != p.pop("type"):
            raise Refused("Check type and rope_type in the original.")
        for name, value in p.items():
            if isinstance(value, dict):
                p[name] = normalized(value, compare)
        if not compare and p.get("rope_type") == "yarn":
            if "factor" not in group:
                raise Refused("Check the missing YaRN factor in the original.")
            p["factor"] = group["factor"]
            if group.get("truncate", True) is None:
                p["truncate"] = False
        return p

    def different(a, b):
        keys = a.keys() ^ b.keys()
        for key in a.keys() & b.keys():
            if isinstance(a[key], dict) and isinstance(b[key], dict):
                keys.update(f"{key}.{name}" for name in different(a[key], b[key]))
            elif a[key] != b[key]:
                keys.add(key)
        return keys

    for key in ("rope_scaling", "rope_parameters"):
        if c.get(key) is not None and not isinstance(c[key], dict):
            raise Refused(f"Check {key} in the original.")
    old, new = c.get("rope_scaling"), c.get("rope_parameters")
    if old is not None and new is not None:
        keys = different(normalized(old, True), normalized(new, True))
        if keys:
            raise Refused(f"Check {', '.join(sorted(keys))} in rope_scaling and rope_parameters.")
    return normalized(old or new or {})


def parameters(c):
    p = declarations(c)
    for name in ("rope_scaling", "rope_parameters"):
        raw = c.get(name) or {}
        for key in ("rope_theta", "partial_rotary_factor", "original_max_position_embeddings"):
            if key in raw:
                rotary_number(key, raw[key])
        if raw.get("max_position_embeddings", c["max_position_embeddings"]) != c["max_position_embeddings"]:
            raise Refused("Check max_position_embeddings in the original rotary settings.")
    if p.get("rope_type", "default") not in ("default", "yarn"):
        raise Refused("Check rope_type in the original.")
    if c.get("rope_theta", 1) is None and "rope_theta" not in p:
        raise Refused("Check rope_theta in the original.")
    if c["model_type"] == "mistral4" and c.get("rope_parameters") is None and not c.get("rope_scaling"):
        p.update(rope_type="yarn", factor=128., original_max_position_embeddings=8192,
                 mscale=1., mscale_all_dim=1., llama_4_scaling_beta=.1, rope_theta=10000.)
    p.pop("max_position_embeddings", None)
    for key in ("rope_theta", "partial_rotary_factor", "original_max_position_embeddings"):
        if key == "original_max_position_embeddings" and c["model_type"] == "deepseek_v2" and p.get("rope_type") == "yarn":
            continue
        if c.get(key) is not None and p.setdefault(key, c[key]) != c[key]:
            raise Refused(f"Check the two values of {key} in the original.")
    return p


def rotation(c, p, width, context):
    longest = c["max_position_embeddings"]
    if opened(context) > longest:
        raise Refused("The original context exceeds max_position_embeddings.")
    default = {"solar_open": 1e6, "minimax_m2": 5e6}.get(c["model_type"], 10000.)
    base = float(rotary_number("rope_theta", p.get("rope_theta", default)))
    rotary_number("rope_theta", 1 / base)
    options = p.keys() - {"rope_type", "rope_theta", "partial_rotary_factor", "original_max_position_embeddings"}
    if p.get("rope_type", "default") == "default":
        if options:
            raise Refused(f"Check {min(options)} for default rotation.")
        return Rotation(base)
    unknown = options - {"factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim",
                         "truncate", "attention_factor", "llama_4_scaling_beta"}
    if unknown:
        raise Refused(f"Check {min(unknown)} for YaRN rotation.")
    before = p.get("original_max_position_embeddings", c.get("original_max_position_embeddings", longest))
    rotary_number("original_max_position_embeddings", before)
    if type(before) is not int or before <= 0:
        raise Refused("Check original_max_position_embeddings for YaRN.")
    if base == 1:
        raise Refused("Check rope_theta for YaRN.")
    if type(p.get("truncate", True)) is not bool:
        raise Refused("Check truncate for YaRN.")
    if "factor" not in p:
        raise Refused("Give a factor for YaRN in the original.")
    if p["factor"] is None:
        p = dict(p, factor=rotary_number("max_position_embeddings", longest) / before)
    for key in options - {"truncate"}:
        rotary_number(key, p[key], key in ("factor", "attention_factor"))
    limit = before if p.get("llama_4_scaling_beta") or c["model_type"] == "mistral4" else None
    if limit and opened(context) > limit:
        raise Refused(f"Use at most {limit:,} positions for this original_max_position_embeddings.")
    factor = p["factor"]

    def boundary(beta):
        return width * math.log(before / (beta * 2 * math.pi)) / (2 * math.log(base))

    left = boundary(p.get("beta_fast") or 32)
    right = boundary(p.get("beta_slow") or 1)
    if p.get("truncate", True):
        left, right = math.floor(left), math.ceil(right)
    left, right = max(0, left), min(width - 1, right)
    indices = np.arange(width // 2, dtype=np.float64)
    keep = 1 - np.clip((indices - left) / ((right - left) or .001), 0, 1)
    periods = base ** (2 * indices / width)
    scaled = factor * periods
    if np.max(scaled) > F32_MAX or 1 / np.min(scaled) > F32_MAX:
        raise Refused("Check factor and rope_theta for the original periods.")
    rates = (1 / scaled) * (1 - keep) + (1 / periods) * keep

    def scale(multiplier):
        return 1. + .1 * multiplier * math.log(factor) if factor > 1 else 1.

    gain = p.get("attention_factor")
    if c["model_type"] == "deepseek_v2":
        gain = scale(p.get("mscale", 1)) / scale(p.get("mscale_all_dim", 0))
    elif gain is None:
        gain = scale(p["mscale"]) / scale(p["mscale_all_dim"]) if p.get("mscale") and p.get("mscale_all_dim") else scale(1)
    rotary_number("attention_factor, mscale and mscale_all_dim", gain)
    if not np.all((rates >= F32_MIN) & (rates <= F32_MAX)):
        raise Refused("Check rope_theta and factor for the original frequencies.")
    return Rotation(base, tuple(rates.tolist()), float(gain), limit)

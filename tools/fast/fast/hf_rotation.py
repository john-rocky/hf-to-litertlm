"""The rotary positions of an original model: by how much each pair of numbers in a head turns from one position to the next.

    rotation = read_rotation(settings, base, width, longest)

Most models turn pair i by 1 / base^(2 i / width). Models that were stretched to longer texts change these numbers, and config.json names
the way and its settings. The ways are worked out here step by step as in the transformers library, but in 64 bits.
"""
import math
from dataclasses import dataclass

import numpy as np

from .errors import Refused
from .graph import frequencies


@dataclass(frozen=True)
class Rotation:
    base: float
    frequencies: tuple = ()      # () = they follow from the base
    gain: float = 1.0            # factor on cosine and sine
    longest: int | None = None   # behind this many positions the model turns in another way


def one_spelling(rope, *, interpret=True, inner=False):
    """Use one type key. Compare declarations before giving nulls their meanings. `inner`: whoever reads such a part says what it lacks."""
    result = {}
    for key, value in rope.items():
        if value is None:
            continue
        if key == "type":
            key = "rope_type"
        if key in result and result[key] != value:
            raise Refused("Check type against rope_type in the rotary settings.")
        result[key] = one_spelling(value, interpret=interpret, inner=True) if isinstance(value, dict) else value
    if interpret and result.get("rope_type") == "yarn" and ("factor" in rope or not inner):
        if "factor" not in rope:
            raise Refused("Give a factor for YaRN.")
        result["factor"] = rope["factor"]
        if rope.get("truncate", True) is None:
            result["truncate"] = False
    return result


def differences(a, b):
    for key in a.keys() | b.keys():
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            for name in differences(a[key], b[key]):
                yield f"{key}.{name}"
        elif a.get(key) != b.get(key):
            yield key


def dynamic_ntk(c):
    """Return the plain settings valid through max_position_embeddings for factor-based dynamic NTK."""
    rope = c.get("rope_parameters") or c.get("rope_scaling")
    if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type")) != "dynamic":
        return None
    if (c.get("rope_parameters") is not None and c.get("rope_scaling") is not None) or rope.get("type", "dynamic") != "dynamic":
        raise Refused("Give one dynamic rotation with matching type and rope_type.")
    if extra := rope.keys() - {"type", "rope_type", "factor", "rope_theta"}:
        raise Refused(f"Use dynamic rotation without {min(extra)}.")
    factor = rope.get("factor")
    if type(factor) not in (int, float) or not 1 <= factor < math.inf:
        raise Refused("Give a finite dynamic rotation factor of at least one.")
    if type(c.get("max_position_embeddings")) is not int or c["max_position_embeddings"] < 1:
        raise Refused("Give a positive integer max_position_embeddings for dynamic rotation.")
    plain = {k: v for k, v in c.items() if k not in ("rope_scaling", "rope_parameters")}
    if "rope_theta" in rope:
        check_number("rope_theta", rope["rope_theta"])
        if plain.setdefault("rope_theta", rope["rope_theta"]) != rope["rope_theta"]:
            raise Refused("Match both values of rope_theta for dynamic rotation.")
    return plain


def rope_settings(c, *, qwen2_vl=False):
    for key in ("rope_scaling", "rope_parameters"):
        if c.get(key) is not None and not isinstance(c[key], dict):
            raise Refused(f"Give an object or null for {key}.")
    old, new = c.get("rope_scaling"), c.get("rope_parameters")
    if qwen2_vl:
        old, new = (qwen2_sections(group) for group in (old, new))
    if c.get("model_type") == "qwen3":
        old, new = (qwen_yarn(group) for group in (old, new))
    if old is not None and new is not None:
        if qwen2_vl and "rope_theta" not in old and c.get("rope_theta") is not None and new.get("rope_theta") == c["rope_theta"]:
            old = dict(old, rope_theta=c["rope_theta"])
        keys = sorted(differences(one_spelling(old, interpret=False), one_spelling(new, interpret=False)))
        if keys:
            raise Refused(f"The rotation is given twice and rope_scaling and rope_parameters disagree on {', '.join(keys)}.")
    if c.get("model_type") == "ministral3":
        for settings in (old or {}, new or {}):
            if settings.get("max_position_embeddings") not in (None, c.get("max_position_embeddings")):
                raise Refused("The rotation and model lengths differ. Use matching values for max_position_embeddings in config.json.")
        if not (old or new):
            raise Refused("Ministral 3 needs explicit rotation settings. Use a config.json with rope_parameters or rope_scaling.")
        return one_spelling({k: v for k, v in (old or new).items() if k != "max_position_embeddings"})
    return one_spelling(old or new or {})


def qwen_beta(c):
    if c["model_type"] == "qwen3":
        group = {**(c.get("rope_scaling") or {}), **(c.get("rope_parameters") or {})}  # both together, because either can hold the rest
        if (group.get("rope_type") or group.get("type")) == "yarn" and group.get("llama_4_scaling_beta"):
            return group


def qwen2_sections(group):
    """Qwen2-VL calls the same consecutive sections mrope and default."""
    if group and (group.get("type"), group.get("rope_type")) in (("mrope", "default"), ("default", "mrope")):
        return dict(group, type="default", rope_type="default")
    return group


def qwen_yarn(group):
    """Only attention_factor sets the gain. Leave its default calculation alone."""
    if group and (group.get("rope_type") or group.get("type")) == "yarn":
        if group.get("attn_factor") is not None:
            check_number("attn_factor", group["attn_factor"])
        return {k: v for k, v in group.items() if k not in ("attn_factor", "llama_4_scaling_beta")}
    return group


# The graph stores frequencies and gains in float32.
SMALLEST = float(np.finfo("f4").smallest_subnormal)
LARGEST = float(np.finfo("f4").max)


def check_number(key, value, zero=False):
    if type(value) not in (int, float) or not (zero and value == 0 or SMALLEST <= value <= LARGEST):
        raise Refused(f"Check {key} for a value that fits the rotary calculation.")


def read_rotation(settings, base, width, longest):
    """`settings` is what config.json holds under rope_scaling or rope_parameters, without the base; `longest` its max_position_embeddings."""
    check_number("rope_theta", base)
    s = one_spelling(settings)
    kind = s.pop("rope_type", "default")
    if not isinstance(kind, str) or kind not in WAYS:
        raise Refused(f"The rotary positions are scaled in a way that this tool does not know ({kind}); it knows {', '.join(WAYS)}.")
    way, needed, also = WAYS[kind]
    if unknown := sorted(set(s) - set(needed) - set(also)):
        raise Refused(f"config.json sets {', '.join(unknown)} for the rotary positions, which this tool does not know.")
    if missing := [k for k in needed if k not in s]:
        raise Refused(f"config.json does not say {', '.join(missing)} for the rotary positions, and this tool does not guess it.")
    if kind == "yarn":
        if type(s.get("truncate", True)) is not bool:
            raise Refused("Give true or false for truncate.")
        if base == 1:
            raise Refused("Use a rope_theta other than one for YaRN.")
        if s["factor"] is None:
            check_number("max_position_embeddings", longest)
            check_number(LENGTHS, s[LENGTHS])
            s["factor"] = longest / s[LENGTHS]
        for key in s.keys() - {"truncate"}:
            check_number(key, s[key], key not in (LENGTHS, "factor", "attention_factor"))
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = way(s, float(base), width, longest)
    except (ArithmeticError, ValueError, TypeError):
        raise Refused(f"Check rope_theta and {', '.join(s)} for {kind} rotation.") from None
    check_number("rope_theta", result.base)
    check_number("rope_theta", 1. / result.base)
    check_number("attention_factor, mscale and mscale_all_dim", result.gain)
    for rate in result.frequencies:
        check_number("rope_theta and factor", rate)
    return result


def olmo_rotations(c, layers, width):
    """OLMo 3 uses the outer rope_theta and the old rope_scaling only for full attention."""
    from .hf_config import one_rotation, one_spelling

    def rotation(settings, outer=None):
        base = settings.get("rope_theta", outer if outer is not None else 500000.0)
        if type(base) not in (int, float) or not 0 < base < math.inf:
            raise Refused("Cannot compute the OLMo 3 rotation. Give a positive finite rope_theta in config.json.")
        return one_rotation(dict(c, rope_theta=outer), settings | {"rope_theta": base}, width)

    settings = c.get("rope_parameters") or {}
    if not settings.keys() & {"sliding_attention", "full_attention"}:
        settings = {"full_attention": settings}
    if settings.keys() - {"sliding_attention", "full_attention"}:
        raise Refused("Cannot tell which OLMo 3 layers use these rotations. Group rope_parameters by attention type.")
    if len(layers) < c["num_hidden_layers"]:
        near = one_spelling(settings.get("sliding_attention") or {}, inner=True)
        if near.get("rope_type", "default") != "default":
            raise Refused("Cannot scale the rotation inside an OLMo 3 window. Use a checkpoint with the default sliding rotation.")
        local = rotation(near)
        if not layers:
            return {"theta": local.base}, None

    far = one_spelling(settings.get("full_attention") or {})
    old = one_spelling(c.get("rope_scaling") or {})
    if far.get("rope_type", old.get("rope_type", "default")) == "default":
        far.pop(LENGTHS, None)
        old.pop(LENGTHS, None)
    if any(far[k] != old[k] for k in far.keys() & old.keys()):
        raise Refused("OLMo 3 has conflicting full attention settings. Make rope_parameters and rope_scaling agree in config.json.")
    full = rotation(far | old, c.get("rope_theta"))
    if len(layers) == c["num_hidden_layers"]:
        return {"theta": full.base, "frequencies": full.frequencies, "rope_gain": full.gain}, full.longest
    turns = full.frequencies or tuple(frequencies(full.base, width).tolist())
    if np.float32(full.gain) == 1 and np.array_equal(np.float32(turns), frequencies(local.base, width)):
        return {"theta": local.base}, full.longest
    return {"theta": local.base, "frequencies": turns, "frequency_layers": layers, "rope_gain": full.gain}, full.longest


def plain(base, width):
    return 1.0 / base ** (np.arange(0, width, 2, dtype=np.float64) / width)


def by_base(s, base, width, longest):
    return Rotation(base)


def llama3(s, base, width, longest):
    """Slow turns get slower by `factor`, fast ones stay, and those between pass from one to the other."""
    factor, low, high, before = (s[k] for k in ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"))
    turns = plain(base, width)
    length = 2 * math.pi / turns
    scaled = np.where(length > before / low, turns / factor, turns)
    share = (before / length - low) / (high - low)
    between = (1 - share) * scaled / factor + share * scaled
    middle = ~(length < before / high) & ~(length > before / low)
    return Rotation(base, tuple(np.where(middle, between, scaled).tolist()))


def yarn(s, base, width, longest, *, dtype=np.float64):
    if width % 2:
        raise Refused("YaRN needs an even number of rotary dimensions in each head.")
    before = s["original_max_position_embeddings"]
    factor = s["factor"]

    def pair(turns):
        """The pair that turns so many times over the length that the model was first made for."""
        return width * math.log(before / (turns * 2 * math.pi)) / (2 * math.log(base))

    low, high = pair(s.get("beta_fast") or 32), pair(s.get("beta_slow") or 1)
    if s.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, width - 1)
    ramp = np.clip((np.arange(width // 2, dtype=dtype) - low) / (high - low + (0.001 if low == high else 0)), 0, 1)
    steps = base ** (np.arange(0, width, 2, dtype=dtype) / width)
    scaled = factor * steps
    check_number("rope_theta and factor", float(scaled.max()))
    check_number("rope_theta and factor", float(1 / scaled.min()))
    kept = 1 - ramp
    turns = 1.0 / scaled * (1 - kept) + 1.0 / steps * kept
    if factor == 1 and dtype == np.float32:
        turns = 1.0 / steps
    # Ministral 3 also multiplies the queries by 1 + beta * log(1 + floor(position / before)), which is 1 up to `before`.
    return Rotation(base, tuple(turns.tolist()), yarn_gain(s, factor), before if s.get("llama_4_scaling_beta") else None)


def yarn_gain(s, factor):
    def gain(share):
        return 1.0 if factor <= 1 else 0.1 * share * math.log(factor) + 1.0

    if "attention_factor" in s:
        return float(s["attention_factor"])
    one, all_ = s.get("mscale"), s.get("mscale_all_dim")
    return gain(one) / gain(all_) if one and all_ else gain(1)


def longrope(s, base, width, longest):
    """Two rows of divisors, one for short texts and one for long ones. A file can hold one of them, so it is made for short texts."""
    before = s["original_max_position_embeddings"]
    if type(before) is not int or before < 1:
        raise Refused("Give a positive integer for original_max_position_embeddings.")
    for key in ("short_factor", "long_factor"):
        if not isinstance(s[key], list) or len(s[key]) != width // 2:
            raise Refused(f"Give {width // 2} divisors for {key}, one for each rotary pair.")
        for value in s[key]:
            check_number(key, value)
    divisors = np.array(s["short_factor"], np.float64)
    factor = s.get("factor", longest / before)
    check_number("factor", factor)
    check_number("attention_factor", s.get("attention_factor", 1.0))
    gain = s.get("attention_factor", 1.0 if factor <= 1 else math.sqrt(1 + math.log(factor) / math.log(before)))
    turns = 1.0 / (divisors * base ** (np.arange(0, width, 2, dtype=np.float64) / width))
    return Rotation(base, tuple(turns.tolist()), float(gain), before)


def by_alpha(s, base, width, longest):
    """Hunyuan's way: another base, the same for every length."""
    return Rotation(base * s["alpha"] ** (width / (width - 2)))


# The name in config.json: the function, the settings that it needs, and those that may be there.
LENGTHS = "original_max_position_embeddings"
WAYS = {
    "default": (by_base, (), ()),
    "llama3": (llama3, ("factor", "low_freq_factor", "high_freq_factor", LENGTHS), ()),
    "yarn": (yarn, (LENGTHS,), ("factor", "beta_fast", "beta_slow", "attention_factor", "mscale", "mscale_all_dim", "truncate", "llama_4_scaling_beta")),
    "longrope": (longrope, ("short_factor", "long_factor", LENGTHS), ("factor", "attention_factor")),
    "dynamic": (by_alpha, ("alpha",), ("factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim")),
}


def relic_rotations(c, layers, head_dim):
    """Relic turns the heads of its full-attention layers by the usual settings, and those of all others from another base."""
    from .hf_config import needed, one_rotation, rope_settings

    if not layers:
        raise Refused("Relic needs at least one full_attention layer in layer_types.")
    far, base = one_rotation(c, rope_settings(c), head_dim), needed(c, "rope_local_base_freq")
    if type(base) not in (int, float) or not 0 < base < math.inf:
        raise Refused("Relic needs a positive finite number for rope_local_base_freq.")
    return {"theta": float(base), "frequencies": tuple(frequencies(far.base, head_dim).tolist()), "frequency_layers": layers}, far.longest


def decoder_rope(c):
    """Validate both spellings before removing optional null values."""
    maximum, original = "max_position_embeddings", "original_max_position_embeddings"
    rope = rope_settings(c)
    if rope.get("rope_type", "default") not in ("yarn", "default"):
        raise Refused("Check rope_type and type in the rotary settings.")
    for name in ("rope_parameters", "rope_scaling"):
        group = c.get(name)
        if group is None:
            continue
        if group.get(maximum, c[maximum]) != c[maximum]:
            raise Refused(f"Check {maximum} in {name}.")
        for key in (original, "partial_rotary_factor", "rope_theta"):
            if key in group and group[key] is None:
                raise Refused(f"Give a number for {key} in {name}.")
    rope.pop(maximum, None)
    for key in ("rope_theta", "partial_rotary_factor", original):
        if c.get(key) is not None and key in rope and rope[key] != c[key]:
            raise Refused(f"The two values of {key} disagree.")
    if "rope_theta" in rope or "rope_theta" in c:
        check_number("rope_theta", rope.get("rope_theta", c.get("rope_theta")))
    if rope.get("rope_type") == "yarn":
        default = c[maximum]
        if c.get("model_type") == "deepseek_v2":
            check_number("factor", rope["factor"])
            default = 4096
        before = rope.setdefault(original, c.get(original, default))
        if type(before) is not int or before < 1:
            raise Refused(f"Give a positive integer for {original}.")
        if rope["factor"] is None:
            check_number(original, before)
            check_number(maximum, c[maximum])
            rope["factor"] = c[maximum] / before
    return rope

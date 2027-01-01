"""Resolve rotary settings before choosing a draft graph."""
import numpy as np

from . import draft_settings, hf_rotation
from .errors import Differs, Refused
from .rotation import OF_DRAFTS

PLAIN = {"rope_type", "rope_theta", "partial_rotary_factor", "rope_dim", "use_fope", "mrope_section", "mrope_interleaved"}
YARN = {"factor", "original_max_position_embeddings", "beta_fast", "beta_slow", "attention_factor", "truncate"}
LLAMA3 = {"factor", "original_max_position_embeddings", "low_freq_factor", "high_freq_factor"}


def declaration(name, values, layers):
    check = draft_settings.check
    check(isinstance(values, dict), name, "must be an object")
    rope = values.copy()
    if "type" in rope:
        check(rope.setdefault("rope_type", rope["type"]) == rope.pop("type"), name + ".type", "disagrees with rope_type")
    if name == "rope_scaling":
        check("rope_type" in rope, name, "needs an explicit rope_type")
    kind = rope.get("rope_type", "default")
    check(kind in ("default", "yarn", "llama3"), name + ".rope_type", "must be default, yarn or llama3")
    allowed = YARN | (PLAIN - {"mrope_section", "mrope_interleaved", "use_fope"}) if kind == "yarn" else PLAIN
    if kind == "llama3":
        allowed = LLAMA3 | {"rope_type", "rope_theta", "partial_rotary_factor"}
        for key in sorted(LLAMA3):
            check(draft_settings.positive_float(rope.get(key)), name + "." + key, "needs a positive finite number for llama3")
        check(type(rope["original_max_position_embeddings"]) is int, name + ".original_max_position_embeddings", "must be an integer")
        check(rope["high_freq_factor"] > rope["low_freq_factor"], name + ".high_freq_factor", "must exceed low_freq_factor")
    if extra := sorted(rope.keys() - allowed):
        check(False, name + "." + extra[0], "is unsupported")
    check(rope.get("use_fope", False) is False, name + ".use_fope", "must be false")
    width = layers.get("head_dim")
    if "rope_dim" in rope:
        check(type(rope["rope_dim"]) is int and rope["rope_dim"] == width, name + ".rope_dim", "must equal head_dim")
    if "mrope_section" in rope:
        # A text draft has the same position on all three axes. Each pair keeps its frequency.
        sections = rope["mrope_section"]
        check(isinstance(sections, list) and len(sections) == 3 and all(type(n) is int and n > 0 for n in sections)
              and 2 * sum(sections) == width, name + ".mrope_section", "needs three positive widths covering half of head_dim")
    # Which axis turns a pair says nothing either, as long as all three have one position.
    check("mrope_section" in rope or "mrope_interleaved" not in rope, name + ".mrope_interleaved", "needs mrope_section")
    check(type(rope.get("mrope_interleaved", True)) is bool, name + ".mrope_interleaved", "must be a boolean")
    if "rope_theta" in rope:
        check(draft_settings.positive_float(rope["rope_theta"]), name + ".rope_theta", "must be positive and finite in 32 bits")
    if layers.get("rope_theta") is not None:
        check(rope.setdefault("rope_theta", layers["rope_theta"]) == layers["rope_theta"], "rope_theta", f"disagrees with {name}")
    part = rope.get("partial_rotary_factor", 1)
    check(type(part) in (float, int) and part == 1, name + ".partial_rotary_factor", "must be one")
    if kind == "yarn":
        check("factor" in rope and "original_max_position_embeddings" in rope, name,
              "does not say how its positions turn. Supply factor and original_max_position_embeddings for YaRN")
        check(type(rope["original_max_position_embeddings"]) is int, name + ".original_max_position_embeddings", "must be an integer")
        for key in sorted(rope.keys() & (YARN - {"truncate"})):
            check(draft_settings.positive_float(rope[key]), name + "." + key, "must be positive and finite in 32 bits")
        check(type(rope.get("truncate", True)) is bool, name + ".truncate", "must be a boolean")
    return rope


def normalize(s, combined, language):
    check = draft_settings.check
    for name in ("rotary_pct", "rope_interleaved", "attention_type", "attention_multiplier", "attn_logit_softcapping"):
        check(combined.get(name) is None, name, "is unsupported")
    part = combined.get("partial_rotary_factor", 1)
    check(type(part) in (float, int) and part == 1, "partial_rotary_factor", "must be one")
    settings = [declaration(name, combined[name], combined) for name in ("rope_parameters", "rope_scaling")
                if combined.get(name) is not None]
    rope = settings[0] if settings else {}
    if len(settings) == 2:
        differences = sorted(hf_rotation.differences(*settings))
        check(not differences, "rope_scaling", f"disagrees with rope_parameters on {', '.join(differences)}")
    if "rope_type" in combined:
        check(combined["rope_type"] == rope.get("rope_type", "default"), "rope_type", "disagrees with the rotary settings")
    layers = s.get("transformer_layer_config", s)
    for item in (s, layers):
        item.pop("rope_scaling", None)
    if settings:
        if "mrope_section" in rope and getattr(language, "places", False):
            raise Refused("The draft mrope_section needs equal positions on all axes. Use a text-only target.")
        # Compare both declarations before dropping the options that have no effect.
        rope.pop("rope_dim", None)
        rope.pop("mrope_section", None)
        rope.pop("mrope_interleaved", None)
        rope.pop("use_fope", None)
        s.pop("rope_parameters", None)
        layers["rope_parameters"] = rope


def scaled(rope, base, width):
    if rope.get("rope_type") == "llama3":
        values = {k: v for k, v in rope.items() if k in LLAMA3 or k == "rope_type"}
        return dict(frequencies=hf_rotation.read_rotation(values, base, width, None).frequencies)
    if rope.get("rope_type") != "yarn":
        return {}
    values = {k: v for k, v in rope.items() if k in YARN or k == "rope_type"}
    try:
        rotation = hf_rotation.read_rotation(values, base, width, None)
    except Refused as error:
        raise Refused(f"Check rope_parameters for YaRN. {error}") from None
    return dict(frequencies=rotation.frequencies, rope_gain=rotation.gain)


def tabled(c):
    """Most GPUs compute in 16 bits, in which no position beyond 2,048 is odd. A longer context looks cosine and sine up, a shorter one computes them."""
    return bool(c.frequencies) and c.cache > 2048


def waves(c, positions):
    """Cosine and sine of these positions as the graph has them, [as many, pairs], with the gain."""
    angle = np.multiply.outer(np.asarray(positions, "f8"), np.float32(c.frequencies).astype("f8"))
    gain = float(np.float32(c.rope_gain))
    pair = np.cos(angle) * gain, np.sin(angle) * gain
    return tuple(x.astype("f4").astype("f8") for x in pair) if tabled(c) else pair


def table(c, block=0):
    """One row for each position from -1 on: EAGLE 3 can count the first token so. The rows behind the context are for the block of guesses."""
    return np.concatenate(waves(c, np.arange(-1, c.cache + max(64, block))), 1).astype("f4")


def check_table(graph, c):
    """Every row of the table in this graph beside the formula. The proof of the graphs takes its own turns from waves() and looks at a few rows only."""
    from .reference import rotations

    for t in graph.tensors:
        if t.name == OF_DRAFTS:
            rows = t.values()
            wanted = np.concatenate(rotations(c, None, np.arange(-1, len(rows) - 1))[1], 1)
            if rows.shape != wanted.shape or len(rows) <= c.cache or not np.abs(rows - wanted).max() <= 2**-22 * max(1, abs(c.rope_gain)):
                raise Differs(f"The table {t.name} does not hold the cosine and sine of its positions.", 1.)

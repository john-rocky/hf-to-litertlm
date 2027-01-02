"""Check the first attention before committing to a GPU prompt kernel.

A special token alone sees just its own key. At position zero the rotary
transform is the identity. Read only the relevant rows of the rounded token
table, the first norm and the first two projections, including their biases.
The full limits check still covers other tokens and later layers.
"""
import numpy as np

from . import line_ends, progress
from .check_limits import HIDE_METAL, NEAR
from .check_text import first_special
from .errors import Unusable
from .reading import numbers_of
from .reference import norm

PRODUCTS = "prompt:attention.two_products"


def automatic(reasons):
    """The line about the scores explains this switch even without --why."""
    return [text for text in reasons if not text.startswith("asked for: attention.two_products instead of attention.one_operator")]


def candidate(c, form, switches, lengths):
    """The simple biased attention of Qwen 2. Leave explicit prompt choices alone."""
    return (c.qkv_bias and c.qk_norm == "none" and not c.norms_behind and not c.basis and not c.conv_layers
            and not c.given_rotation and not c.tables and c.rope_gain == 1 and max(lengths) > 2
            and form["prompt"].get("attention") == "one_operator"
            and not any(s.startswith(("attention.", "prompt:attention.")) for s in switches))


def warning(c, matrices, sections):
    """One token below the Metal margin suffices, as in the vocabulary check."""
    data = next((data for kind, data in sections if kind == line_ends.KIND), None)
    if data is None or "embed" not in matrices:
        return
    try:
        tokenizer, _ = line_ends.unpack(data)
    except Unusable:
        return  # An old file can have a tokenizer that look cannot read.
    added = tokenizer.get("added_tokens") or []
    special = {t["content"]: t["id"] for t in added if t.get("special", True) and isinstance(t["content"], str)
               and type(t["id"]) is int and 0 <= t["id"] < c.vocab}
    names = first_special(special)
    if not names:
        return

    def rows(name):
        m = matrices["0." + name]
        return numbers_of(m, 0, m.shape[0])

    def project(name):
        x = hidden @ rows(name).T + rows(name + "_bias")
        return x.reshape(len(hidden), c.kv_heads, -1, c.head_dim)

    tokens = np.concatenate([numbers_of(matrices["embed"], special[name], 1) for name in names])
    if c.learned_positions:
        tokens += numbers_of(matrices["position"], 0, 1).reshape(-1, c.hidden)[0]
    hidden = norm(tokens * c.embed_scale, rows("in_norm"), c.norm_eps, c.norm_groups, c.mean_by_sum, c.centered_norms)
    if c.layer_norm_bias:
        hidden += rows("in_norm_bias")
    scale = c.unrotated_q_scale if 0 in c.unrotated and c.unrotated_q_scale else c.q_scale
    score = (project("q") * np.float32(scale) * project("k")).sum(-1).min((1, 2))
    at = int(score.argmin())
    if score[at] < HIDE_METAL + NEAR:
        return (f"{PRODUCTS} because {names[at]!r} alone scores {score[at]:,.0f} in layer 0, "
                f"too low for the Metal mask at {HIDE_METAL:,.0f}")


def rebuild(checked, a, folder, names):
    """Keep the template decision and its tokens when only the graph changes."""
    from .model import Plan

    plan = Plan(a, folder, names)
    plan.sections, plan.notes, plan.chat = checked.sections, checked.notes, checked.chat
    plan.passage = getattr(checked, "passage", None)
    return plan


def review(plan, a, folder, matrices, report):
    """Reuse the rounded weights. A different graph needs its own proof."""
    progress.step("checking the first attention on special tokens")
    sections = ((kind, data) for kind, _, data in plan.sections)
    if reason := warning(plan.config, matrices, sections):
        print(f"scores    {reason}", flush=True)
        report["attention_choice"] = reason
        plan = rebuild(plan, a, folder, [PRODUCTS])
        plan.reasons = automatic(plan.reasons)
        plan.open_weights(folder, a)
        report |= plan.describe(a)
    return plan

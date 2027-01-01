"""DFlash 2 in plain arithmetic. The state here has its published size."""

from copy import copy

import numpy as np

from .errors import Differs


def fixed_sizes(d, drafts):
    """The selector and the projection use these lengths even in a shorter cache or prompt."""
    vocab = d.short or d.config.vocab
    groups = min(256, vocab)
    pad = -vocab % groups
    return {vocab, d.selector, pad, vocab + pad, (vocab + pad) // groups, 4 * (d.config.hidden // d.group), *(i * groups for i in range(1, drafts + 1))}


def stand_ins(found, d):
    n, shapes = d.config.hidden, d.shapes()
    found.shapes.update({f"draft.{name}": shapes[name] for name in ("pred", "succ", "state")})
    found.shapes.update({"draft.turn": (n, n), "draft.unturn": (n, n)})
    if d.short:
        pred = found("draft.pred")
        listed = copy(pred)
        listed.shape, listed.rows = (d.short, d.selector), pred.rows[found.ids]
        found.made["draft.listed"] = listed


def around(plain, x, name):
    if plain.d.kind != "dflash2":
        return x, lambda y: y
    delta = plain.times(name, x).reshape(*x.shape[:-1], 2, 2, -1)
    kernel = plain.d.bases[name] + np.repeat(delta, plain.d.group, axis=-1)

    plain.see(name + ".kernel", kernel)

    def mix(rows, side):
        part = name + (".after" if side else ".before")
        result = plain.see(part + "_product", rows * kernel[..., side, 0, :])
        result[..., 1:, :] += plain.see(part + "_product", rows[..., :-1, :] * kernel[..., 1:, side, 1, :])
        return plain.see(part, result)

    return mix(x, 0), lambda y: mix(y, 1)


def choose(plain, x, token):
    d = plain.d
    head = plain.times("draft.turn", x) if d.back and not d.own_head else x
    scores = plain.times("draft.head", x) if d.own_head else plain.times("head", plain.see("head input", head * float(np.float32(d.head_scale))))
    state = plain.times("draft.state", x)
    if scores.ndim == 3:
        return scores, np.stack([select(plain, *args) for args in zip(scores, state, token, strict=True)])
    return scores, select(plain, scores, state, token)


def select(plain, scores, state, token):
    d = plain.d
    plain.choices, words = [], []
    for i, row in enumerate(scores):
        if hasattr(d, "cap"):
            winners = np.argsort(-row, kind="stable")[:16]
        else:
            winners = np.array([j + 256 * row[j::256].argmax() for j in range(min(len(row), 256))])
        groups = np.argsort(-row[winners], kind="stable")[:d.best]
        allowed = np.isin(np.arange(len(winners)), groups)
        before = plain.weights("draft.pred").take(np.array([token]))[0]
        after = plain.weights("draft.succ").take(winners)
        plain.see("draft.pred", before)
        plain.see("draft.succ", after)
        fit = after @ plain.see("fit product", before * state[i])
        total = plain.see("total", row[winners] + plain.see("fit", fit))
        if hasattr(d, "cap"):
            total = d.cap * np.tanh(total / d.cap)
        plain.choices.append((winners, allowed, total))
        word = winners[np.where(allowed, total, -np.inf).argmax()]
        words.append(word)
        token = plain.weights.ids[word] if d.short else word
    return np.array(words)


def compare(passes, at, out):
    for i, (ids, allowed, total) in enumerate(passes.plainly.choices):
        for name, wanted in (("group winners", ids), ("candidates", allowed)):
            if name not in out or not np.array_equal(out[name][0, i], wanted):
                raise Differs(f"The {name} of draft {i + 1} differ from the plain draft model at position {at}.", 1.0)
        key = f"fit {i}"
        if key not in out:
            raise Differs(f"The fit of draft {i + 1} is missing at position {at}.", 1.0)
        passes.same(f"The scores with the fit of draft {i + 1}", "verify", at, out[key].ravel(), total)

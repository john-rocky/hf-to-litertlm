"""Overlapping draft passes as the first tokens leave the window."""
import numpy as np

from .errors import Differs
from .lengths import len_of


def block_rows(d, count):
    if d.kind == "copy":
        return 0
    if d.kind in ("dflash", "dflash2") or d.reserve_anchor:
        return count + 1
    return count if all(d.causal) else d.block


def draft_masks(s, c, d, at, width, kept):
    """Block rows follow the accepted prefix in time, but the whole pass in storage."""
    masks, offsets = {}, {}
    rows = d.rows(width - 1)
    keys = {s.outputs[f"kv_cache_k_{c.draft_start + i}"]: i for i in range(d.config.layers)}
    for op in s.graph.operators:
        if op.kind != "odml.sdpa_transposed" or op.inputs[1] not in keys:
            continue
        i, mask = keys[op.inputs[1]], op.inputs[3]
        start = offsets.get(i, 0)
        stop = offsets[i] = start + mask.shape[2]
        row = np.arange(start, stop)[:, None]
        slots = np.arange(mask.shape[-1])
        prefix = slots < at + kept
        if d.spark:
            prefix &= at + kept - slots <= d.windows[i]
        elif d.windows[i]:
            prefix = prefix & (slots > at + kept + row - d.windows[i])
        own = slots - (at + width)
        block = (own >= 0) & (own < rows)
        if d.causal[i]:
            block = block & (own <= row)
        wanted = np.broadcast_to(prefix | block, mask.shape)
        if mask in masks and not np.array_equal(masks[mask], wanted):
            raise Differs("Two draft layers share a mask but need different windows.", 1.)
        masks[mask] = wanted
    for i in range(d.config.layers):
        if offsets.get(i) != rows:
            raise Differs(f"The draft attention of layer {i} does not read all {rows} rows from its own cache.", 1.)
    return masks


def unchanged(name, port, before, after, at, width):
    """Padding and guesses can be written, but only inside the call's own rows."""
    axis = 2 if port.startswith("kv_cache_k_") else 3
    old, new = (np.moveaxis(x, axis, 0) for x in (before, after))
    end = at + width
    if not np.array_equal(old[:at], new[:at]) or not np.array_equal(old[end:], new[end:]):
        raise Differs(f"{name} changed {port} outside rows {at} through {end - 1}.", 1.)


def crossing(p):
    """Keep the original window. A gap of empty rows costs no decoder steps.
    The first tokens put distinct keys and values on the eviction boundary.
    A second turn starts over the dirty suffix of the first one.
    """
    if not p.c.window_layers or p.c.conv_layers or p.pictures:
        return
    room = len_of(p.model.signature(p.prompt))
    # Three overlapping passes, two single tokens and a split prompt.
    some = p.drafts // 2
    # After the last rejection the second prompt piece starts two slots
    # later. Its whole padded write and the following decode must fit.
    span = 1 + (1 + some) + p.w + 2 + max(p.w, room + 2, 5)
    first = min(p.c.window - 1, p.c.cache - span)
    if first < 0:
        return
    for cache in p.caches.values():
        cache.fill(0)
    p.write()
    at = 0
    while at < min(4, first):
        at = p.one("decode", at)
    # Zero decoder rows and zero taps also give zero draft keys and values.
    gap = first - at
    p.reply.scores.extend([None] * gap)
    p.reply.taps.extend([np.zeros(len(p.d.taps) * p.c.hidden)] * gap)
    p.states[first] = {}
    p.tokens[at:] = [0] * gap + [int(p.random.integers(p.c.vocab))]
    p.second = first + span
    at = first
    for right in (0, some, p.drafts):
        at = p.one("verify", at, right)
    at = p.one("decode", p.one("decode", at))
    at = p.one("verify", at, 0)
    # Use unrelated tokens for both pieces. Each has padding when room permits.
    p.second = at
    p.tokens[at:] = list(p.random.integers(p.c.vocab, size=3))
    at = p.one(p.prompt, at, piece=1)
    at = p.one(p.prompt, at, piece=2)
    p.one("decode", at)

    # Reuse the prefix through the first rejection, then change the conversation.
    back = first + 1
    del p.reply.scores[back:]
    del p.reply.taps[back:]
    p.states[back] = {}
    p.tokens[back:] = [(p.tokens[back] + 1) % p.c.vocab]
    p.second = back + span
    at = p.one("verify", back, some)
    p.one("decode", at)

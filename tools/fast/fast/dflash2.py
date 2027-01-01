"""DFlash 2 in a checking pass. The state stays in the draft model's coordinates."""

import numpy as np

from .dflash2_settings import BEST
from .graph import BOOL, INT32, OP, tfl
from .operators import HIDDEN_16

GROUPS = 256


def begin(call, x):
    d = call.drafter
    if getattr(d, "embed_eps", 0):
        x = call.target.norm(x, "embed_norm")
    if d.back:
        x = call.linear(x, "draft.unturn", d.config.hidden)
    return call.scaled(x, d.table_scale / d.state), d.state_config


def neighbours(count):
    """Pairs of row numbers after a zero row has been put in front."""
    return [row for i in range(count) for row in (i + 1, i)]


def mix(g, x, kernel, side):
    _, count, n = g.shapes[x]
    padded = g.concat([g.constant(np.zeros(n), [1, 1, n]), x], 1)
    pairs = g.reshape(g.gather(padded, g.integers(neighbours(count)), 1), [1, count, 2, n])
    factors = g.slice(kernel, [0, 0, 2 * side, 0], [1, count, 2, n])
    return g.op(OP.SUM, [g.multiply(pairs, factors), g.integers([2])], [1, count, n], options=tfl.ReducerOptionsT())


def around(call, x, name):
    """One projection gives four runs of groups in the order side, tap, group. Add the fixed part for all four together."""
    if call.drafter.kind != "dflash2":
        return x, lambda y: y
    g, base = call.g, call.drafter.bases[name]
    _, count, n = g.shapes[x]
    group = call.drafter.group
    width = 4 * (n // group)
    own = g.reshape(call.linear(x, name, width), [1, count, width, 1])
    shape = [1, 1, width, group]
    fixed = g.constant(base, shape)
    both = g.op(OP.ADD, [own, fixed], [1, count, width, group])
    kernel = g.reshape(both, [1, count, 4, n])
    return mix(g, x, kernel, 0), lambda y: mix(g, y, kernel, 1)


def candidates(call, scores, looped=False, limit=BEST):
    """The winner of each group, its score and whether it makes the cut. The earlier group wins a tie."""
    g, (_, count, vocab) = call.g, call.g.shapes[scores]
    groups = min(GROUPS, vocab)
    shape = [1, count, groups]
    if pad := -vocab % groups:
        tail = [1, count, pad]
        scores = g.concat([scores, g.constant(np.full(tail, HIDDEN_16), tail)], 2)
    rows = g.reshape(scores, [1, count, (vocab + groups - 1) // groups, groups])
    best = g.op(OP.REDUCE_MAX, [rows, g.integers([2])], shape, options=tfl.ReducerOptionsT())
    numbers = g.constant(range(groups), [1, 1, groups], INT32)  # with every axis of the result (Graph.whole_on_a_gpu)
    winners = call.largest(rows, 2)
    stride = g.constant([groups], [1, 1, 1] if looped else [], INT32)
    ids = g.add(g.multiply(winners, stride), numbers)
    g.sub.tensors[ids].name = "group winners"

    column, row = g.reshape(best, [*shape, 1]), g.reshape(best, [1, count, 1, groups])
    compare = lambda op: g.op(op, [row, column], [*shape, groups], BOOL)
    earlier = g.constant(np.tri(groups, k=-1), [1, 1, groups, groups], BOOL)
    ahead = g.select(earlier, compare(OP.GREATER_EQUAL), compare(OP.GREATER))
    rank = g.op(OP.SUM, [g.cast(ahead), g.integers([3])], shape, options=tfl.ReducerOptionsT())
    allowed = g.op(OP.LESS, [rank, g.number(limit)], shape, BOOL)
    g.sub.tensors[allowed].name = "candidates"
    return g.reshape(ids, [count * groups]), best, allowed


def choose(call, anchor, x):
    """The fit reads the full last norm, before the turn into the coordinates of the output matrix."""
    if getattr(call.c, "inkling", False):
        from .inkling_drafted import choose as inkling
        return inkling(call, anchor, x)
    g, d, count = call.g, call.drafter, call.drafts
    vocab = d.short or d.config.vocab
    head = call.linear(x, "draft.turn", d.config.hidden) if d.back and not d.own_head else x
    # A factor that the output matrix carries must come out before the fit is added.
    scores = call.linear(x, "draft.head", vocab) if d.own_head else call.linear(call.scaled(head, d.head_scale), "head", vocab)
    ids, best, allowed = candidates(call, scores, looped=bool(call.c.parts), limit=d.best)
    groups = g.shapes[best][-1]
    rank = d.selector
    lookup = lambda name, rows, at, size: g.op(OP.EMBEDDING_LOOKUP, [at, g.weight("draft." + name, [rows, rank])], [size, rank])
    after = g.reshape(lookup("succ", vocab, ids, count * groups), [count, groups, rank])
    state = call.linear(x, "draft.state", rank)
    words, word = [], anchor
    for i in range(count):
        row = lambda values: values if count == 1 else g.slice(values, [0, i, 0], [1, 1, g.shapes[values][-1]])
        before = lookup("listed" if i and d.short else "pred", vocab if i else d.config.vocab, word, 1)
        following = after if count == 1 else g.slice(after, [i, 0, 0], [1, groups, rank])
        fit = g.product(g.multiply(row(state), before), following)
        total = g.add(row(best), fit)
        g.sub.tensors[total].name = f"fit {i}"
        place = g.reshape(call.largest(g.select(row(allowed), total, g.number(HIDDEN_16)), 2), [1])
        word = call.picked(ids, g.add(place, g.integers([i * groups])) if i else place, 0)
        words.append(word)
    return g.reshape(g.concat(words, 0) if count > 1 else word, [1, count])

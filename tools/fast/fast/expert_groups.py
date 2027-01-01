"""Group-limited routing. Bias affects both choices and neither share."""
import numpy as np

from .graph import BOOL, INT32, OP, filled, tfl


def leaders(ranked, mixture):
    rows = ranked.reshape(len(ranked), mixture.groups, -1)
    pair = np.argpartition(rows, -2, axis=2)[:, :, -2:]
    best = np.take_along_axis(rows, pair, axis=2).sum(-1)
    winners = np.argsort(-best, axis=1, kind="stable")[:, :mixture.selected]
    return best, winners, pair


def restrict(ranked, mixture, winners=None):
    if winners is None:
        _, winners, _ = leaders(ranked, mixture)
    rows = ranked.reshape(len(ranked), mixture.groups, -1)
    allowed = np.zeros(rows.shape[:2], bool)
    np.put_along_axis(allowed, winners, True, axis=1)
    return np.where(allowed[..., None], rows, -np.inf).reshape(ranked.shape)


def mask(g, probabilities, corrected, m, compact=False, *, reuse=False):
    return selection(g, probabilities, corrected, m, compact, reuse=reuse)[0]


def selection(g, probabilities, corrected, m, compact=False, *, reuse=False):
    """Choose groups with TOPK. Form a small membership mask, one column per group."""
    _, t, n = g.shapes[corrected]
    groups, kept = m.groups, m.selected

    def top(x, k):
        shape = [*g.shapes[x][:-1], k]
        values = g.op(OP.TOPK_V2, [x, g.constant([k], [], INT32)], shape, options=tfl.TopKV2OptionsT())
        ids = g.tensor(shape, INT32)
        g.sub.operators[-1].outputs.append(ids)
        return values, ids

    grouped = two = g.reshape(corrected, [1, t * groups, n // groups])
    if n // groups > 2:
        two, _ = top(two, 2)
    sums = g.op(OP.SUM, [two, g.integers([2])], [1, t * groups], options=tfl.ReducerOptionsT())
    _, selected = top(g.reshape(sums, [1, t, groups]), kept)
    if reuse:
        assert t == 1
        # Broadcast the selected IDs along the group axis, keeping a singleton
        # last dimension for SELECT. TOPK still decides exact cutoff ties.
        ids = g.constant(range(groups), [1, groups, 1], INT32)
        matches = g.op(OP.EQUAL, [selected, ids], [1, groups, kept], BOOL)
        active = g.op(OP.REDUCE_ANY, [matches, g.integers([2])], [1, groups, 1], BOOL,
                      filled(tfl.ReducerOptionsT(), keepDims=True))
        masked = g.select(active, grouped, g.number(np.finfo('f4').min))
        return g.reshape(masked, [1, t, n]), selected
    if compact:
        # A tie at the cutoff must admit exactly the groups chosen by TOPK.
        ids = g.reshape(selected, [t, kept, 1])
        matches = g.op(OP.EQUAL, [ids, g.constant(range(groups), [1, 1, groups], INT32)], [t, kept, groups], BOOL)
        active = g.op(OP.REDUCE_ANY, [matches, g.integers([1])], [t, groups], BOOL, tfl.ReducerOptionsT())
    else:
        ids = g.reshape(g.cast(selected), [t, kept, 1])
        diff = g.op(OP.SUB, [ids, g.constant(range(groups), [1, 1, groups])], [t, kept, groups])
        one = g.op(OP.SUB, [g.number(1), g.each(OP.ABS, diff)], [t, kept, groups])
        hits = g.op(OP.SUM, [g.each(OP.RELU, one), g.integers([1])], [t, groups], options=tfl.ReducerOptionsT())
        active = g.op(OP.GREATER, [hits, g.number(0)], [t, groups], BOOL)
    rows = g.reshape(probabilities, [1, t * groups, n // groups])
    masked = g.select(g.reshape(active, [1, t * groups, 1]), rows, g.number(np.finfo('f4').min))
    return g.reshape(masked, [1, t, n]), selected


def picked(g, probabilities, numbers):
    """Use one vector of indices. Each token owns a consecutive range of columns."""
    _, t, n = g.shapes[probabilities]
    k = g.shapes[numbers][-1]
    if t == 1:
        return g.gather(probabilities, g.reshape(numbers, [k]), axis=2)
    offsets = g.constant(np.arange(t) * n, [1, t, 1], INT32)
    ids = g.reshape(g.add(numbers, offsets), [t * k])
    values = g.gather(g.reshape(probabilities, [1, t * n]), ids, axis=1)
    return g.reshape(values, [1, t, k])


def trials(m, batch):
    """Cycle through the groups, then the experts in each. Every expert visits every rank."""
    width = m.experts // m.groups
    for start in range(0, m.experts, batch):
        first = np.arange(start, min(start + batch, m.experts))[:, None]
        ranks = np.arange(m.experts)
        order = ((first // width + ranks // width) % m.groups) * width + (first + ranks) % width
        bias = (np.arange(m.experts) % 3) * .045
        probabilities = np.empty(order.shape)
        np.put_along_axis(probabilities, order, np.linspace(.85, .2, m.experts)[None], axis=1)
        probabilities -= bias
        yield np.log(probabilities / (1 - probabilities)), bias, order[:, :m.chosen]

    if m.selected < m.groups:
        # A single outstanding expert loses to the two strongest members of each winning group.
        probabilities = np.linspace(.74, .56, m.experts)[None]
        probabilities[0, -width:] = np.linspace(.09, .02, width)
        probabilities[0, -width] = .94
        bias = np.zeros(m.experts)
        bias[1] = .12
        order = np.argsort(-(probabilities + bias))[:, 1:m.chosen+1]
        yield np.log(probabilities / (1 - probabilities)), bias, order

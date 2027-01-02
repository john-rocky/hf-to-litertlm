"""Choose experts for one token by comparing all pairs of scores."""
import numpy as np

from .errors import Refused
from .forms import rank_limit
from .graph import BOOL, INT32, OP, filled, tfl


def by_rank(g, scores, n, k, vector=True, corrected=False, real=None):
    """Return one vector of indices for GATHER and its view for moe."""
    if why := rank_limit(n, k):
        raise Refused(why)
    rows = g.shapes[scores][-1]
    # The smallest half gap scales from 2^-24 to 2^-13. Even 17 times this multiplier fits.
    if corrected:
        scores = g.multiply(scores, g.number(2048.))
    row = g.reshape(scores, [1, 1, 1, rows])
    column = g.reshape(scores, [1, rows, 1, 1])
    pair = [1, rows, 1, rows]
    if real is not None and real < n:
        # A half difference can flush to zero even for distinct normal scores.
        greater = g.cast(g.op(OP.GREATER, [row, column], pair, BOOL))
        less = g.cast(g.op(OP.LESS, [row, column], pair, BOOL))
        d = g.subtract(greater, less)
        n = real
    else:
        d = g.op(OP.SUB, [row, column], pair)

    # Start at place i. A later winner moves us down one, an earlier loser up one.
    # A tie leaves both in place. The dense gate and padding never vote.
    i = np.arange(rows).reshape(1, rows, 1, 1)
    j = i.reshape(1, 1, 1, rows)
    sides = g.constant(np.where((i < n) & (j < n), np.sign(j - i), 0), pair)
    signed = g.each(OP.SIGN, g.multiply(d, sides))
    zero = g.number(0, [1])
    moves = g.multiply(g.op(OP.MAXIMUM, [signed, zero], pair), sides)

    def total(value, axis, shape):
        return g.op(OP.SUM, [value, g.integers([axis])], shape, options=filled(tfl.ReducerOptionsT(), keepDims=True))

    delta = total(moves, 3, list(i.shape))
    places = [1, rows, 1, k]
    # Extra rows have zero moves and an offset that never vanishes.
    offset = g.constant(np.where(i < n, i - np.arange(k), n), places)
    distance = g.each(OP.ABS, g.op(OP.ADD, [delta, offset], places))
    match = g.add(g.multiply(distance, g.number(-1, [1])), g.number(1, [1]))
    selected = g.multiply(g.op(OP.MAXIMUM, [match, zero], places), g.constant(i, list(i.shape)))
    # Flushing small differences can give several experts the same rank.
    numbers = total(selected, 1, [1, 1, 1, k])
    best = g.cast(g.op(OP.MINIMUM, [numbers, g.number((real or n) - 1)], [1, 1, 1, k]), INT32)
    line = g.reshape(best, [k]) if vector else None
    return line, g.reshape(best, [*g.shapes[scores][:-1], k])


def ranked(g, scores, n, k, probabilities=None, corrected=False, real=None):
    line, ids = by_rank(g, scores, n, k, corrected=corrected, real=real)
    # A correction changes only the choice. Never subtract it to recover the probability.
    values = g.gather(scores if probabilities is None else probabilities, line, axis=2)
    return values, ids

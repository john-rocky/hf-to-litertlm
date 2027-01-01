"""One triangular system per head. The decay of each key channel can differ."""
import numpy as np

from .delta_block import times, triangular_inverse
from .graph import OP
from .operators import heads_first


def halves(g, x, axis, count):
    """Split alternating key and query rows, or alternating left and right blocks."""
    return (g.gather(x, g.integers(range(i, count, 2)), axis) for i in (0, 1))


def local(g, query, key, take, logs, factored=False):
    """Form and solve the diagonal blocks. Only factor bounded FP32 decays."""
    b, n, d = g.shapes[key]
    # The key reads with -beta and writes without it.
    weighted = g.multiply(key, g.each(OP.NEG, take))
    pair = g.reshape(g.concat([weighted, query], 2), [b, n, 2, d])
    lower = np.tri(n)
    total = g.transpose(g.product(g.transpose(logs, [0, 2, 1]), g.constant(lower, [n, n])), [0, 2, 1])
    row = g.reshape(total, [b, 1, n, d])
    col = g.reshape(total, [b, n, 1, d])
    if factored:
        # Two adjacent reads use the keys at the end of their pair. The
        # first read undoes one log step, so its multiplier is at most exp(5).
        m = n // 2
        ends = g.gather(total, g.integers(range(1, n, 2)), 1)
        offset = g.subtract(total, g.gather(ends, g.integers(np.arange(n) // 2), 1))
        rows = g.multiply(pair, g.reshape(g.each(OP.EXP, offset), [b, n, 1, d]))
        rows = g.reshape(rows, [b, m, 4, d])
        anchor = g.reshape(ends, [b, m, 1, d])
    else:
        m, rows, anchor = n, pair, col
    diff = g.op(OP.SUB, [anchor, row], [b, m, n, d])
    mask = g.constant(lower[1::2] if factored else lower, [1, m, n, 1])
    decay = g.each(OP.EXP, g.multiply(diff, mask))
    earlier = g.multiply(decay, g.reshape(key, [b, 1, n, d]))
    products = g.reshape(g.product(rows, earlier), [b, 2 * n, n])
    kg, qh = halves(g, products, 1, 2 * n)
    inverse = triangular_inverse(g, g.multiply(kg, g.constant(np.tri(n, k=-1), [1, n, n])))
    share = g.multiply(qh, g.constant(lower, [1, n, n]))
    read = g.reshape(g.multiply(pair, g.each(OP.EXP, col)), [b, 2 * n, d])
    write = g.reshape(g.slice(earlier, [0, m - 1, 0, 0], [b, 1, n, d]), [b, n, d])
    fade = g.each(OP.EXP, g.slice(total, [0, n - 1, 0], [b, 1, d]))
    return inverse, share, read, write, fade


def join(g, first, second, cross):
    shape = g.shapes[cross]
    upper = g.concat([first, g.constant(np.zeros(shape), shape)], 2)
    lower = g.concat([cross, second], 2)
    return g.concat([upper, lower], 1)


def combine(g, inverse, coupling):
    """Only the new lower left block needs a solve on each side."""
    r, s = halves(g, inverse, 0, g.shapes[inverse][0])
    return join(g, r, s, times(g, times(g, s, coupling), r))


def merge(g, inverse, share, read, write, fade):
    """Across boundary m use exp(L_t - L_m) times exp(L_m - L_i).
    Only the lower left block needs a product. Both exponents are nonpositive.
    """
    count, n, _ = g.shapes[write]
    left, right = halves(g, read, 0, count)
    old, new = halves(g, write, 0, count)
    before, after = halves(g, fade, 0, count)
    kg, qh = halves(g, g.product(right, old), 1, 2 * n)
    inverse = combine(g, inverse, kg)
    share = join(g, *halves(g, share, 0, count), qh)
    return (inverse, share, g.concat([left, g.multiply(right, before)], 1),
            g.concat([g.multiply(old, after), new], 1), g.multiply(before, after))


def scan(g, state, value, take, parts):
    """Batch all local solves. Only the state passes from one block to the next."""
    _, h, d, _ = g.shapes[state]
    batches, n, _ = g.shapes[parts[0]]
    count = batches // h
    rhs = g.reshape(g.multiply(value, take), [batches, n, d])
    old = g.reshape(state, [h, d, d])
    outputs = []
    for i in range(count):
        indices = g.integers(range(i, batches, count)) if count > 1 else None
        inverse, share, read, write, fade, b = (
            g.gather(x, indices) if indices is not None else x for x in (*parts, rhs))
        kd, qd = halves(g, times(g, read, old), 1, 2 * n)
        delta = times(g, inverse, g.add(b, kd))
        outputs.append(g.add(qd, times(g, share, delta)))
        faded = g.multiply(old, g.reshape(fade, [h, d, 1]))
        old = g.add(faded, times(g, write, delta, left=True))
    out = g.concat(outputs, 1) if count > 1 else outputs[0]
    return g.transpose(out, [1, 0, 2]), g.reshape(old, g.shapes[state])


def update(g, state, q, k, v, beta, logs, *, factored=False, scale=False, tile=None):
    """Read both projections together. Keep the final write separate."""
    _, t, h, d = g.shapes[logs]
    if t < 2 or t & (t - 1):
        raise ValueError("Use a power of two for a block of prompt tokens.")
    n = min(16, t)

    def blocks(x):
        return g.reshape(heads_first(g, x, d), [h * (t // n), n, d])

    take = g.transpose(g.reshape(beta, [t, h, 1]), [1, 0, 2])
    parts = local(g, blocks(q), blocks(k), g.reshape(take, [h * (t // n), n, 1]), blocks(logs), factored)
    while n < min(t, tile or t):
        parts = merge(g, *parts)
        n *= 2
    if scale or n < t:
        return scan(g, state, g.reshape(heads_first(g, v, d), [h, t, d]), take, parts)
    inverse, share, read, write, fade = parts
    diagonal = g.op(OP.MUL, [g.reshape(fade, [h, d, 1]), g.constant(np.eye(d), [1, d, d])], [h, d, d])
    rows = g.reshape(g.concat([read, diagonal], 1), [1, h, 2 * t + d, d])
    past = times(g, rows, state)
    faded = g.slice(past, [0, 0, 2 * t, 0], [1, h, d, d])
    kd, qd = halves(g, g.reshape(past, [h, 2 * t + d, d]), 1, 2 * t)
    value = g.reshape(heads_first(g, v, d), [h, t, d])
    delta = times(g, inverse, g.add(g.multiply(value, take), kd))
    output = g.add(qd, times(g, share, delta))
    change = times(g, write, delta, left=True)
    return g.transpose(output, [1, 0, 2]), g.add(faded, g.reshape(change, [1, h, d, d]))

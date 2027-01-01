"""Write the two composites of a linear attention layer. The bodies use ordinary LiteRT operators.

The kernel sees log(-rate), but the body can use the original rate, avoiding a round trip through
the logarithm. Keep the time bias separate so the rows of the gates can share a projection.
"""
import numpy as np

from . import convolutions, gated_delta, recurrent, short_conv
from .graph import BOOL, OP, filled, tfl
from .operators import activated, unit


def projections(call, index, x):
    c, g = call.c, call.g
    p, h, d = f"{index}.", c.linear_heads, c.linear_value
    row = call.linear(x, p + "channels", c.channels)
    widths = dict(z=h * d, b=h, a=h)
    z_input = g.multiply(x, g.weight(p + "z_gain", [c.hidden])) if c.z_gain else x
    parts = [call.linear(z_input if group == "z" else x, p + group, sum(widths[n] for n in group)) for group in c.gate_groups]
    gates = g.concat(parts, 2) if len(parts) > 1 else parts[0]
    return row, gates


def layer(call, index, x):
    c, g, t = call.c, call.g, call.t
    conv, state = c.states(index)
    p, h, d = f"{index}.", c.linear_heads, c.linear_value
    row, gates = projections(call, index, x)
    if t > 1 and not hasattr(call, "real"):
        call.real = convolutions.real_tokens(g, call.mask, t)
    mask, count = call.real if t > 1 else (None, None)
    previous = call.port(conv, [1, c.conv_length - 1, c.channels])
    current = call.port(state, [1, h, gated_delta.KEY_WIDTH, d])
    mixed, history = convolve(g, c, row, previous, p + "filter", count)
    call.result(conv, history)
    y, new = matrix(g, c, p, mixed, gates, current, mask)
    call.result(state, new)
    return y


def softplus(b, a):
    negative = b.multiply(b.each(OP.ABS, a), b.number(-1))
    tail = b.each(OP.LOG, b.add(b.each(OP.EXP, negative), b.number(1)))
    return b.add(b.each(OP.RELU, a), tail)


def matrix(g, c, p, mixed, gates, current, mask, raw=None):
    """With (gain, epsilon) in raw, read the matrix before the final norm and gate. See late.py."""
    t, h, d = g.shapes[mixed][1], c.linear_heads, c.linear_value
    epsilon = raw[1] if raw else c.norm_eps
    inputs = [mixed, gates, g.weight(p + "a_log", [h]), g.weight(p + "a_bias", [h]), g.constant(np.full(d, raw[0]), [d]) if raw else g.weight(p + "out_norm", [d]), current]
    if mask is not None:
        inputs.append(mask)

    def body(b, mixed, gates, log, bias, gain, old, flag=None):
        keys = c.linear_keys * gated_delta.KEY_WIDTH
        q, k, v = split(b, mixed, [keys, keys, h * d])
        z, take, a = split(b, gates, [h * d, h, h])
        take = b.each(OP.LOGISTIC, take)
        a = b.add(a, bias)
        if c.log_rate:
            rate = b.multiply(b.each(OP.EXP, log), b.number(-1))
            decay = b.multiply(softplus(b, a), rate)
        else:
            soft = b.each(OP.LOG, b.add(b.each(OP.EXP, a), b.number(1)))
            large = b.op(OP.GREATER, [a, b.number(20)], b.shapes[a], BOOL)
            decay = b.multiply(b.select(large, a, soft), b.weight(p + "rate", [h]))
        if raw:  # The first row can wipe the matrix. Keep the cumulative sums precise behind it.
            decay = b.op(OP.MAXIMUM, [decay, b.number(-90)], b.shapes[decay])
        if flag is not None:
            take, decay, q = (b.multiply(y, flag) for y in (take, decay, q))
        q, k = (normalized(b, y, c) for y in (q, k))
        if c.linear_mean:
            q = b.multiply(q, b.number(1 / gated_delta.KEY_WIDTH))
            k = b.multiply(k, b.number(gated_delta.KEY_WIDTH ** -0.5))
        else:
            q = b.multiply(q, b.number(gated_delta.KEY_WIDTH ** -0.5))
        v = b.reshape(v, [1, t, h, d])
        y, new = update(b, q, k, v, take, decay, old)
        y = b.multiply(unit(b, b.reshape(y, [t * h, d]), epsilon), gain)
        return b.multiply(b.reshape(y, [1, t, h * d]), activated(b, z, "silu")), new

    attributes = recurrent.attributes(c)
    attributes["norm_eps"] = float(np.float32(epsilon))
    return g.composite(gated_delta.NAME, inputs, [[1, t, h * d], g.shapes[current]], attributes, body)


def convolve(g, c, row, previous, name, count, in_place=True):
    """Without `in_place` by ordinary operators, for a graph whose states lie in two buffers that change places."""
    _, t, n = g.shapes[row]
    length = c.conv_length
    settings = recurrent.conv_attributes(c) if c.linear_heads else dict(conv_L_cache=length, is_gated=False, use_silu=False)

    def body(b, x, state, weight, count=None):
        joined = b.concat([state, x], 1)
        new = convolutions.last_rows(b, joined, length - 1, count)
        y = convolutions.depthwise(b, joined, name, length)
        return (activated(b, y, "silu") if settings["use_silu"] else y), new

    if not in_place:
        return body(g, row, previous, None, count)
    inputs = [row, previous, g.weight(name, [1, length, n])] + ([] if count is None else [count])
    return g.composite(short_conv.NAME, inputs, [[1, t, n], g.shapes[previous]], settings, body)


def split(g, x, widths):
    t = g.shapes[x][1]
    return [g.slice(x, [0, 0, sum(widths[:i])], [1, t, n]) for i, n in enumerate(widths)]


def normalized(g, x, c):
    width, t = c.key_width, g.shapes[x][1]
    x = g.reshape(x, [1, t, c.linear_keys, width])
    squares = g.op(OP.MEAN if c.linear_mean else OP.SUM, [g.multiply(x, x), g.integers([3])], g.shapes[x][:-1], options=tfl.ReducerOptionsT())
    squares = g.reshape(g.add(squares, g.number(c.norm_eps / width if c.linear_mean else c.norm_eps)), [1, t, c.linear_keys, 1])
    y = g.multiply(x, g.each(OP.RSQRT, squares))
    if c.linear_heads == c.linear_keys:
        return y
    grouped = g.reshape(y, [t, c.linear_keys, 1, width])
    return g.reshape(g.concat([grouped] * (c.linear_heads // c.linear_keys), 2), [1, t, c.linear_heads, width])


def update(g, q, k, v, take, decay, state):
    """For one token, fade the matrix first. Ask the new matrix with q after adding the correction."""
    _, t, h, d = g.shapes[v]
    width = g.shapes[k][-1]
    if t > 1:
        return chunks(g, q, k, v, take, decay, state)

    def read(matrix, column):
        product = g.multiply(matrix, column)
        return g.op(OP.SUM, [product, g.integers([2])], [1, h, d], options=tfl.ReducerOptionsT())

    faded = g.multiply(state, g.reshape(g.each(OP.EXP, decay), [1, h, 1, 1]))
    q, k = (g.reshape(x, [1, h, width, 1]) for x in (q, k))
    delta = g.multiply(g.subtract(g.reshape(v, [1, h, d]), read(faded, k)), g.reshape(take, [1, h, 1]))
    change = g.op(OP.MUL, [k, g.reshape(delta, [1, h, 1, d])], g.shapes[state])
    new = g.add(faded, change)
    # When LiteRT inlines the composite, a result that is still read inside
    # its body can lose its buffer. Give the state its own final write.
    return read(new, q), g.add(new, g.number(0))


def times(g, a, b, left=False):
    shape = g.shapes[a][:-2] + [g.shapes[a][-1 if left else -2], g.shapes[b][-1]]
    options = filled(tfl.BatchMatMulOptionsT(), adjX=left)
    return g.op(OP.BATCH_MATMUL, [a, b], shape, options=options)


def triangular_inverse(g, a):
    """Invert I - A for strictly lower A. Each step joins two neighboring blocks.
    For diagonal inverses R and S, the lower left block is S times the coupling times R.
    This avoids the large powers of A that can arise from repeated keys.
    """
    n = g.shapes[a][-1]
    shape = [1] * (len(g.shapes[a]) - 2) + [n, n]
    eye = g.constant(np.eye(n), shape)
    rows, cols = np.indices((n, n))
    for level in range((n - 1).bit_length()):
        mask = ((rows ^ cols) >> level) == 1
        cross = g.multiply(a, g.constant(mask, shape))
        inverse = g.add(cross, eye) if not level else g.add(inverse, times(g, times(g, inverse, cross), inverse))
    return inverse


def chunks(g, q, k, v, take, decay, state):
    """Solve the triangular system for at most 64 successive corrections at once.
    The outputs use only earlier corrections and their own, and only the end matrix goes on."""
    _, t, h, d = g.shapes[v]
    width = g.shapes[k][-1]
    n = min(64, 1 << (t - 1).bit_length())
    count = (t + n - 1) // n

    def groups(y):
        tail = g.shapes[y][3:]
        y = g.transpose(g.reshape(y, [t, h, *tail]), [1, 0] + ([2] if tail else []))
        if (extra := count * n - t):
            shape = [h, extra, *tail]
            y = g.concat([y, g.constant(np.zeros(shape), shape)], 1)
        return g.reshape(y, [h, count, n, *tail])

    def column(x):
        return g.reshape(x, [*g.shapes[x], 1])

    q, k, v, take, decay = map(groups, (q, k, v, take, decay))
    total = g.op(OP.CUMSUM, [decay, g.constant([2], [], tfl.TensorType.INT32)], g.shapes[decay], options=tfl.CumsumOptionsT())
    diff = g.op(OP.SUB, [column(total), g.reshape(total, [h, count, 1, n])], [h, count, n, n])
    lower = g.constant(np.tri(n), [1, 1, n, n])
    fade = g.multiply(g.each(OP.EXP, g.multiply(diff, lower)), lower)
    weighted = g.multiply(k, column(take))
    a = g.multiply(g.multiply(g.product(weighted, k), fade), g.constant(-np.tri(n, k=-1), [1, 1, n, n]))
    inverse = triangular_inverse(g, a)
    value = times(g, inverse, g.multiply(v, column(take)))
    past = times(g, inverse, g.multiply(weighted, column(g.each(OP.EXP, total))))
    old, outputs = g.reshape(state, [h, width, d]), []
    for i in range(count):
        def part(x):
            tail = g.shapes[x][2:]
            start = [0, i] + [0] * len(tail)
            return g.reshape(g.slice(x, start, [h, 1, *tail]), [h, *tail])

        query, key, scale = part(q), part(k), part(total)
        share = g.multiply(g.product(query, key), part(fade))
        delta = g.subtract(part(value), times(g, part(past), old))
        earlier = times(g, g.multiply(query, column(g.each(OP.EXP, scale))), old)
        outputs.append(g.add(earlier, times(g, share, delta)))
        last = g.slice(scale, [0, n - 1], [h, 1])
        faded = g.multiply(old, column(g.each(OP.EXP, last)))
        rest = g.each(OP.EXP, g.op(OP.SUB, [last, scale], [h, n]))
        old = g.add(faded, times(g, g.multiply(key, column(rest)), delta, left=True))
    out = outputs[0] if count == 1 else g.concat(outputs, 1)
    if count * n != t:
        out = g.slice(out, [0, 0, 0], [h, t, d])
    return g.transpose(out, [1, 0, 2]), g.reshape(old, g.shapes[state])

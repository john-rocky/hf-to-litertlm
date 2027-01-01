"""A delta update whose retention varies along the key axis."""
import numpy as np

from . import convolutions, delta_block, kimi_block
from .graph import OP, filled, tfl
from .operators import rms_norm


def retention(c, weight, x, p):
    rate = -weight(p + "rate")[..., None]
    logits = weight(p + "forget").times(x) + weight(p + "a_bias")
    logits = logits.reshape(*x.shape[:-1], c.linear_heads, c.key_width)
    with np.errstate(over="ignore"):
        return np.exp(c.lower_bound / (1 + np.exp(-rate * logits)))


def layer(call, index, x):
    g, c, t = call.g, call.c, call.t
    p, h, d = f"{index}.", c.linear_heads, c.linear_value
    conv, state = c.states(index)
    if t > 1 and index == c.conv_layers[0]:
        call.real = convolutions.real_tokens(g, call.mask, t)
    mask, count = call.real if t > 1 else (None, None)
    history = call.port(conv, [1, 3, c.channels])
    old = call.port(state, [1, h, d, d])
    if call.form.projection == "joined":
        row = call.linear(x, p + "qkv", c.channels)
    else:
        row = g.concat([call.linear(x, p + part, h * d) for part in "qkv"], 2)
    z = g.each(OP.LOGISTIC, call.linear(x, p + "output_gate", h * d))
    take = g.each(OP.LOGISTIC, call.linear(x, p + "b", h))
    forget = call.linear(x, p + "forget", h * d)
    mixed, history = delta_block.convolve(g, c, row, history, p + "filter", count, call.form.cache == "operator")
    call.result(conv, history)
    joined = getattr(call.form, "kimi_norm", None) == "joined"
    direct = call.decode and getattr(call.form, "kimi_read", None) == "direct"
    pair = t == 1 and (direct or getattr(call.form, "kimi_step", None) == "pair")
    rms = getattr(call.form, "kimi_unit" if call.decode else "kimi_heads", None) == "rms"
    if rms:
        q, k, v = by_rms(g, mixed, c)
    elif joined:
        q, k, v = normalized(g, mixed, c, pair)
    else:
        q, k, v = delta_block.split(g, mixed, [h * d] * 3)
    if joined:
        shape = [1, h, d, 1] if t == 1 else [1, t, h, d]
        rate = g.weight(p + "positive_rate", [1, h, 1, 1] if t == 1 else [1, 1, h, 1])
        logits = g.add(forget, g.weight(p + "a_bias", [h * d]))
        u = g.multiply(g.reshape(logits, shape), rate)
        decay = g.multiply(g.each(OP.LOGISTIC, u), g.number(c.lower_bound))
    else:
        rate = g.weight(p + "rate", [1, 1, h, 1])
        u = g.add(forget, g.weight(p + "a_bias", [h * d]))
        u = g.multiply(g.reshape(u, [1, t, h, d]), rate)
        decay = g.multiply(g.each(OP.LOGISTIC, g.each(OP.NEG, u)), g.number(c.lower_bound))
    if mask is not None:
        take = g.multiply(take, mask)
        decay = g.multiply(decay, g.reshape(mask, [1, t, 1, 1]))
    if not (joined or rms):
        q = g.multiply(delta_block.normalized(g, q, c), g.number(d ** -0.5))
        k = delta_block.normalized(g, k, c)
    if t > 1 and getattr(call.form, "kimi", None) == "block":
        options = {}
        if call.form.kimi_decay == "factored" and c.lower_bound >= -5:
            options["factored"] = True
        if call.form.kimi_state == "scale":
            options["scale"] = True
        if call.form.kimi_scan == "tiles":
            options["tile"] = 128
        y, new = kimi_block.update(g, old, q, k, v, take, decay, **options)
    elif direct:
        y, new = two_reads(g, old, q, k, v, take, g.each(OP.EXP, decay))
    elif pair:
        y, new = paired(g, old, q, k, v, take, g.each(OP.EXP, decay))
    else:
        y, new = update(g, old, q, k, v, take, g.each(OP.EXP, decay))
    call.result(state, new)
    y = rms_norm(g, g.reshape(y, [1, t * h, d]), g.weight(p + "out_norm", [d]), c)
    return g.multiply(g.reshape(y, [1, t, h * d]), z)


def by_rms(g, mixed, c):
    """gain / sqrt(mean(x²) + eps/d) = 1 / sqrt(sum(x²) + eps)."""
    from dataclasses import replace

    h, d = c.linear_heads, c.linear_value
    t = g.shapes[mixed][1]
    if t > 1:
        rows = g.reshape(mixed, [1, t, 3 * h, d])

        def part(i):
            return g.slice(rows, [0, 0, i * h, 0], [1, t, h, d])

        def head(i, scale, factor):
            # Slice before the RMS to avoid copying the double-width result.
            # The second factor for q also accounts for the rounded query scale.
            if d.bit_length() % 2:
                factor = 1.
            gain = g.constant(np.full(d, scale / factor), [d])
            g.sub.tensors[gain].name = "kimi_head_gain"
            x = rms_norm(g, part(i), gain, replace(c, norm_eps=c.norm_eps / d))
            return g.multiply(x, g.number(factor)) if factor != 1 else x

        # Minimize |x * float32(scale/x) - scale| over FP32 x in [1, 2).
        unit = d ** -.5
        q = head(0, unit * float(np.float32(unit)), 1.0016623735427856)
        k = head(1, unit, 1.0812983512878418)
        return q, k, part(2)

    rows = g.reshape(mixed, [1, 3 * h, 1, d])
    shape = [1, h, 1, d]
    both = g.slice(rows, [0] * 4, [1, 2 * h, 1, d])
    # For odd exponents, the closest float to 1/sqrt(2) would change the
    # double-precision proof. Two float32 factors give relative error < 9e-15.
    # Chosen by minimizing |x * float32(1/sqrt(2)/x) - 1/sqrt(2)| on [1, 1.125).
    factor = 1.0812983512878418 if d.bit_length() % 2 == 0 else 1.
    gain = g.constant(np.full(d, d ** -.5 / factor), [d])
    both = rms_norm(g, both, gain, replace(c, norm_eps=c.norm_eps / d))
    if factor != 1:
        both = g.multiply(both, g.number(factor))
    q = g.multiply(g.slice(both, [0] * 4, shape), g.number(d ** -.5))
    k = g.slice(both, [0, h, 0, 0], shape)
    return q, k, g.slice(rows, [0, 2 * h, 0, 0], shape)


def two_reads(g, state, q, k, v, beta, keep):
    _, h, d, _ = g.shapes[state]
    row, col = [1, h, 1, d], [1, h, d, 1]
    faded = g.multiply(state, g.reshape(keep, col))
    past = kimi_block.times(g, g.reshape(k, row), faded)
    delta = g.multiply(g.subtract(g.reshape(v, row), past), g.reshape(beta, [1, h, 1, 1]))
    change = g.op(OP.MUL, [g.reshape(k, col), delta], g.shapes[state])
    new = g.add(faded, change)
    return kimi_block.times(g, g.reshape(q, row), new), new


def normalized(g, mixed, c, pair):
    """Keep the two sets of heads adjacent through the reduction and reciprocal."""
    t, h, d = g.shapes[mixed][1], c.linear_heads, c.linear_value
    if t == 1:
        shape = [1, 3 * h, 1, d] if pair else [1, 3 * h, d, 1]
        heads, width = 1, 3 if pair else 2
    else:
        shape = [1, t, 3 * h, d]
        heads, width = 2, 3
    rows = g.reshape(mixed, shape)

    def cut(x, first, count):
        start, size = [0] * 4, shape.copy()
        start[heads], size[heads] = first * h, count * h
        return g.slice(x, start, size)

    both = cut(rows, 0, 2)
    small = g.shapes[both].copy()
    small[width] = 1
    norm = g.op(OP.SUM, [g.each(OP.SQUARE, both), g.integers([width])], small,
                options=filled(tfl.ReducerOptionsT(), keepDims=True))
    scale = g.each(OP.RSQRT, g.add(norm, g.number(c.norm_eps)))
    # Apply the query scale to one number per head before broadcasting.
    gains = [1] * 4
    gains[heads] = 2 * h
    factors = g.constant(np.repeat([d ** -0.5, 1], h), gains)
    both = g.multiply(both, g.multiply(scale, factors))
    return cut(both, 0, 1), cut(both, 1, 1), cut(rows, 2, 1)


def update(g, state, *inputs):
    """Scale rows, read with k, add the rank-one correction, then read with q.
    Keep values contiguous so both reads reduce a product along the key axis.
    """
    _, h, d, _ = g.shapes[state]
    t = g.shapes[inputs[3]][1]
    shapes = [[1, h, d, 1], [1, h, d, 1], [1, h, d], [1, h, 1], [1, h, d, 1]]
    rows = [g.reshape(x, [1, t, int(np.prod(s))]) for x, s in zip(inputs, shapes)] if t > 1 else inputs

    def token(x, shape):
        if t > 1:
            x = g.slice(x, [0, i, 0], [1, 1, g.shapes[x][-1]])
        return g.reshape(x, shape)

    def read(x, column):
        return g.op(OP.SUM, [g.multiply(x, column), g.integers([2])], [1, h, d], options=tfl.ReducerOptionsT())

    outputs = []
    for i in range(t):
        q, k, v, beta, keep = (token(x, s) for x, s in zip(rows, shapes))
        faded = g.multiply(state, keep)
        residual = g.multiply(g.subtract(v, read(faded, k)), beta)
        outer = g.op(OP.MUL, [k, g.reshape(residual, [1, h, 1, d])], g.shapes[state])
        state = g.add(faded, outer)
        outputs.append(read(state, q))
    return (g.concat(outputs, 1) if t > 1 else outputs[0]), g.add(state, g.number(0))


def paired(g, state, q, k, v, beta, keep):
    """Both rows read the faded state. Only the key writes the correction."""
    _, h, d, _ = g.shapes[state]
    row, col = [1, h, 1, d], [1, h, d, 1]
    faded = g.multiply(state, g.reshape(keep, col))
    pair = g.concat([k, q], 2) if g.shapes[k] == row else g.reshape(g.concat([k, q], 3), [1, h, 2, d])
    past = kimi_block.times(g, pair, faded)
    kd = g.slice(past, [0, 0, 0, 0], row)
    qd = g.slice(past, [0, 0, 1, 0], row)
    delta = g.multiply(g.subtract(g.reshape(v, row), kd), g.reshape(beta, [1, h, 1, 1]))
    dot = g.op(OP.SUM, [g.multiply(q, k), g.integers([3])], g.shapes[q][:-1] + [1], options=filled(tfl.ReducerOptionsT(), keepDims=True))
    y = g.add(qd, g.multiply(delta, g.reshape(dot, [1, h, 1, 1])))
    change = g.op(OP.MUL, [g.reshape(k, col), delta], g.shapes[state])
    return y, g.add(faded, change)

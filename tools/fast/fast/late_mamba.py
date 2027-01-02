"""Mamba layers beside a draft model.

late.py keeps the rows of a checking pass in queues until the next call knows how many were right. Here they are the
channels of the convolution and the time steps.

For a checking pass let S be the committed matrix and F the product of all fades through a new row. Its matrix is
F S + R, and R follows the same recurrence from zero. Nothing reads the matrix on its way, so one question to S for
each row is enough. The questions stand behind the committed rows in one operator, and a second one computes R.
"""
import numpy as np

from .mamba_step import convolve, gated, projections, recurrence, scales, split, time_step
from .operators import activated

EMPTY = -200  # exp of it is zero in 32 bits


def heads(g, x, width):
    _, t, n = g.shapes[x]
    return g.transpose(g.reshape(x, [1, t, n // width, width]), [0, 2, 1, 3])


def update(call, parts, take, fade, previous):
    """One recurrence over rows [1, T, ...]. The values go in 2^60 times as large, and the step as much smaller: see scales()."""
    g, c = call.g, call.c
    up, down = call.scales
    u, k, q = parts
    q, k = (heads(g, x, c.state_size) for x in (q, k))
    v = g.multiply(heads(g, u, c.mamba_state[-1]), up)
    take, fade = (g.transpose(x, [0, 2, 1]) for x in (g.multiply(take, down), fade))
    y, new = recurrence(g, [q, k, v, take, fade], previous)
    return g.reshape(g.transpose(y, [0, 2, 1, 3]), g.shapes[u]), new


def layer(call, index, x, last):
    from .late import prefix_factors

    g, c, w = call.g, call.c, call.drafts + 1
    name, h, d, s = f"{index}.", c.mamba_heads, c.mamba_width, c.state_size
    conv, state = c.states(index)
    checking = call.kind == "verify"
    if index == c.conv_layers[0]:
        call.prepare()
        call.scales = scales(g)
    z, channels, time = projections(call, index, x, last)
    rows, times = call.delayed(channels), call.delayed(time)
    mixed, history = convolve(g, rows, call.port(conv, [1, 3, c.channels]), name, call.end)
    call.result(conv, history)
    previous = call.port(state, [1, *c.mamba_state])
    widths = [h * d, c.groups * s, c.groups * s]
    rate = g.weight(name + "rate", [h])
    step = g.multiply(time_step(g, c, name, times), call.taken)
    fade = g.multiply(step, rate)
    if not checking:
        parts = split(g, mixed, widths)
        y, new = update(call, parts, step, fade, previous)
        call.result(state, new)
        if last:
            return None
        y, u = (call.select_rows(a, call.behind) for a in (y, parts[0]))
    else:
        def zeros(n):
            return g.constant(np.zeros((w, n)), [1, w, n])

        own = g.add(call.filtered(history, channels, name + "filter"), g.weight(name + "conv_bias", [1, 1, c.channels]))
        own = activated(g, own, "silu")
        u, k, q = split(g, own, widths)
        questions = g.concat([mixed, g.concat([zeros(sum(widths[:2])), q], 2)], 1)
        y, new = update(call, split(g, questions, widths), *(g.concat([a, zeros(h)], 1) for a in (step, fade)), previous)
        call.result(state, new)
        y = g.slice(y, [0, w, 0], [1, w, h * d])
        step = time_step(g, c, name, time)
        fade = g.multiply(step, rate)
        y = g.multiply(y, prefix_factors(g, fade, d))
        # The second operator owns separate memory. Row zero empties it.
        keep, empty = np.ones((w, 1)), np.zeros((w, 1))
        keep[0], empty[0] = 0, EMPTY
        fade = g.add(g.multiply(fade, g.constant(keep, [1, w, 1])), g.constant(empty, [1, w, 1]))
        rest, scratch = update(call, (u, k, q), step, fade, previous)
        call.result(f"w_prime_{index}", scratch)
        y = g.add(y, rest)
    skip = g.multiply(heads(g, u, d), g.weight(name + "skip", [1, h, 1, 1]))
    y = g.add(y, g.reshape(g.transpose(skip, [0, 2, 1, 3]), g.shapes[u]))
    return gated(call, name, y, z)

"""The two state updates on a GPU and the independent recurrence for the proof."""

import math

import numpy as np
from flatbuffers import flexbuffers

from . import convolutions, gated_delta, mamba, short_conv
from .delta_block import split
from .graph import BOOL, OP
from .operators import activated, rms_norm


def convolve(g, row, previous, name, count):
    _, t, n = g.shapes[row]

    def body(b, x, state, weight, bias, count=None):
        joined = b.concat([state, x], 1)
        new = convolutions.last_rows(b, joined, 3, count)
        mixed = convolutions.depthwise(b, joined, name + "filter", 4)
        return activated(b, b.add(mixed, bias), "silu"), new

    inputs = [row, previous, g.weight(name + "filter", [1, 4, n]), g.weight(name + "conv_bias", [1, 1, n])]
    if count is not None:
        inputs.append(count)
    return g.composite(short_conv.NAME, inputs, [[1, t, n], g.shapes[previous]], mamba.CONV, body)


def scales(g):
    """Two powers of two whose product is one: v goes in 2^60 times as large and the step 2^60 times as small, so that the prediction which the kernel
    subtracts from v is negligible. A file with this form asks for 32-bit numbers, and they hold both."""
    return g.number(2.**60), g.number(2.**-60)


def joined_input(call, x, name, last):
    """The gate, the input of the convolution and the time steps from one product. A prompt that ends at the cache of this layer reads no gate."""
    g, c = call.g, call.c
    widths = c.mamba_heads * c.mamba_width, c.channels, c.mamba_heads
    row = call.linear(x, name + "in_proj", sum(widths))
    return [None if last and i == 0 else g.slice(row, [0, 0, sum(widths[:i])], [1, call.t, n]) for i, n in enumerate(widths)]


def projections(call, index, x, last):
    """The gate, the channels of the convolution and the time steps of the rows of x."""
    g, c, name = call.g, call.c, f"{index}."
    h, width = c.mamba_heads, c.mamba_heads * c.mamba_width
    if c.blocks and call.form.mamba_input == "joined":
        return joined_input(call, x, name, last)
    if c.blocks:
        z = None if last else call.linear(x, name + "z", width)
        channels = call.linear(x, name + "channels", c.channels)
        return z, channels, call.linear(x, name + "dt", h)
    return split(g, call.linear(x, name + "mamba", width + c.channels + h), [width, c.channels, h])


# 2 * atanh(t) / t in powers of t * t, up to t = 1/3, within 1.6e-7 of its size.
SERIES = 1.9999996708723606, 0.6667600283772155, 0.39589461674590226, 0.3422605048265855


def small_step(g, x):
    """log(1 + exp(x)) = max(x, 0) + log(1 + exp(-|x|)), and the logarithm as 2 * atanh(t) with t = u / (2 + u), u = exp(-|x|).

    A sum with 1 loses a small u: at a step of 1e-5 a hundredth of it in 32 bits, and a GPU's logarithm near 1 may be off by more. Here every
    number keeps its own size."""
    u = g.each(OP.EXP, g.multiply(g.each(OP.ABS, x), g.number(-1)))
    t = g.op(OP.DIV, [u, g.add(u, g.number(2))], g.shapes[x])
    square = g.multiply(t, t)
    y = g.number(SERIES[-1])
    for a in SERIES[-2::-1]:
        y = g.add(g.multiply(square, y), g.number(a))
    return g.add(g.each(OP.RELU, x), g.multiply(t, y))


def time_step(g, c, name, time):
    """log(1 + exp(time + bias)), head by head."""
    time = g.add(time, g.weight(name + "dt_bias", [c.mamba_heads]))
    return small_step(g, time)


def recurrence(g, inputs, previous):
    """gated_delta_update on q, k, v, the step, the fade and the matrices. Returns the answers and the new matrices."""
    q, k, v, take, fade = inputs
    h = g.shapes[take][1]
    if g.shapes[v][1] != h:
        # The five parts of one head share its step and decay (modeling_nemotron_h.py:395-402).
        rows = g.integers(np.repeat(np.arange(h), 5))
        take, fade = (g.gather(x, rows, 1) for x in (take, fade))
    y = g.op(OP.CUSTOM, [q, k, v, take, fade, previous], g.shapes[v])
    op = g.sub.operators[-1]
    g.model.schema.operatorCodes[op.opcodeIndex].customCode = b"gated_delta_update"
    op.customOptions = np.frombuffer(bytes(flexbuffers.Dumps(gated_delta.PLAIN)), "u1")
    new = g.tensor(g.shapes[previous])
    op.outputs.append(new)
    return y, new


def gated(call, name, y, z):
    """The gate and the norm behind the recurrence, on [1, T, width]."""
    g, c = call.g, call.c
    _, t, width = g.shapes[y]
    y = g.multiply(y, activated(g, z, "silu"))
    if c.blocks and c.groups > 1:
        grouped = g.reshape(y, [1, t, c.groups, width // c.groups])
        unit = rms_norm(g, grouped, g.constant(np.ones(width // c.groups), [width // c.groups]), c)
        return g.multiply(g.reshape(unit, g.shapes[y]), g.weight(name + "out_norm", [width]))
    return rms_norm(g, y, g.weight(name + "out_norm", [width]), c) if c.mamba_norm else y


def layer(call, index, x, last):
    g, c, t = call.g, call.c, call.t
    name, h, d, s = f"{index}.", c.mamba_heads, c.mamba_width, c.state_size
    conv, state = c.states(index)
    if index == c.conv_layers[0]:
        call.scales = scales(g)
        call.real = convolutions.real_tokens(g, call.mask, t) if t > 1 else (None, None)
    up, down = call.scales
    mask, count = call.real
    z, channels, time = projections(call, index, x, last)
    mixed, new = convolve(g, channels, call.port(conv, [1, 3, c.channels]), name, count)
    call.result(conv, new)

    shared = c.blocks and t == 1 and h * d % s == 0
    if not shared:
        u, k, q = split(g, mixed, [h * d, c.groups * s, c.groups * s])

    def heads(a, shape):
        if t == 1:
            return g.reshape(a, [1, shape[0], 1, *shape[1:]])
        return g.transpose(g.reshape(a, [1, t, *shape]), [0, 2, 1, *range(3, len(shape) + 2)])

    dt = time_step(g, c, name, time)
    if mask is not None:
        dt = g.multiply(dt, mask)
    short = call.short
    if short:
        # Scale before the copy so the producer has just one reader.
        # The smallest positive log(1 + exp(x)) here exceeds 2^-24 in float32.
        take = g.transpose(g.multiply(dt, down), [0, 2, 1])
        fade = g.multiply(g.multiply(take, up), g.weight(name + "rate", [1, h, 1]))
    elif c.blocks and t == 1:
        step = heads(dt, [h])
        fade = g.multiply(step, g.weight(name + "rate", [1, h, 1]))
        take = g.multiply(step, down)
    else:
        fade = heads(g.multiply(dt, g.weight(name + "rate", [h])), [h])
        take = heads(g.multiply(dt, down), [h])
    same = short and d == s
    if shared:
        if not same:
            u = g.slice(mixed, [0, 0, 0], [1, 1, h * d])
        rows = g.reshape(mixed, [1, c.channels // s, 1, s])
        if same:
            u = g.slice(rows, [0, 0, 0, 0], [1, h, 1, d])
        k, q = (g.slice(rows, [0, offset, 0, 0], [1, c.groups, 1, s]) for offset in (h * d // s, h * d // s + c.groups))
    else:
        q, k = (heads(a, [c.groups, s]) for a in (q, k))
    matrices, _, columns = c.mamba_state
    if short and not same and matrices == h:
        # The update already needs scaled values. Undo that power of two only for the skip.
        v = heads(g.multiply(u, up), [h, d])
        values = g.multiply(v, down)
    else:
        values = heads(u, [matrices, columns])
        v = g.multiply(values, up)
    previous = call.port(state, [1, *c.mamba_state])
    y, new = recurrence(g, [q, k, v, take, fade], previous)
    call.result(state, new)
    if last:
        return
    if matrices == h:
        y = g.add(y, g.multiply(values, g.weight(name + "skip", [1, h, 1, 1])))
    if t > 1:
        y = g.transpose(y, [0, 2, 1, 3])
    if matrices != h:
        shape = [1, t, h, d]
        skip = g.multiply(g.reshape(u, shape), g.weight(name + "skip", [1, 1, h, 1]))
        y = g.add(g.reshape(y, shape), skip)
    return gated(call, name, g.reshape(y, g.shapes[z]), z)


def small_steps(c, graph):
    """Whether a Mamba or Olmicro graph computes its steps with the series of small_step."""
    from .old_graph import constant

    if not (c.mamba_heads or c.channels_apart):
        return False
    added = {x.values().item() for op in graph.operators if op.kind == "ADD" for x in op.inputs
             if constant(graph, x) and x.type == "FLOAT32" and math.prod(x.shape) == 1}
    return added.issuperset(np.float32(SERIES[:-1]).tolist())


def steps(xp, x, by_series):
    """log(1 + exp(x)), or what the graph writes for it. The series is off by 1.6e-7 of its value, which a comparison in 64 bits sees."""
    if not by_series:
        return xp.logaddexp(0, x)
    u = xp.exp(-abs(x))
    t = u / (u + 2)
    y = float(np.float32(SERIES[-1]))
    for a in SERIES[-2::-1]:
        y = t * t * y + float(np.float32(a))
    y = (x + abs(x)) / 2 + t * y
    if xp is np and not (abs(y - np.logaddexp(0, x)) <= 1e-6 * y).all():
        raise RuntimeError("The series for the steps of the Mamba layers is wrong.")
    return y


def plain(c, weight, x, name, initial, epsilon, ends=None, by_series=False):
    from .reference import arrays

    xp = arrays(x)
    w = lambda key: weight(name + key)
    if c.blocks:
        z, channels, time = (w(key).times(x) for key in ("z", "channels", "dt"))
    else:
        width = c.mamba_heads * c.mamba_width
        z, channels, time = xp.split(w("mamba").times(x), [width, width + c.channels], axis=-1)
    if initial is None:
        return _scan(c, w, z, channels, time, None, None, epsilon, ends, by_series)
    previous, matrix = initial
    if c.mamba_width == 80:
        # Keep the plain recurrence on whole heads. Only the cache uses five matrices.
        heads = (*matrix.shape[:-3], c.mamba_heads)
        parts = matrix.reshape(*heads, 5, c.state_size, 16)
        matrix = parts.swapaxes(-3, -2).reshape(*heads, c.state_size, 80)
    rows = xp.concatenate((previous, channels), axis=-2)
    start = previous.shape[-2] - 3
    if xp is np and x.ndim == 3:
        # Expand the grouped heads for only one reading at a time.
        saved = {}
        output = np.empty_like(z)
        for i in range(len(x)):
            states, output[i] = _scan(c, w, z[i], rows[i], time[i], start, matrix[i], epsilon, ends, by_series)
            for end, value in states.items():
                if end not in saved:
                    saved[end] = np.empty((len(x), *value.shape), value.dtype)
                saved[end][i] = value
    else:
        saved, output = _scan(c, w, z, rows, time, start, matrix, epsilon, ends, by_series)
    if c.mamba_width == 80:
        for end, state in saved.items():
            parts = state.reshape(*heads, c.state_size, 5, 16)
            saved[end] = parts.swapaxes(-3, -2).reshape(*state.shape[:-3], *c.mamba_state)
    t = x.shape[-2]
    return ((rows, saved[t-1], saved[t]) if ends is None else (rows, saved)), output


def _scan(c, w, z, rows, time, start, matrix, epsilon, ends, by_series):
    from .reference import ACTIVATIONS, arrays, norm

    xp, shape = arrays(z), z.shape[:-1]
    h, d, s = c.mamba_heads, c.mamba_width, c.state_size
    taps = w("filter").reshape(4, -1)
    mixed = rows * taps[-1] if start is None else sum(rows[..., start+j:start+j+shape[-1], :] * tap for j, tap in enumerate(taps))
    silu = ACTIVATIONS["silu"]
    u, b, query = xp.split(silu(mixed + w("conv_bias")), [h*d, h*d + c.groups*s], axis=-1)
    b, query = (xp.repeat(a.reshape(*shape, c.groups, s), h // c.groups, axis=-2) for a in (b, query))
    u = u.reshape(*shape, h, d)
    time = time + w("dt_bias")
    dt = steps(xp, time, by_series)
    y = u * w("skip").reshape(h, 1)
    rate = w("rate")
    if matrix is None:
        # Independent first tokens have no preceding state.
        y += (dt * (b * query).sum(-1))[..., None] * u
        states = None
    elif xp is not np:
        t = shape[-1]
        read, states = xp.selective(dt, rate, u, b, query, matrix, {t - 1, t} if ends is None else ends)
        y = y + read
    else:
        if ends is None:
            ends = {len(z) - 1, len(z)}
        states = {0: matrix}
        for j in range(shape[-1]):
            step = dt[j]
            matrix = np.exp(step * rate)[..., None, None] * matrix + b[j, :, :, None] * (step[..., None] * u[j])[..., None, :]
            if j + 1 in ends:
                states[j + 1] = matrix
            y[j] += np.einsum("hsd,hs->hd", matrix, query[j])
    y = y.reshape(z.shape) * silu(z)
    return states, norm(y, w("out_norm"), epsilon, c.groups if c.blocks else 1) if c.mamba_norm else y

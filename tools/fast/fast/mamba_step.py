"""The two state updates on a GPU and the independent recurrence for the proof."""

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


def layer(call, index, x, last):
    g, c, t = call.g, call.c, call.t
    name, h, d, s = f"{index}.", c.mamba_heads, c.mamba_width, c.state_size
    conv, state = c.states(index)
    if index == c.conv_layers[0]:
        call.scales = scales(g)
        call.real = convolutions.real_tokens(g, call.mask, t) if t > 1 else (None, None)
    up, down = call.scales
    mask, count = call.real
    row = call.linear(x, name + "mamba", h * d + c.channels + h)
    z, channels, time = split(g, row, [h * d, c.channels, h])
    mixed, new = convolve(g, channels, call.port(conv, [1, 3, c.channels]), name, count)
    call.result(conv, new)
    u, k, q = split(g, mixed, [h * d, c.groups * s, c.groups * s])

    def heads(a, shape):
        if t == 1:
            return g.reshape(a, [1, shape[0], 1, *shape[1:]])
        return g.transpose(g.reshape(a, [1, t, *shape]), [0, 2, 1, *range(3, len(shape) + 2)])

    time = g.add(time, g.weight(name + "dt_bias", [h]))
    safe = g.op(OP.MINIMUM, [time, g.number(80)], g.shapes[time])
    dt = g.each(OP.LOG, g.add(g.each(OP.EXP, safe), g.number(1)))
    # Cap the EXP input at 80. For time > 20, use time as the softplus result.
    large = g.op(OP.GREATER, [time, g.number(20)], g.shapes[time], BOOL)
    dt = g.select(large, time, dt)
    if mask is not None:
        dt = g.multiply(dt, mask)
    fade = heads(g.multiply(dt, g.weight(name + "rate", [h])), [h])
    take = heads(g.multiply(dt, down), [h])
    q, k = (heads(a, [c.groups, s]) for a in (q, k))
    values = heads(u, [h, d])
    v = g.multiply(values, up)
    previous = call.port(state, [1, h, s, d])
    y = g.op(OP.CUSTOM, [q, k, v, take, fade, previous], g.shapes[v])
    op = g.sub.operators[-1]
    g.model.schema.operatorCodes[op.opcodeIndex].customCode = b"gated_delta_update"
    op.customOptions = np.frombuffer(bytes(flexbuffers.Dumps(gated_delta.PLAIN)), "u1")
    new = g.tensor(g.shapes[previous])
    op.outputs.append(new)
    call.result(state, new)
    if last:
        return
    y = g.add(y, g.multiply(values, g.weight(name + "skip", [1, h, 1, 1])))
    if t > 1:
        y = g.transpose(y, [0, 2, 1, 3])
    y = g.reshape(y, g.shapes[u])
    y = g.multiply(y, activated(g, z, "silu"))
    return rms_norm(g, y, g.weight(name + "out_norm", [h*d]), c) if c.mamba_norm else y


def plain(c, weight, x, name, initial, epsilon):
    from .reference import ACTIVATIONS, norm

    w = lambda key: weight(name + key)
    previous, matrix = initial
    h, d, s = c.mamba_heads, c.mamba_width, c.state_size
    z, channels, time = np.split(w("mamba").times(x), [h*d, h*d + c.channels], axis=1)
    rows = np.concatenate((previous, channels))
    taps = w("filter").reshape(4, -1)
    mixed = sum(rows[j+1:j+1+len(x)] * tap for j, tap in enumerate(taps))
    silu = ACTIVATIONS["silu"]
    u, b, query = np.split(silu(mixed + w("conv_bias")), [h*d, h*d + c.groups*s], axis=1)
    b, query = (np.repeat(a.reshape(len(x), c.groups, s), h // c.groups, axis=1) for a in (b, query))
    u = u.reshape(len(x), h, d)
    dt = np.logaddexp(0, time + w("dt_bias"))
    y = u * w("skip").reshape(h, 1)
    for j, step in enumerate(dt):
        before = matrix
        keep = np.exp(step * w("rate"))
        matrix = keep[:, None, None] * before + b[j, :, :, None] * (step[:, None] * u[j])[:, None, :]
        y[j] += np.einsum("hsd,hs->hd", matrix, query[j])
    y = y.reshape(z.shape) * silu(z)
    return (rows, before, matrix), norm(y, w("out_norm"), epsilon) if c.mamba_norm else y

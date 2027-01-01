"""Small hybrids in LiteRT. Reuse the decoder's rotations, attention, caches and SwiGLU."""
from dataclasses import replace

import numpy as np

from . import convolutions, delta_block, lexical
from .graph import BOOL, OP, tfl
from .operators import HIDDEN_16, activated, rms_norm


def attention(call, step, p, x):
    """Keep ordinary state buffers for the recurrent layers. The in-place
    cache operator would stop the GPU binding those buffers."""
    g, c, t = call.g, call.c, call.t
    h, j, d = c.heads, c.kv_heads, c.head_dim
    q, k, v = call.project(x, p, True)
    if not call.q_has_scale:
        q = call.scaled(q, call.q_scale)
    v = g.transpose(blend(call, p, v, False), [0, 1, 3, 2])
    if not hasattr(call, "starts"):
        call.starts = call.first_places(True)
        call.visible = g.concat([call.mask] * (h // j), 2) if h > j else call.mask

    def store(name, shape, rows, axis):
        state = call.port(name, shape)
        if t > 1:
            # Otherwise a padded slice at the cache end shifts earlier rows.
            extra = shape.copy()
            extra[axis] = t - 1
            state = g.concat([state, g.slice(state, [0]*4, extra)], axis)
        state = g.update(state, rows, call.starts[axis - 2])
        if t > 1:
            state = g.slice(state, [0]*4, shape)
        call.result(name, state)
        return state

    keys = store(f"kv_cache_k_{step}", [1, j, c.cache, d], k, 2)
    values = store(f"kv_cache_v_{step}", [1, j, d, c.cache], v, 3)
    scores = g.product(g.reshape(q, [1, j, h // j * t, d]), keys)
    y = g.product(g.softmax(g.select(call.visible, scores, g.number(HIDDEN_16))), values)
    y = g.transpose(g.reshape(y, [1, h, t, d]), [0, 2, 1, 3])
    return call.gated(y, call.head_gate(x, p))


def blend(call, p, v, delta):
    """Save raw attention values and, independently, convolved delta values."""
    c, g = call.c, call.g
    if delta and c.lexical:
        return v
    if delta not in call.first:
        call.first[delta] = v
        if not c.lexical:
            return v
    heads = 1 if c.lexical else c.linear_heads if delta else c.kv_heads
    shape = [1, 1, heads, 1] if delta else [1, heads, 1, 1]
    return g.add(g.multiply(v, g.weight(p + "current", shape)),
                 g.multiply(call.first[delta], g.weight(p + "first", shape)))


class Sources:
    """One RMS and one product per source compute scores for all later readers.
    At each depth a single softmax and batched product mix the unnormalized rows."""
    def __init__(self, call, h):
        self.call, self.fixed, self.partial = call, [], None
        self.add(h)
        self.add(lexical.memory(call, h))

    def add(self, x):
        c, g = self.call.c, self.call.g
        cfg = replace(c, norm_eps=1e-6) if c.erase else c
        normalized = rms_norm(g, x, g.constant(np.ones(c.hidden), [c.hidden]), cfg)
        scores = self.call.linear(normalized, "depth", 2 * c.layers + 1)
        self.fixed.append((x, scores))

    def push(self, y):
        self.partial = y if self.partial is None else self.call.g.add(self.partial, y)

    def mix(self, index):
        g, t, c = self.call.g, self.call.t, self.call.c
        if self.partial is not None:
            self.add(self.partial)
        values, scores = zip(*self.fixed)
        if self.partial is not None and index % (2 * c.group):
            self.fixed.pop()
        else:
            self.partial = None
        weights = g.softmax(g.concat([g.slice(s, [0, 0, index], [1, t, 1]) for s in scores], 2))
        n = len(values)
        stack = g.reshape(g.concat(values, 2), [t, n, c.hidden])
        return g.op(OP.BATCH_MATMUL, [g.reshape(weights, [t, 1, n]), stack], [t, 1, c.hidden], options=tfl.BatchMatMulOptionsT())


def layers(call, h):
    c, g, t = call.c, call.g, call.t
    if call.form.cache != "operator" or call.form.mask != "bool" or "tokens" not in call.inputs:
        raise ValueError("use token input, a Boolean mask and the cache operator")
    call.flags, call.count = convolutions.real_tokens(g, call.mask, t) if t > 1 else (None, None)
    call.first = {}
    call.rotation, call.rotated, call.stretched, call.q_scale = c, True, False, c.q_scale
    sources = Sources(call, h) if c.lexical else None

    def routed(index):
        return g.reshape(sources.mix(index), [1, t, c.hidden])

    for step, i in enumerate(c.visits):
        p, norms = f"{i}.", c.norms(step)
        x = call.stream_norm(routed(2 * step) if sources else h, norms + "in_norm")
        if step in c.conv_layers:
            y = delta(call, step, p, x)
        else:
            y = attention(call, step, p, x)
        y = call.linear(g.reshape(y, [1, t, g.shapes[y][-1]]), p + "o", c.hidden)
        if sources:
            sources.push(y)
            h = routed(2 * step + 1)
        else:
            h = g.add(h, y)
        y = call.feed_forward(call.stream_norm(h, norms + "post_norm"), p)
        if sources:
            sources.push(y)
        else:
            h = g.add(h, y)
    return routed(2 * c.layers) if sources else h


def convolve(call, step, p, row):
    c, g, t = call.c, call.g, call.t
    conv, _ = c.states(step)
    previous = call.previous if not step and c.lexical else call.port(conv, [1, 3, c.channels])
    if not c.lexical:
        y, history = delta_block.convolve(g, c, row, previous, p + "filter", call.count, in_place=False)
    else:
        joined = g.concat([previous, row], 1)
        history = convolutions.last_rows(g, joined, 3, call.count)
        if not step:
            history = g.concat([history, call.past], 2)
        for j in range(4):
            part = g.slice(joined, [0, j, 0], [1, t, c.channels])
            if j < 3:
                part = g.multiply(part, g.reshape(call.taps[2-j], [1, t, 1]))
            part = g.multiply(part, g.weight(p + f"tap{j}", [c.channels]))
            y = part if not j else g.add(y, part)
        y = activated(g, y, "silu")
    call.result(conv, history)
    return y


def decay(call, p, a):
    """Use a short series for log(1+y) where 1+y would lose most of y."""
    g, t, c = call.g, call.t, call.c
    h, d = c.linear_heads, c.linear_value if c.lexical else 1
    x = g.add(a, g.weight(p + "a_bias", [h * d]))
    y = g.each(OP.EXP, g.each(OP.NEG, g.each(OP.ABS, x)))
    small = g.op(OP.LESS, [y, g.number(.001)], g.shapes[y], BOOL)
    tail = g.select(small, g.subtract(y, call.scaled(g.multiply(y, y), .5)), g.each(OP.LOG, g.add(y, g.number(1))))
    soft = g.reshape(g.add(g.each(OP.RELU, x), tail), [1, t, h, d])
    log = g.multiply(soft, g.weight(p + "rate", [1, 1, h, 1]))
    return g.op(OP.MAXIMUM, [log, g.number(-20)], g.shapes[log]) if c.lexical else log


def unit(call, x):
    c, g = call.c, call.g
    if c.lexical:
        d = c.linear_value
        return rms_norm(g, x, g.constant(np.full(d, d ** -.5), [d]), replace(c, norm_eps=1e-6 / d))
    squares = lexical.reduce_last(g, OP.SUM, g.multiply(x, x))
    s = g.op(OP.MAXIMUM, [squares, g.number(1e-12)], g.shapes[squares])
    return g.multiply(x, g.reshape(g.each(OP.RSQRT, s), [*g.shapes[s], 1]))


def delta(call, step, p, x):
    g, c, t = call.g, call.c, call.t
    h, d = c.linear_heads, c.linear_value
    wide = h * d
    shape = [1, t, h, d]
    raw = call.linear(x, p + "qkv", 3 * wide)
    row = convolve(call, step, p, raw)
    q, k, v = (g.reshape(part, shape) for part in delta_block.split(g, row, [wide] * 3))
    q, k, v = unit(call, q), unit(call, k), blend(call, p, v, True)

    def project(role, rank):
        low = call.linear(x, p + role + "0", rank)
        return call.linear(low, p + role + "1", wide)

    def gate(y):
        return g.reshape(g.each(OP.LOGISTIC, y), shape)

    extra = None
    if c.lexical:
        log = decay(call, p, project("f", c.gate_rank))
        erase = gate(project("erase", c.erase[c.visits[step]]) if c.erase else call.linear(x, p + "erase", wide))
        write = gate(call.linear(x, p + "write", wide))
        z = g.each(OP.LOGISTIC, g.add(project("g", c.gate_rank), g.weight(p + "g_bias", [wide])))
        q = call.scaled(q, d ** -.5)
        if c.erase:
            q = g.reshape(g.multiply(g.reshape(q, [1, t, wide]), g.weight(p + "gain", [wide])), shape)
            read = g.multiply(k, g.each(OP.SQRT, erase))
            # sqrt(1-exp(2g)) times the unused part of k. Avoid cancellation near zero.
            a = call.scaled(log, -2)
            small = g.op(OP.LESS, [a, g.number(.0005)], shape, BOOL)
            amount = g.select(small, g.subtract(a, call.scaled(g.multiply(a, a), .5)),
                              g.op(OP.SUB, [g.number(1), g.each(OP.EXP, g.each(OP.NEG, a))], shape))
            extra = g.multiply(g.subtract(k, read), g.each(OP.SQRT, amount))
            k = read
        else:
            read = g.multiply(k, erase)
        v = g.multiply(v, write)
    else:
        log = decay(call, p, call.linear(x, p + "a", h))
        b = g.add(call.linear(x, p + "b", h), g.weight(p + "beta_bias", [h]))
        beta = g.reshape(call.scaled(g.each(OP.LOGISTIC, b), 2), [1, t, h, 1])
        v, read = g.multiply(v, beta), g.multiply(k, beta)
        z = activated(g, call.linear(x, p + "z", wide), "silu")

    fade = g.each(OP.EXP, log)
    if c.lexical:
        fade = g.multiply(fade, g.reshape(call.taps[0], [1, t, 1, 1]))
    if call.flags is not None:
        real = g.reshape(call.flags, [1, t, 1, 1])
        fade = g.add(g.multiply(fade, real), g.op(OP.SUB, [g.number(1), real], g.shapes[real]))
        k = g.multiply(k, real)
        if extra is not None:
            extra = g.multiply(extra, real)
    y = update(call, step, q, k, read, v, fade, extra)
    y = rms_norm(g, g.reshape(y, [1, t * h, d]), g.weight(p + "out_norm", [d]), replace(c, norm_eps=c.output_eps))
    return g.multiply(g.reshape(y, [1, t, wide]), z)


def update(call, step, q, k, read, v, fade, extra):
    """One head per batch. Read with a row product, write by a broadcast outer product."""
    g, c, t = call.g, call.c, call.t
    h, d = c.linear_heads, c.linear_value
    _, port = c.states(step)
    shape = [1, h, d, d]
    state = call.port(port, shape)
    outputs = []
    for i in range(t):
        def row(x, column=False):
            n = g.shapes[x][-1]
            y = g.slice(x, [0, i, 0, 0], [1, 1, h, n]) if t > 1 else x
            return g.reshape(y, [1, h, n, 1] if column else [1, h, 1, n])

        def product(x):
            return g.op(OP.BATCH_MATMUL, [row(x), state], [1, h, 1, d], options=tfl.BatchMatMulOptionsT())

        state = g.multiply(state, row(fade, True))
        value = row(v)
        correction = g.subtract(value, product(read))
        state = g.add(state, g.op(OP.MUL, [row(k, True), correction], shape))
        if extra is not None:
            state = g.add(state, g.op(OP.MUL, [row(extra, True), value], shape))
        outputs.append(g.reshape(product(q), [1, 1, h * d]))
    call.result(port, g.add(state, g.number(0)))
    return outputs[0] if t == 1 else g.concat(outputs, 1)

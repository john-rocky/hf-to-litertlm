"""Short convolutions and linear attention beside a draft model. late_mamba.py has the Mamba layers.

A checking pass leaves its convolution inputs in a queue per layer. Linear attention
has a second queue for gates, and Mamba for time steps. The distance between the two start positions tells the
next call how many rows to commit.
Prompts and single tokens commit their own rows at once.

For a checking pass let S be the committed matrix and D the cumulative decay through a new
row. Its matrix is D S + R. The recurrence for R starts at zero and takes v - D k S in
place of v. Two read-only questions to S per row thus suffice, one with k and one with q.
"""
from dataclasses import replace

import numpy as np

from . import convolutions, delta_block, gated_delta, late_mamba, short_conv
from .drafted import Drafted
from .drafter_weights import DIGIT
from .graph import BOOL, INT32, OP, WEIGHT, filled, tfl
from .operators import activated, rms_norm

# With epsilon this large the norm divides by a constant. Gain times SiLU(z) over
# its square root cancels the kernel's division of each query by sqrt(128).
Z, RAW = 2048, (4096, 2**39)
CLOSED, HOLD, RESET = -80, -200, 30000


def queues(c, layers):
    """The position first, then rows in layer order."""
    if getattr(c, "inkling", False):
        start = c.draft_start + layers
        return [f"kv_cache_c_{start + i}" for i in range(1 + 4 * len(c.order))]
    per_layer = 2 if c.linear_heads or c.mamba_heads else 1
    return [f"kv_cache_c_{c.draft_start + layers + i}" for i in range(1 + per_layer * len(c.conv_layers))]


def prefix_factors(g, decay, width):
    """A causal sum over time and a copy for every value of the head, in one convolution."""
    _, w, heads = g.shapes[decay]
    n = heads * width
    kernel = np.zeros((2 * w - 1, n))
    kernel[:w] = 1
    options = filled(tfl.DepthwiseConv2DOptionsT(), padding=tfl.Padding.SAME, strideW=1, strideH=1, depthMultiplier=width)
    inputs = [g.reshape(decay, [1, 1, w, heads]), g.constant(kernel, [1, 1, len(kernel), n]), g.constant(np.zeros(n), [n])]
    sums = g.op(OP.DEPTHWISE_CONV_2D, inputs, [1, 1, w, n], options=options)
    return g.each(OP.EXP, g.reshape(sums, [1, w, n]))


class LateDrafted(Drafted):
    def exchange(self, rows, shape):
        """Read a queue once. The filter picks the oldest row. A zero count leaves it intact."""
        g, name = self.g, next(self.names)
        _, count, n = shape
        kernel = np.zeros((count + 1, n))
        kernel[0] = 1
        state = self.port(name, shape)
        data = rows if rows is not None else g.constant(np.zeros(shape), shape)
        inputs = [data, state, g.constant(kernel, [1, count + 1, n])]
        if rows is None:
            inputs.append(g.integers([0]))

        def body(b, x, old, weight, stop=None):
            joined = b.concat([old, x], 1)
            new = b.slice(joined, [0, count, 0], shape) if stop is None else convolutions.last_rows(b, joined, count, stop)
            return b.add(b.slice(joined, [0, 0, 0], shape), b.number(0)), new

        attributes = dict(conv_L_cache=count + 1, is_gated=False, use_silu=False)
        previous, new = g.composite(short_conv.NAME, inputs, [shape, shape], attributes, body)
        self.result(name, new)
        return previous

    def count(self, w):
        """Store positions in two digits that survive a trip through 16-bit floats."""
        g = self.g
        first = g.slice(self.input_pos, [0], [1])
        base = g.integers([DIGIT])
        if self.kind == "verify":
            high = self.whole(OP.DIV, [first, base], [1], tfl.DivOptionsT())
            low = g.subtract(first, g.multiply(high, base))
            now = g.reshape(g.concat([g.cast(high), g.cast(low), g.constant([1, 0], [2])], 0), [1, 1, 4])
        else:
            now = g.constant(np.zeros(4), [1, 1, 4])
        old = g.cast(g.reshape(self.exchange(now, [1, 1, 4]), [4]), INT32)
        high, low, pending = (g.slice(old, [i], [1]) for i in range(3))
        gap = g.subtract(first, g.add(g.multiply(high, base), low))
        valid = g.op(OP.LOGICAL_AND, [g.op(OP.GREATER, [gap, g.integers([0])], [1], BOOL),
                                      g.op(OP.LESS_EQUAL, [gap, g.integers([w])], [1], BOOL)], [1], BOOL)
        return g.multiply(g.multiply(gap, pending), g.cast(valid, INT32))

    def prepare(self):
        g, w, t = self.g, self.drafts + 1, self.t
        self.names = iter(queues(self.c, self.drafter.config.layers))
        n = self.count(w)

        def flags(length, end):
            right = g.op(OP.LESS, [g.integers(range(length)), end], [length], BOOL)
            return g.reshape(g.cast(right), [1, length, 1])

        if self.kind == "verify":
            self.end = n
            if self.c.linear_heads:
                self.taken = g.concat([flags(w, n), g.constant(np.ones(2 * w), [1, 2 * w, 1])], 1)
            elif self.c.mamba_heads:
                self.taken = flags(w, n)
            return
        own = convolutions.real_tokens(g, self.mask, t)[1] if t > 1 else g.integers([1])
        self.end = g.add(n, own)
        if self.c.linear_heads or self.c.mamba_heads:
            self.taken = flags(w + t, self.end)
        places = g.integers(range(w + t))
        move = g.cast(g.op(OP.GREATER_EQUAL, [places, n], [w + t], BOOL), INT32)
        order = g.add(places, g.multiply(move, g.subtract(g.integers([w]), n)))
        order = self.whole(OP.MINIMUM, [order, g.integers([w + t - 1])], [w + t])
        # Supply the row shape used internally by the GPU's gather.
        self.order = g.reshape(order, [1, w + t])
        self.behind = g.reshape(g.add(g.integers(range(t)), n), [1, t])

    def select_rows(self, rows, indices):
        return self.g.gather(rows, self.g.reshape(indices, [self.g.shapes[indices][1]]), 1)

    def delayed(self, rows):
        """Only the old rows for verify. Otherwise put today's rows right after the accepted ones."""
        g, checking = self.g, self.kind == "verify"
        w, n = self.drafts + 1, g.shapes[rows][-1]
        if w + 1 in short_conv.LENGTHS:
            old = self.exchange(rows if checking else None, [1, w, n])
        else:
            # The kernel keeps at most seven rows. Exchange the entire queue as
            # one wide row, then restore token order before selecting the prefix.
            packed = [1, 1, w * n]
            old = self.exchange(g.reshape(rows, packed) if checking else None, packed)
            old = g.reshape(old, [1, w, n])
        return old if checking else self.select_rows(g.concat([old, rows], 1), self.order)

    def convolution(self, layer, x):
        """The first gate acts before the queue. The second acts only on this call's results."""
        g, c, n = self.g, self.c, self.c.hidden
        if layer == min(c.conv_layers):
            self.prepare()
        port, name = f"kv_cache_c_{layer}", f"{layer}.filter"
        left, gate, right = delta_block.split(g, self.linear(x, f"{layer}.abc", 3 * n), [n, n, n])
        rows = g.multiply(left, right)
        history = self.port(port, [1, c.conv_length - 1, n])
        y, history = delta_block.convolve(g, c, self.delayed(rows), history, name, self.end)
        self.result(port, history)
        y = self.filtered(history, rows, name) if self.kind == "verify" else self.select_rows(y, self.behind)
        return g.multiply(gate, y)

    def mamba_layer(self, layer, x, last):
        return late_mamba.layer(self, layer, x, last)

    def state_layer(self, layer, x):
        g, c = self.g, self.c
        if layer == c.conv_layers[0]:
            self.prepare()
        p, (conv, state) = f"{layer}.", c.states(layer)
        checking = self.kind == "verify"
        row, gates = delta_block.projections(self, layer, x)
        delayed = self.delayed(row), self.delayed(gates)
        history = self.port(conv, [1, c.conv_length - 1, c.channels])
        mixed, history = delta_block.convolve(g, c, delayed[0], history, p + "filter", self.end)
        self.result(conv, history)
        matrix = self.port(state, [1, c.linear_heads, gated_delta.KEY_WIDTH, c.linear_value])
        if checking:
            return self.check_rows(layer, matrix, history, mixed, delayed[1], row, gates)
        y, new = delta_block.matrix(g, c, p, mixed, delayed[1], matrix, self.taken)
        self.result(state, new)
        return self.select_rows(y, self.behind)

    def filtered(self, history, row, name):
        """Read the committed history without writing this pass into it."""
        g, c, w = self.g, self.c, self.t
        n = g.shapes[row][-1]
        # The filter is also an input to the state kernel, there with three axes.
        joined = g.concat([history, row], 1)
        kernel = g.tensor([1, 1, c.conv_length, n], name=WEIGHT + name)
        inputs = [g.reshape(joined, [1, 1, w + c.conv_length - 1, n]), kernel, g.constant(np.zeros(n), [n])]
        options = filled(tfl.DepthwiseConv2DOptionsT(), padding=tfl.Padding.VALID, strideW=1, strideH=1, depthMultiplier=1)
        y = g.op(OP.DEPTHWISE_CONV_2D, inputs, [1, 1, w, n], options=options)
        return g.reshape(y, [1, w, n])

    def check_rows(self, layer, matrix, history, prior, prior_gates, row, gates):
        g, c, w = self.g, self.c, self.t
        p, h, d = f"{layer}.", c.linear_heads, c.linear_value
        keys, values = c.linear_keys * gated_delta.KEY_WIDTH, h * d
        mixed = activated(g, self.filtered(history, row, p + "filter"), "silu")

        def zeros(n):
            return g.constant(np.zeros((w, n)), [1, w, n])

        # Commit the right rows, then ask for k S and q S without writing.
        questions = g.concat([g.slice(mixed, [0, 0, keys], [1, w, keys]), zeros(c.channels - keys)], 2)
        ask = np.full((2 * w, values + 2 * h), Z)
        ask[:, values:values + h] = CLOSED
        ask[:, values + h:] = HOLD
        controls = g.concat([prior_gates, g.constant(ask, [1, *ask.shape])], 1)
        y, new = delta_block.matrix(g, c, p, g.concat([prior, questions, mixed], 1), controls, matrix, self.taken, RAW)
        self.result(c.states(layer)[1], new)

        a = g.add(g.slice(gates, [0, 0, values + h], [1, w, h]), g.weight(p + "a_bias", [h]))
        decay = g.multiply(delta_block.softplus(g, a), g.weight(p + "rate", [h]))
        fade = prefix_factors(g, decay, d)
        k, q = (g.multiply(g.slice(y, [0, start, 0], [1, w, values]), fade) for start in (w, 2 * w))
        adjusted = g.subtract(mixed, g.concat([zeros(2 * keys), k], 2))
        residual = self.residual(layer, matrix, adjusted, gates)
        # Both readings lack the query scale. Its square goes into epsilon.
        read = g.reshape(g.add(q, residual), [1, w, h, d])
        read = rms_norm(g, read, g.weight(p + "out_norm", [d]), replace(c, norm_eps=c.norm_eps * gated_delta.KEY_WIDTH))
        return g.multiply(g.reshape(read, [1, w, values]), activated(g, g.slice(gates, [0, 0, 0], [1, w, values]), "silu"))

    def residual(self, layer, matrix, rows, gates):
        """The second operator owns separate memory. Erase it on row zero only."""
        g, c, w = self.g, self.c, self.t
        values = c.linear_heads * c.linear_value
        scale = np.ones(g.shapes[gates])
        scale[:, :, :values] = 0
        scale[:, 0, values + c.linear_heads:] = 0
        bias = np.zeros_like(scale)
        bias[:, :, :values] = Z
        bias[:, 0, values + c.linear_heads:] = RESET
        own = g.add(g.multiply(gates, g.constant(scale, scale.shape)), g.constant(bias, bias.shape))
        y, new = delta_block.matrix(g, c, f"{layer}.", rows, own, matrix, g.constant(np.ones(w), [1, w, 1]), RAW)
        self.result(f"w_prime_{layer}", new)
        return y

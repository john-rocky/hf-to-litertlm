"""Write the same physical layers on every pass, restarting from the saved input."""
from dataclasses import replace

import numpy as np

from . import moe_layer, operators as ops
from .graph import BOOL, FLOAT32, INT32, OP, Model, filled, tfl
from .inkling_attention import attend, convolution, positions
from .parts import Form


def query_scale(c, name):
    return c.hidden**-.5 if name.endswith("_query") or name == "messages" else 1.


def tap_order(name, x):
    """The checkpoint puts lag zero first. short_conv_step reads the fixed taps oldest first."""
    return x.reshape(4, -1)[::-1].reshape(x.shape) if name.endswith("_static") else x


def split(g, x, axis, n):
    if n == 1:
        return [x]
    shape = g.shapes[x].copy()
    shape[axis] //= n
    first = g.op(OP.SPLIT, [g.constant([axis], [], INT32), x], shape, options=filled(tfl.SplitOptionsT(), numSplits=n))
    outputs = [first] + [g.tensor(shape) for _ in range(n-1)]
    g.sub.operators[-1].outputs = outputs
    return outputs


class Call:
    form = Form()
    delay = None
    verify = False

    def __init__(self, g, c, t):
        self.g, self.c, self.t = g, c, t
        self.inputs, self.outputs, self.normalized = {}, {}, {}
        self.unit = replace(c, norm_eps=1e-6)

    def port(self, name, shape, kind=FLOAT32):
        self.inputs[name] = self.g.tensor(shape, kind, name)
        return self.inputs[name]

    def fc(self, x, name, rows):
        return self.g.linear(x, self.g.weight(self.p + name, [rows, self.g.shapes[x][-1]]))

    def shares(self, probabilities, numbers):
        """Gather the original sigmoids with a single vector of offsets into the prompt."""
        g, t, m = self.g, self.t, self.c.mixture
        if t == 1:
            return g.gather(probabilities, g.reshape(numbers, [m.chosen]), axis=2)
        base = g.constant(np.arange(t) * m.experts, [1, t, 1], INT32)
        places = g.reshape(g.add(numbers, base), [t * m.chosen])
        selected = g.gather(g.reshape(probabilities, [t * m.experts]), places)
        return g.reshape(selected, [1, t, m.chosen])

    def norm(self, x, name=None, block=False):
        g, c = self.g, self.c
        key = x, name, block
        if key not in self.normalized:
            gain = g.weight(name, [c.hidden]) if name else g.constant(np.ones(c.hidden), [c.hidden])
            self.normalized[key] = ops.rms_norm(g, x, gain, self.unit if block else c)
        return self.normalized[key]

    def residual(self, states, name, n=1, messages=False):
        """Two products replace per-block multiplies and sums. A whole pass reads its messages together."""
        g, t, h = self.g, self.t, self.c.hidden
        rows = [self.norm(x, block=True) for x in states]
        if t == 1:
            bank = g.concat(rows, 1) if len(rows) > 1 else rows[0]
        else:
            bank = g.op(OP.PACK, rows, [1, t, len(rows), h], options=filled(tfl.PackOptionsT(), axis=2, valuesCount=len(rows)))
        prefix = g.shapes[bank][:-2]
        query = g.weight(name, [n, h])
        # The GPU accepts a constant on the right of a product. Keep the blocks last for softmax.
        scores = g.product(bank, query)
        if n == 1:
            scores = g.reshape(scores, prefix + [1, len(rows)])
        else:
            scores = g.transpose(scores, [0, 2, 1] if t == 1 else [0, 1, 3, 2])
        probs = g.softmax(scores)  # queries already include the inverse square root of the width
        mix = g.op(OP.BATCH_MATMUL, [probs, bank], prefix + [n, h], options=tfl.BatchMatMulOptionsT())

        def unpack(a):
            return [g.reshape(v, [1, t, h]) for v in split(g, a, len(prefix), n)]

        return list(zip(unpack(mix), unpack(self.norm(mix)))) if messages else unpack(mix)

    def gate(self, name, x, message):
        g, c = self.g, self.c
        value, normal = message
        pair = g.concat([self.norm(x), normal], 2)
        small = self.fc(pair, name + "_down", c.rank)
        both = self.fc(small, name + "_control", 2*c.hidden)
        forget, gain = split(g, g.each(OP.TANH, both), 2, 2)
        left = g.op(OP.SUB, [g.number(1.), forget], g.shapes[x])
        return g.add(g.multiply(left, x), g.multiply(gain, value))

    def layers(self, h, tap=None):
        g, c = self.g, self.c
        blocks, messages = [], None
        for j, i in enumerate(c.order):
            self.layer, self.p = i, f"{i}."
            local = i in c.window_layers
            if j == c.first:
                base, initial = h, blocks.copy()
            elif i == c.first:
                previous = [*blocks[len(initial)+1:], h]
                messages = iter(self.residual(previous, "messages", 4*(c.end-c.first), messages=True))
                h, blocks = base, initial.copy()
            if i == c.end:
                messages = None
            if i:
                inputs = self.residual([*blocks, h], self.p + "attn_query", 1 if local else 3)
            else:
                inputs = [h]
            qkv = []
            for name, x in zip("qkv", inputs * 3 if len(inputs) == 1 else inputs):
                if messages:
                    x = self.gate(name, x, next(messages))
                qkv.append(self.norm(x, self.p + ("in_norm" if local else name + "_norm")))
            y = convolution(self, j, "attn", attend(self, j, local, *qkv))
            if i % c.block:
                h = g.add(h, y)
            else:
                blocks.append(h)
                h = y
            x, = self.residual([*blocks, h], self.p + "mlp_query")
            if messages:
                x = self.gate("mlp", x, next(messages))
            y = moe_layer.write(self, i, self.norm(x, self.p + "post_norm"))
            h = g.add(h, convolution(self, j, "mlp", y))
            if tap:
                tap(j, h)
        return [*blocks, h]

    def begin(self):
        g, c, t = self.g, self.c, self.t
        ids = self.port("tokens", [1, t], INT32)
        self.pos = self.port("input_pos", [t], INT32)
        self.mask = self.port("mask", [1, 1, t, c.cache], BOOL)
        self.live = self.port("param_tensor", [1, 1, 1, 7], INT32)
        if t == 1:
            # GPU decode can advance the end without advancing the first slot in param_tensor.
            rest = g.slice(g.reshape(self.live, [7]), [1], [6])
            self.live = g.reshape(g.concat([self.pos, rest], 0), [1, 1, 1, 7])
        positions(self)
        table = g.weight("embed", [c.vocab, c.hidden])
        x = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(ids, [t]), table], [t, c.hidden])
        return self.norm(g.reshape(x, [1, t, c.hidden]), "embed_norm")

    def finish(self, blocks):
        x, = self.residual(blocks, "output_query")
        return self.norm(x, "norm")

    def scores(self, x):
        g, c = self.g, self.c
        y = g.linear(x, g.weight("head", [c.output, c.hidden]))
        return g.multiply(g.each(OP.TANH, g.multiply(y, g.number(1/c.cap))), g.number(c.cap))


def write(c, lengths):
    model = Model()
    model.bodies = {}
    calls = [Call(model.graph(f"prefill_{t}"), c, t) for t in lengths] + [Call(model.graph("decode"), c, 1)]
    for call in calls:
        blocks = call.layers(call.begin())
        if call is calls[-1]:
            call.outputs["logits"] = call.scores(call.finish(blocks))
        for name, y in call.outputs.items():
            call.g.sub.tensors[y].name = name
        model.signature(call.g, call.inputs, call.outputs)
    return model.serialize()

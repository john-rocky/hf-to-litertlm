"""Sage-NCP with a predictor step at each fourth token. Lines in modeling_sage_ncp.py."""
from dataclasses import replace

import numpy as np

from . import convolutions, delta_block, operators as ops, short_conv
from .decoder import Call
from .graph import BOOL, INT32, OP, Model
from .parts import Form
from .rotation import waves_of_slots
from .sage import STAGES


def history(call, port, x, taps, count):
    """Fixed depthwise filter with a count of zero allowed."""
    g = call.g
    n, width = len(taps), g.shapes[x][-1]
    old = call.port(port, [1, n-1, width])
    kernel = g.constant(np.repeat(taps, width), [1, n, width])

    def body(b, x, old, kernel, count):
        rows = b.concat([old, x], 1)
        for i in range(n):
            part = b.multiply(b.slice(rows, [0, i, 0], b.shapes[x]), b.slice(kernel, [0, i, 0], [1, 1, width]))
            y = b.add(y, part) if i else part
        return y, convolutions.last_rows(b, rows, n-1, count)

    attrs = dict(conv_L_cache=n, is_gated=False, use_silu=False)
    y, new = g.composite(short_conv.NAME, [x, old, kernel, count], [g.shapes[x], g.shapes[old]], attrs, body)
    call.result(port, new)
    return y


class Chunks:
    """The predictor sees complete means only. Its attention uses the normal token cache, masking all but chunk ends."""

    def __init__(self, call, encoded, bank):
        g, c, t = call.g, call.c, call.t
        self.n = n = (t + 3) // 4
        start = g.slice(call.input_pos, [0], [1])
        offset = g.op(OP.FLOOR_MOD, [start, g.integers([4])], [1], INT32)
        groups = lambda x: g.op(OP.FLOOR_DIV, [x, g.integers([4])], g.shapes[x], INT32)
        self.positions = g.add(g.integers(range(n)), groups(start))
        self.count = groups(g.add(call.count, offset))
        self.mask = g.cast(g.reshape(g.op(OP.LESS, [g.integers(range(n)), self.count], [n], BOOL), [1, n, 1]))
        self.index = groups(g.add(g.integers(range(1, t+1)), offset))
        self.expand = g.op(OP.MAXIMUM, [g.subtract(self.index, g.integers([1])), g.integers([0])], [t], INT32)
        ends = g.subtract(g.integers(range(3, 4*n, 4)), offset)
        self.ends = g.op(OP.MINIMUM, [ends, g.integers([t-1])], [n], INT32)
        fourth = g.constant(np.arange(c.cache) % 4 == 3, [1, 1, 1, c.cache], BOOL)
        self.allowed = g.op(OP.LOGICAL_AND, [call.mask, fourth], g.shapes[call.mask], BOOL)
        means = history(call, c.histories[0], g.concat([encoded, *bank], 2), [.25]*4, call.count)
        self.input, *self.bank = delta_block.split(g, g.gather(means, self.ends, 1), [c.hidden]*(1+len(bank)))

    def align(self, call, concept, bank):
        # 1684-1696. Delay by one to get the previous concept followed by all new ones.
        g, c = call.g, call.c
        rows = g.concat([concept, *bank], 2)
        # A constant spare row: a GPU refuses a tensor that is joined to a slice of itself.
        spare = g.constant(np.zeros((1, 1, g.shapes[rows][-1]), "f4"), [1, 1, g.shapes[rows][-1]])
        delayed = history(call, c.histories[1], g.concat([rows, spare], 1), [1., 0.], self.count)
        return delta_block.split(g, g.gather(delayed, self.index, 1), [c.hidden]*(1+len(bank)))


class SageCall(Call):
    def norm(self, x, name, eps=1e-6):
        g = self.g
        gain = g.weight(name, [g.shapes[x][-1]])
        return ops.rms_norm(g, x, gain, self.c if eps == self.c.norm_eps else replace(self.c, norm_eps=eps))

    def delta(self, i, q, k, v):
        # 826-835, 870-977
        g, c, p = self.g, self.c, f"{i}."
        h, d = c.linear_heads, c.linear_value
        keys = c.linear_keys * c.key_width
        row = g.concat([self.linear(x, p + key, n) for key, x, n in zip("qkv", (q, k, v), (keys, keys, h*d))], 2)
        gates = g.concat([self.linear(q, p + key, n) for key, n in zip("zba", (h*d, h, h))], 2)
        mask, count = (self.chunks.mask, self.chunks.count) if self.chunks else (self.flags, self.count)
        conv, state = c.states(i)
        old = self.port(conv, [1, 3, c.channels])
        mixed, new = delta_block.convolve(g, c, row, old, p + "filter", count)
        self.result(conv, new)
        old = self.port(state, [1, h, c.key_width, d])
        y, new = delta_block.matrix(g, c, p, mixed, gates, old, mask)
        self.result(state, new)
        return y

    def turn(self, x):
        # rotary_sage_ncp.py 88-100
        g = self.g
        t, h, d = g.shapes[x][1:]
        pairs = g.transpose(g.reshape(x, [t, h, d//2, 2]), [0, 1, 3, 2])
        halves = g.reshape(pairs, [1, t, h, d])
        a, b = [g.slice(halves, [0, 0, 0, at], [1, t, h, d//2]) for at in (0, d//2)]
        other = g.concat([g.each(OP.NEG, b), a], 3)
        cos, sin = self.angles
        return self.scaled(g.add(g.multiply(halves, cos), g.multiply(other, sin)), self.c.rope_gain)

    def mla(self, i, q, k):
        # 1096-1098, 1133-1175. Both K and V belong to the K stream.
        g, c, p = self.g, self.c, f"{i}."
        t, h, d, r = g.shapes[q][1], c.heads, c.head_dim, c.turned
        def parts(x, tail):
            x = g.reshape(x, [1, t, h, d-r+tail])
            return g.slice(x, [0]*4, [1, t, h, d-r]), g.slice(x, [0, 0, 0, d-r], [1, t, h, tail])

        q = self.norm(self.linear(q, p + "q_down", c.q_rank), p + "q_norm")
        q, qp = parts(self.linear(q, p + "q_up", h*d), r)
        k, kp = delta_block.split(g, self.linear(k, p + "kv_down", c.kv_rank+r), [c.kv_rank, r])
        k, v = parts(self.linear(self.norm(k, p + "kv_norm"), p + "kv_up", h*(2*d-r)), d)
        qp = self.turn(self.norm(qp, p + "q_pos_norm"))
        kp = self.turn(self.norm(g.reshape(kp, [1, t, 1, r]), p + "k_pos_norm"))
        q = g.concat([self.norm(q, p + "q_content_norm"), qp], 3)
        k = g.concat([self.norm(k, p + "k_content_norm"), g.concat([kp]*h, 2) if h > 1 else kp], 3)
        if self.chunks:
            q, k, v = (g.gather(x, self.chunks.expand, 1) for x in (q, k, v))
        q, k, v = (g.transpose(x, [0, 2, 1, 3]) for x in (q, k, v))
        k, v = self.remember(i, k, v)
        scores = ops.runtime_bmm(g, self.scaled(q, c.q_scale), k, self.live, False)
        allowed = self.chunks.allowed if self.chunks else self.mask
        prob = g.softmax(g.select(allowed, scores, g.number(ops.HIDDEN_16)))
        y = ops.runtime_bmm(g, prob, v, self.live, True)
        y = g.reshape(g.transpose(y, [0, 2, 1, 3]), [1, self.t, h*d])
        return g.gather(y, self.chunks.ends, 1) if self.chunks else y

    def layer(self, i, streams):
        # 1250-1318
        g, c, p = self.g, self.c, f"{i}."
        linear = i in c.conv_layers
        args = [self.norm(x, p + "input_norm") for x in streams[:3 if linear else 2]]
        y = self.delta(i, *args) if linear else self.mla(i, *args)
        x = g.add(streams[3], self.norm(self.linear(y, p + "o", c.hidden), p + "self_attn_output_norm"))
        both = self.linear(self.norm(x, p + "post_norm"), p + "fc1", 2*c.ffn)
        y = self.linear(ops.swiglu(g, both), p + "down", c.hidden)
        return g.add(x, self.norm(y, p + "mlp_output_norm"))

    def route(self, p, x, bank, roles, streams=None):
        # 1356-1377, 1429-1434, 1464-1495
        g, h, t, n = self.g, self.c.hidden, self.g.shapes[x][1], len(bank)
        width = roles*n
        first = self.linear(self.norm(x, p + "router_norm"), p + "first", width)
        logits = self.linear(ops.activated(g, first, "gelu"), p + "second", width)
        weights = g.softmax(g.reshape(g.add(logits, g.weight(p + "static", [width])), [t, roles, n]))
        rows = g.reshape(g.concat(list(bank), 2), [t, n, h])
        mixed = delta_block.times(g, weights, self.norm(rows, p + "source_norm"))
        mixed = g.reshape(mixed, [1, t*roles, h])
        unit = g.reshape(ops.rms_norm(g, mixed, g.constant(np.ones(h), [h]), self.c), [1, t, roles*h])
        out = g.multiply(unit, g.weight(p + "post", [roles*h]))
        if streams is not None:
            out = g.multiply(g.reshape(out, [1, t, 4, h]), g.weight(p + "gate", [1, 1, 4, 1]))
            out = g.reshape(out, [1, t, 4*h])
        parts = delta_block.split(g, out, [h]*roles) if roles > 1 else [out]*4
        return [g.add(a, b) for a, b in zip(streams or [x]*4, parts)]

    def stack(self, stage, x, banks=(), concept=None):
        # 1587-1662, 1671-1681
        g, c = self.g, self.c
        self.chunks = self.predictor if stage == 1 else None
        positions = self.chunks.positions if self.chunks else self.input_pos
        t = g.shapes[x][1]
        self.angles = []
        for table in self.tables:
            rows = g.gather(table, positions)
            self.angles.append(g.reshape(g.concat([rows, rows], 1), [1, t, 1, c.turned]))
        streams, history = [x]*4, [x]
        depth = c.depths[stage]
        for j in range(depth):
            i = sum(c.depths[:stage]) + j
            p = f"{i}."
            raw = self.layer(i, streams)
            streams = self.route(p + "self_", raw, [*history, raw], 1 if j == depth-1 else 4)
            for b, bank in enumerate(banks):
                streams = self.route(p + f"cross{b}_", raw, bank, 4, streams)
            if concept is not None:
                delta = g.multiply(self.norm(concept, p + "concept_norm", 1e-5), g.weight(p + "diag", [c.hidden]))
                streams = [g.add(x, delta) for x in streams]
            if j % 4 == 3 or j == depth-1:
                history.append(raw)
        if stage == 2 and not self.decode:
            return None, history
        return self.norm(streams[3], STAGES[stage] + "_norm"), history

    def concept(self, x):
        # 1755-1767
        g, c = self.g, self.c
        parts = []
        for i in range(c.books):
            y = g.add(self.linear(x, f"prediction_{i}", c.entries), g.weight(f"bias_{i}", [c.entries]))
            parts.append(delta_block.times(g, y, g.weight(f"book_{i}", [c.entries, c.hidden//c.books])))
        return g.concat(parts, 2) if len(parts) > 1 else parts[0]

    def build(self):
        # 1784-1824
        g, c, t = self.g, self.c, self.t
        ids = self.port("tokens", [1, t], INT32)
        self.input_pos = self.port("input_pos", [t], INT32)
        self.mask = self.port("mask", [1, 1, t, c.cache], BOOL)
        self.live = self.port("param_tensor", [1, 1, 1, 7], INT32)
        if t == 1:
            tail = g.slice(g.reshape(self.live, [7]), [1], [6])
            self.live = g.reshape(g.concat([self.input_pos, tail], 0), [1, 1, 1, 7])
        self.padded_cache = True
        self.flags, self.count = convolutions.real_tokens(g, self.mask, t)
        x = g.reshape(self.token_rows(g.reshape(ids, [t]), t), [1, t, c.hidden])
        self.tables = [g.constant(a, a.shape) for a in waves_of_slots(replace(c, rope_gain=1.), None)]
        encoded, bank = self.stack(0, x)
        self.predictor = chunks = Chunks(self, encoded, bank)
        predicted, summaries = self.stack(1, chunks.input, [chunks.bank])
        aligned, *prior = chunks.align(self, self.concept(predicted), summaries)
        fusion = g.multiply(self.norm(aligned, "repeated_fusion"), g.weight("fusion_alpha", [1]))
        decoded, _ = self.stack(2, g.add(self.norm(encoded, "encoder_fusion"), fusion), [bank, prior], aligned)
        if self.decode:
            self.result("logits", self.linear(decoded, "head", c.vocab))


def write(c, lengths):
    model = Model()
    form = Form(attention="two_products")
    calls = [SageCall(model.graph(f"prefill_{t}"), c, form, t) for t in lengths] + [SageCall(model.graph("decode"), c, form)]
    for call in calls:
        call.build()
        model.signature(call.g, call.inputs, call.outputs)
    return model.serialize()

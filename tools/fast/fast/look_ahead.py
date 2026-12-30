"""The single look-ahead layer published with Qwen 3.5.

Pair j combines the state at j with the vector of token j+1. In a prompt the last
successor is unknown. Use the next input (padding included), repeating the last at
the edge. Else use the winner at each row. Wrong pairs lie behind the mask of the
last accepted row and the next call overwrites them. Only pairs made by the layer
itself stay outside the caches.
"""
from dataclasses import dataclass, replace

import numpy as np

from .drafter import Drafter
from .errors import Refused
from .graph import INT32, OP, frequencies, tfl
from .late import LateDrafted
from .operators import HIDDEN_16, heads_first, qkv_norm_rope, rms_norm, rope, runtime_bmm, swiglu
from .record import Config

GROUPS, COLUMNS = 256, 512


@dataclass(frozen=True)
class LookAhead(Drafter):
    table: str = "head"

    def rows(self, drafts):
        return 0  # no extra slots in the cache


def layer(c, tied, scale=1.0):
    if c.vocab % GROUPS:
        raise Refused(f"The look-ahead layer needs a vocabulary divisible by {GROUPS}. Choose another draft model for these {c.vocab} tokens.")
    if not c.linear_heads or not c.channel_gates or c.qk_norm != "before":
        raise Refused("The look-ahead layer needs a Qwen 3.5 language model. Take the file made from that model.")
    own = Config(1, c.hidden, c.heads, c.kv_heads, c.head_dim, c.ffn, c.vocab, c.cache, c.theta, c.norm_eps, qk_norm="before")
    if c.turned:
        # The kernel pairs across the whole head. The checkpoint pairs across the part that turns.
        base = float(np.float32(c.theta ** (c.head_dim / c.turned)))
        turns = frequencies(base, c.head_dim)
        turns[c.turned // 2:] = 0
        own = replace(own, max_timescale=base, frequencies=tuple(turns.tolist()))
    elif c.frequencies:
        own = replace(own, max_timescale=c.max_timescale, frequencies=c.frequencies)
    return LookAhead(own, "look_ahead", (c.layers - 1,), 6, 0, table_scale=scale, table="embed" if tied else "head")


class Look(LateDrafted):
    def build(self):
        g, c, t = self.g, self.c, self.t
        state = self.stream_norm(self.layers(self.begin()), "norm")
        if self.kind == "prompt":
            words = self.inputs["tokens"]
            if t > 1:
                words = g.concat([g.slice(words, [0, 1], [1, t - 1]), g.slice(words, [0, t - 1], [1, 1])], 1)
        else:
            x = g.add(state, self.linear(state, "back", c.hidden)) if c.back_at_head else state
            scores = self.scaled(self.linear(x, "head", c.vocab), c.logit_scale)
            words = self.largest(scores, 2)
            self.result("logits", scores)

        rows = self.pair(self.vectors(words, t), state, "h")
        x = self.unit(rows)
        if self.kind != "verify":
            size = c.kv_heads * c.head_dim
            k, v = (heads_first(g, self.linear(x, "look." + part, size), c.head_dim) for part in "kv")
            k = rms_norm(g, k, g.weight("look.kn", [c.head_dim]), self.drafter.config)
            self.remember(c.layers, rope(g, k, self.positions, self.drafter.config), v)
            if self.kind == "decode":
                self.empty_drafts()
            return

        kept = self.right(words)
        q, k, v = self.project_pairs(x, self.positions)
        caches = self.remember(c.layers, k, v)
        row, x, q = (self.picked(y, kept, axis) for y, axis in ((rows, 1), (x, 1), (q, 2)))
        self.result("activations", self.digits(self.ahead(kept, row, x, q, caches)))

    def vectors(self, words, count):
        g, c = self.g, self.c
        rows = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(words, [count]), g.weight("embed", [c.vocab, c.hidden])], [count, c.hidden])
        return g.reshape(rows, [1, count, c.hidden])

    def unit(self, x, embedding=False):
        n = self.c.hidden
        return rms_norm(self.g, x, self.g.constant(np.ones(n), [n]), self.drafter.config if embedding else self.drafter.state_config)

    def pair(self, vectors, state, part):
        x = self.unit(self.scaled(vectors, self.drafter.table_scale), embedding=True)
        # Scale the inputs so neither projection needs smaller stored scales.
        if self.drafter.state != 1:
            x, state = (self.scaled(y, 1 / self.drafter.state) for y in (x, state))
        return self.g.add(self.linear(x, "look.e", self.c.hidden), self.linear(state, "look." + part, self.c.hidden))

    def project_pairs(self, x, at):
        c = self.drafter.config
        gains = [self.g.weight("look." + name, [c.head_dim]) for name in ("qn", "kn")]
        return qkv_norm_rope(self.g, self.linear(x, "look.qkv", c.joined), at, c, c.q_scale, True, gains)

    def ahead(self, kept, row, x, q, caches):
        g, c = self.g, self.drafter.config
        group = c.heads // c.kv_heads
        mask = self.picked(self.mask, self.plus(kept, g.integers([0] * group), [group]), 2)
        first = self.picked(self.input_pos, kept, 0)
        extra, words = [], []
        for i in range(self.drafts):
            if i:
                row = self.pair(vector, state, "h2")
                x = self.unit(row)
                at = g.reshape(g.add(first, g.integers([i])), [1, 1])
                q, k, v = self.project_pairs(x, at)
                extra.append((k, v))
            query = g.reshape(self.scaled(q, c.q_scale), [1, c.kv_heads, group, c.head_dim])
            value = self.attention(query, mask, caches, extra)
            y = self.gated(value, self.head_gate(x, "look."))
            row = g.add(row, self.linear(y, "look.o", c.hidden))
            mid = swiglu(g, self.linear(self.unit(row), "look.gu", 2 * c.ffn))
            state = self.unit(g.add(row, self.linear(mid, "look.down", c.hidden)))
            word, vector = self.choose(state, i + 1 < self.drafts)
            words.append(word)
        return g.concat(words, 1) if len(words) > 1 else words[0]

    def attention(self, q, mask, caches, extra):
        """One softmax across both stores. Only runtime_bmm can read the packed caches here."""
        g, (keys, values) = self.g, caches
        scores = g.select(mask, runtime_bmm(g, q, keys, self.live, False), g.number(HIDDEN_16))
        if not extra:
            return runtime_bmm(g, g.softmax(scores), values, self.live, True)
        count = len(extra)
        k, v = (g.concat(parts, 2) if count > 1 else parts[0] for parts in zip(*extra))
        prefix = [g.product(q, k)]
        # Keep the first slot of the cache on a boundary of four numbers.
        if gap := -count % 4:
            shape = g.shapes[q][:-1] + [gap]
            prefix.append(g.constant(np.full(shape, HIDDEN_16), shape))
        share = g.softmax(g.concat([*prefix, scores], 3))
        here = g.slice(share, [0] * 4, [*g.shapes[q][:-1], count])
        there = g.slice(share, [0, 0, 0, count + gap], g.shapes[scores])
        local = g.op(OP.BATCH_MATMUL, [here, v], g.shapes[q], options=tfl.BatchMatMulOptionsT())
        return g.add(local, runtime_bmm(g, there, values, self.live, True))

    def candidates(self, scores):
        g = self.g
        best = self.largest(g.reshape(scores, [1, GROUPS, self.c.vocab // GROUPS]), 2)
        offsets = g.constant(np.arange(GROUPS), [1, GROUPS], INT32)
        return g.reshape(g.add(g.multiply(best, g.integers([GROUPS])), offsets), [GROUPS])

    def choose(self, state, more):
        g, c, table = self.g, self.c, self.drafter.table
        scores = self.linear(self.linear(state, "look.small_in", COLUMNS), "look.small_out", c.vocab)
        ids = self.candidates(scores)
        vectors = g.op(OP.EMBEDDING_LOOKUP, [ids, g.weight(table, [c.vocab, c.hidden])], [GROUPS, c.hidden])
        x = g.add(state, self.linear(state, "look.back", c.hidden))
        true = g.product(g.reshape(x, [1, 1, 1, c.hidden]), g.reshape(vectors, [1, 1, GROUPS, c.hidden]))
        best = g.reshape(self.largest(true, 3), [1])
        word = g.reshape(self.picked(ids, best, 0), [1, 1])
        if not more:
            return word, None
        if table == "embed":
            return word, self.picked(g.reshape(vectors, [1, GROUPS, c.hidden]), best, 1)
        return word, self.vectors(word, 1)

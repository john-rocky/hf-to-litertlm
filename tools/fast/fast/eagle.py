"""EAGLE 3. Slot j pairs the target state at j-1 with token j.

Keep projected states separately so even the first pair of a call has its
real successor. A cut can fall anywhere in the previous verify call. Only
the masked prefix participates in attention. Guesses never write either store.
"""
from dataclasses import replace

import numpy as np

from . import whole_groups
from .drafted import Drafted
from .drafter_weights import DIGIT, SMALL
from .graph import BOOL, INT32, OP
from .look_ahead import Look
from .operators import heads_first, rms_norm, rope, runtime_bmm, swiglu


def carry(c):
    return replace(c, heads=1, kv_heads=1, head_dim=c.hidden, frequencies=(), rope_gain=1.0)


class Recurrent(Drafted):
    def build(self):
        g, d, t = self.g, self.drafter, self.t
        c = d.config
        self.padded_cache = self.kind == "prompt"
        h = self.layers(self.begin())
        if self.kind != "prompt":
            scores = self.scores(h, all_rows=True)
            self.result("logits", whole_groups.fill(g, scores))
        rows = self.linear(self.evened([self.taps[layer] for layer in d.taps]), "draft.fc", c.hidden)
        self.slots = g.constant(np.arange(c.cache), [1, 1, 1, c.cache], INT32)
        previous = self.previous(rows)
        vector = self.vectors(self.inputs["tokens"], t) if d.has_table else self.vectors_in
        pair, _ = self.pair(vector, previous)
        positions = self.offset(self.positions, d.position - 1)
        k, v = self.kv(pair, positions)
        caches = self.written(0, k, v, self.live)
        if self.kind == "decode":
            self.empty_drafts()
        elif self.kind == "verify":
            best = self.largest(scores, 2)
            kept = self.right(best)
            # Padded verifier rows must never advance the cut.
            end = g.slice(g.reshape(self.live, [7]), [1], [1])
            last = g.subtract(self.offset(end, -1), g.slice(self.input_pos, [0], [1]))
            kept = self.whole(OP.MINIMUM, [kept, last], [1])
            anchor = self.picked(g.reshape(best, [t]), kept, 0)
            first = self.picked(self.input_pos, kept, 0)
            words = self.guesses(caches, first, anchor, self.picked(rows, kept, 1))
            self.result("activations", self.digits(words))

    def evened(self, taps):
        """The states as fc reads them. The gains of these norms are in fc, for the target can hold its states in turned coordinates."""
        g, d = self.g, self.drafter

        def even(x):
            n = g.shapes[x][-1]
            return rms_norm(g, x, g.constant(np.ones(n, "f4"), [n]), d.config)

        x = g.concat([even(x) for x in taps] if d.even == "each" else taps, 2)
        return even(x) if d.even == "whole" else x

    def offset(self, at, delta):
        return self.g.add(at, self.g.integers([delta])) if delta else at

    def previous(self, rows):
        """Read just one boundary row, through the kernel for packed values."""
        g, t, n = self.g, self.t, self.c.hidden
        c, layer = self.c, self.c.draft_start + 1
        self.c = carry(c)
        values = g.reshape(rows, [1, 1, t, n])
        _, store = self.remember(layer, self.scaled(values, 0.), values)
        self.c = c
        index = self.offset(g.slice(self.input_pos, [0], [1]), -1)
        select = g.op(OP.EQUAL, [self.slots, index], g.shapes[self.slots], BOOL)
        prior = g.reshape(runtime_bmm(g, g.cast(select), store, self.live, True), [1, 1, n])
        return g.concat([prior, g.slice(rows, [0, 0, 0], [1, t - 1, n])], 1) if t > 1 else prior

    def vectors(self, ids, count):
        g, d, c = self.g, self.drafter, self.drafter.config
        table = "draft.embed" if d.has_table else "embed"
        x = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(ids, [count]), g.weight(table, [c.vocab, c.hidden])], [count, c.hidden])
        return g.reshape(x, [1, count, c.hidden])

    def norm(self, x, name, embedding=False):
        d = self.drafter
        return rms_norm(self.g, x, self.g.weight(name, [d.config.hidden]), d.config if embedding else d.state_config)

    def pair(self, vector, state):
        d = self.drafter
        if d.back:
            vector = self.linear(vector, "draft.unturn", d.config.hidden)
        embed = self.norm(self.scaled(vector, d.table_scale), "d0.in_norm", True)
        hidden = self.norm(state, "d0.hidden_norm")
        return self.g.concat([embed, hidden], 2), hidden

    def kv(self, pair, at):
        g, c = self.g, self.drafter.config
        k, v = (heads_first(g, self.linear(pair, "d0." + role, c.kv_heads * c.head_dim), c.head_dim) for role in "kv")
        return self.turned(k, at), v

    def turned(self, x, at):
        c = self.drafter.config
        return self.draft_turn(x, at) if c.frequencies else rope(self.g, x, at, c)

    def mask_to(self, first):
        g = self.g
        # Slot zero has no predecessor. Compare only integers, even above 2048.
        visible = g.op(OP.LESS_EQUAL, [self.slots, first], g.shapes[self.slots], BOOL)
        zero = g.multiply(first, g.integers([0]))
        paired = g.op(OP.GREATER, [self.slots, zero], g.shapes[visible], BOOL)
        return g.op(OP.LOGICAL_AND, [visible, paired], g.shapes[visible], BOOL)

    def near(self, mask, first, step):
        """The query of guess `step` stands at slot first + 1 + step. A window ends that many slots behind it."""
        g, far = self.g, self.drafter.windows[0]
        if not far:
            return mask
        inside = g.op(OP.GREATER, [self.slots, self.offset(first, step + 1 - far)], g.shapes[self.slots], BOOL)
        return g.op(OP.LOGICAL_AND, [mask, inside], g.shapes[mask], BOOL)

    def mapped(self, short):
        """Reassemble the target ID as an integer before the next lookup."""
        g = self.g
        x = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(short, [1]), g.weight("draft.names", [self.drafter.short, 4])], [1, 4])
        parts = g.cast(g.reshape(x, [4]), INT32)
        hi, lo = g.slice(parts, [0], [2]), g.slice(parts, [2], [2])
        digits = g.add(g.multiply(hi, g.integers([SMALL])), lo)
        return g.add(g.multiply(g.slice(digits, [0], [1]), g.integers([DIGIT])), g.slice(digits, [1], [1]))

    def guesses(self, caches, first, token, state):
        g, d, c = self.g, self.drafter, self.drafter.config
        extra, ids = [], []
        mask = self.mask_to(first)
        for i in range(self.drafts):
            pair, hidden = self.pair(self.vectors(token, 1), state)
            at = g.reshape(self.offset(first, i + d.position), [1, 1])
            extra.append(self.kv(pair, at))
            q = heads_first(g, self.linear(pair, "d0.q", c.heads * c.head_dim), c.head_dim)
            q = self.scaled(self.turned(q, at), c.q_scale)
            q = g.reshape(q, [1, c.kv_heads, c.heads // c.kv_heads, c.head_dim])
            value = Look.attention(self, q, self.near(mask, first, i), caches, extra)
            value = g.reshape(value, [1, 1, c.heads * c.head_dim])
            residual = self.scaled(hidden, 1 / d.state) if d.norm_before_residual else state
            row = g.add(residual, self.linear(self.scaled(value, 1 / d.inner), "d0.o", c.hidden))
            x = self.linear(self.norm(row, "d0.post_norm"), "d0.gu", 2 * c.ffn)
            if d.inner != 1:
                x = g.multiply(x, g.constant(np.repeat([1, 1 / d.inner], c.ffn), [1, 1, 2 * c.ffn]))
            state = g.add(row, self.linear(swiglu(g, x), "d0.down", c.hidden))
            output = self.norm(state, "draft.last_norm")
            ids.append(self.largest(self.linear(output, "draft.head", d.short), 2))
            if i + 1 < self.drafts:
                token = self.mapped(ids[-1])
                if d.norm_output:
                    state = self.scaled(output, 1 / d.state)
        return g.concat(ids, 1) if len(ids) > 1 else ids[0]

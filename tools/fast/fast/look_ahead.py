"""The single look-ahead layer published with Qwen 3.5.

Pair j combines the state at j with the vector of token j+1. In a prompt the last
successor is unknown. Repeat the last vector at the edge of a picture prompt.
Text graphs shift token numbers including padding. Else use the winner at each row. Wrong pairs lie behind the mask of the
last accepted row and the next call overwrites them. Only pairs made by the layer
itself stay outside the caches.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import whole_groups
from .drafter import Drafter
from .errors import Refused
from .graph import BOOL, INT32, OP, frequencies, tfl
from .late import LateDrafted
from .operators import HIDDEN_16, heads_first, qkv_norm_rope, rms_norm, rope, runtime_bmm, swiglu
from .record import Config, ExpertConfig

GROUPS, COLUMNS = 512, 512


@dataclass(frozen=True)
class LookAhead(Drafter):
    table: str = "head"

    @property
    def groups(self):
        return min(GROUPS, self.config.vocab)

    def runs(self):
        """(first score, groups, scores per group). Word i belongs to group i % groups.
        Store the longer groups first so no padding can win a lookup."""
        width, extra = divmod(self.config.vocab, self.groups)
        if extra:
            yield 0, extra, width + 1
        yield extra * (width + 1), self.groups - extra, width

    def rows(self, drafts):
        return 0  # no extra slots in the cache


def layer(c, tied, scale=1.0):
    if not c.linear_heads or not c.channel_gates or c.qk_norm != "before":
        raise Refused("The look-ahead layer needs a Qwen 3.5 language model. Take the file made from that model.")
    own = Config(1, c.hidden, c.heads, c.kv_heads, c.head_dim, c.ffn, c.vocab, c.cache, c.theta, c.norm_eps, qk_norm="before")
    if c.mixture:
        block = 32 if not (c.hidden % 32 or c.mixture.width % 32) else 0
        bits = 8 if c.hidden % 2 or c.mixture.width % 2 else 4
        own = ExpertConfig(**vars(own), mixture=replace(c.mixture, bits=bits, block=block, inside=0, blocks=()),
                           expert_layers=(0,), shared_layers=(0,), gated_shared=(0,), shared_width=c.ffn)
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
        if self.kind == "prompt" and "embeddings" in self.inputs:
            vectors = self.successors(self.vectors_in)
        elif self.kind == "prompt":
            words = self.inputs["tokens"]
            if t > 1:
                words = g.concat([g.slice(words, [0, 1], [1, t - 1]), g.slice(words, [0, t - 1], [1, 1])], 1)
        else:
            x = g.add(state, self.linear(state, "back", c.hidden)) if c.back_at_head else state
            scores = self.scaled(self.linear(x, "head", c.vocab), c.logit_scale)
            words = self.largest(scores, 2)
            self.result("logits", whole_groups.fill(g, scores))

        if "embeddings" not in self.inputs:
            vectors = self.vectors(words, t)
        rows = self.pair(vectors, state, "h")
        x = self.unit(rows)
        if self.kind == "prompt":
            size = c.kv_heads * c.head_dim
            k, v = (heads_first(g, self.linear(x, "look." + part, size), c.head_dim) for part in "kv")
            k = rms_norm(g, k, g.weight("look.kn", [c.head_dim]), self.drafter.config)
            k = self.picture_keys(k) if self.told else rope(g, k, self.positions, self.drafter.config)
            self.remember(c.draft_start, k, v)
            return

        q, k, v = self.project_pairs(x, self.positions)
        caches = self.remember(c.draft_start, k, v)
        if self.kind == "verify":
            kept = self.right(words)
            row, x, q = (self.picked(y, kept, axis) for y, axis in ((rows, 1), (x, 1), (q, 2)))
        else:
            row, kept = rows, g.integers([0])
        self.result("activations", self.digits(self.ahead(kept, row, x, q, caches)))

    def successors(self, vectors):
        """Use the next word or projected picture cell, without the position columns."""
        from .convolutions import real_tokens

        g, t, n = self.g, self.t, self.c.hidden
        if t == 1:
            return vectors
        next_rows = g.concat([g.slice(vectors, [0, 1, 0], [1, t - 1, n]), g.slice(vectors, [0, t - 1, 0], [1, 1, n])], 1)
        # The next call's first vector is unknown. Never read old padding in its place.
        flags, _ = self.real if self.told else real_tokens(g, self.mask, t)
        flags = g.concat([g.slice(flags, [0, 1, 0], [1, t - 1, 1]), g.constant([0], [1, 1, 1])], 1)
        return g.select(g.cast(flags, BOOL), next_rows, vectors)

    def picture_keys(self, k):
        """Turn in checkpoint order with the same three positions as the language layers."""
        from .look_ahead_weights import head_order

        g, order = self.g, head_order(self.drafter.config)
        self.stretched = self.rotated = True
        keys = self.turn(g.gather(k, g.integers(np.argsort(order)), 3))
        return g.gather(keys, g.integers(order), 3)

    def vectors(self, words, count):
        g, c = self.g, self.c
        rows = self.token_rows(g.reshape(words, [count]), count)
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
        indices = g.integers([0] * group)
        positions = g.reshape(self.positions, [self.t]) if self.c.places else self.input_pos
        if self.kind == "verify":
            indices = self.plus(kept, indices, [group])
            positions = self.picked(positions, kept, 0)
        mask = self.picked(self.mask, indices, 2)
        extra, words = [], []
        for i in range(self.drafts):
            if i:
                row = self.pair(vector, state, "h2")
                x = self.unit(row)
                at = g.reshape(g.add(positions, g.integers([i])), [1, 1])
                q, k, v = self.project_pairs(x, at)
                extra.append((k, v))
            query = g.reshape(self.scaled(q, c.q_scale), [1, c.kv_heads, group, c.head_dim])
            value = self.attention(query, mask, caches, extra)
            y = self.gated(value, self.head_gate(x, "look."))
            row = g.add(row, self.linear(y, "look.o", c.hidden))
            unit = self.unit(row)
            mid = swiglu(g, self.linear(unit, "look.gu", 2 * c.ffn))
            feed = self.linear(mid, "look.down", c.hidden)
            if c.mixture:
                from . import look_experts
                feed = look_experts.write(self, unit, feed)
            state = self.unit(g.add(row, feed))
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
        g, groups = self.g, self.drafter.groups
        winners = []
        for start, count, width in self.drafter.runs():
            part = scores if count == groups else g.slice(scores, [0, 0, start], [1, 1, count * width])
            winners.append(self.largest(g.reshape(part, [1, count, width]), 2))
        best = winners[0] if len(winners) == 1 else g.concat(winners, 1)
        offsets = g.constant(np.arange(groups), [1, groups], INT32)
        return g.reshape(g.add(g.multiply(best, g.integers([groups])), offsets), [groups])

    def choose(self, state, more):
        g, c, table, groups = self.g, self.c, self.drafter.table, self.drafter.groups
        scores = self.linear(self.linear(state, "look.small_in", COLUMNS), "look.small_out", c.vocab)
        ids = self.candidates(scores)
        vectors = self.token_rows(ids, groups) if table == "embed" else g.op(
            OP.EMBEDDING_LOOKUP, [ids, g.weight(table, [c.vocab, c.hidden])], [groups, c.hidden])
        x = g.add(state, self.linear(state, "look.back", c.hidden))
        true = g.product(g.reshape(x, [1, 1, 1, c.hidden]), g.reshape(vectors, [1, 1, groups, c.hidden]))
        best = g.reshape(self.largest(true, 3), [1])
        word = g.reshape(self.picked(ids, best, 0), [1, 1])
        if not more:
            return word, None
        if table == "embed":
            return word, self.picked(g.reshape(vectors, [1, groups, c.hidden]), best, 1)
        return word, self.vectors(word, 1)

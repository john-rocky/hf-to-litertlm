"""Recompute EAGLE 3 from the accepted text. No graph caches, padding or digit tables."""
from dataclasses import replace

import numpy as np

from . import draft_rotation
from .errors import Differs


class Loop:
    def __init__(self, d, weights, see=lambda name, x: x):
        self.d, self.w, self.see = d, weights, see
        c = self.c = d.config
        self.eps = float(np.float32(c.norm_eps))
        self.turns = c if c.frequencies else replace(c, frequencies=tuple(1 / np.float32(c.theta ** (np.arange(0, c.head_dim, 2) / c.head_dim))), cache=1)

    def norm(self, x, name):
        return self.see(name, self.w(name) * x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps))

    def pair(self, x, tokens):
        vectors = self.w("draft.embed" if self.d.has_table else "embed").take(np.asarray(tokens))
        if self.d.back:
            vectors = self.w("draft.unturn").times(vectors)
        e = self.norm(vectors * float(np.float32(self.d.table_scale)), "d0.in_norm")
        h = self.norm(x, "d0.hidden_norm")
        return np.column_stack((e, h)), h if self.d.norm_before_residual else x

    def project(self, pair, role, start):
        rows = self.w("d0." + role).times(pair)
        heads = rows.reshape(len(pair), -1, self.c.head_dim)
        c = self.c
        if role != "v":
            at = start if np.ndim(start) else np.arange(start, start + len(pair))
            real, imag = np.split(heads, 2, -1)
            cosine, sine = draft_rotation.waves(self.turns, at)
            z = (real + 1j * imag) * (cosine + 1j * sine)[:, None]
            heads = np.concatenate((z.real, z.imag), -1).astype(rows.dtype)
        return self.see("d0." + role, heads)

    def prefix(self, taps, tokens):
        if self.d.even:
            x = taps.reshape(len(taps), 1 if self.d.even == "whole" else 3, -1)
            taps = (x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)).reshape(taps.shape)
        rows = self.see("d0.input", self.w("draft.fc").times(taps) * self.d.state)
        if len(rows) == 1:
            empty = np.empty((0, self.c.kv_heads, self.c.head_dim))
            return rows, empty, empty
        pairs, _ = self.pair(rows[:-1], tokens[1:len(rows)])
        return rows, self.project(pairs, "k", self.d.position), self.project(pairs, "v", self.d.position)

    def predict(self, context, end, token, count):
        scores, words = self.many(context, [end], [token], count)
        return scores[0], words[0]

    def many(self, context, ends, tokens, count):
        """The guesses behind several places at once: each matrix is expanded once for a step, not once for a place."""
        rows, keys, values = context
        c, d = self.c, self.d
        ends, tokens = np.asarray(ends), np.asarray(tokens)
        state = rows[ends - 1]
        seen = [(keys[:end - 1], values[:end - 1]) for end in ends]
        scores, words = [], []
        for step in range(count):
            at = ends - 1 + d.position + step
            pair, residual = self.pair(state, tokens)
            q, k, v = (self.project(pair, role, at) for role in "qkv")
            found = []
            for i, (keys, values) in enumerate(seen):
                keys, values = np.vstack((keys, k[i:i + 1])), np.vstack((values, v[i:i + 1]))
                if far := d.windows[0]:
                    keys, values = keys[-far:], values[-far:]  # the pair of the query is the last one
                seen[i] = keys, values
                query = q[i].reshape(c.kv_heads, -1, c.head_dim) * float(np.float32(c.q_scale))
                dots = np.einsum("hgd,thd->hgt", query, keys)
                p = np.exp(dots - dots.max(-1, keepdims=True))
                found.append(np.einsum("hgt,thd->hgd", p / p.sum(-1, keepdims=True), values).ravel())
            y = self.see("d0.attention", np.stack(found))
            row = self.see("d0.middle", residual + self.w("d0.o").times(y) * (d.state // d.inner))
            unit = self.norm(row, "d0.post_norm")
            gate, up = (self.see("d0." + name, self.w("d0." + name).times(unit)) for name in ("gate", "up"))
            product = self.see("d0.product", up * gate / (1 + np.exp(-gate)))
            state = self.see("d0.output", row + self.w("d0.down").times(product) * (d.state // d.inner))
            normalized = self.norm(state, "draft.last_norm")
            if d.norm_output:
                state = normalized
            score = self.see("draft.head", self.w("draft.head").times(normalized))
            tokens = self.w.ids[score.argmax(-1)]
            scores.append(score)
            words.append(tokens)
        return np.stack(scores, 1), np.stack(words, 1)


class Pairs:
    def __init__(self, passes):
        self.p = passes
        self.loop = Loop(passes.d, passes.weights)

    def watch(self, graph):
        return {op.outputs[0]: "eagle scores" for op in graph.operators
                if op.kind == "FULLY_CONNECTED" and op.inputs[1].name.endswith(":draft.head")}

    def compare(self, name, at, end, given, out):
        p = self.p
        context = self.loop.prefix(np.stack(p.reply.taps[:end]), p.tokens)
        rows, keys, values = context
        first = p.c.draft_start
        actual = out[f"kv_cache_v_{first + 1}"][0, 0, :, :end].T
        p.same("Projected states", name, at, actual, rows / p.d.state)
        if end > 1:
            for role, expected in zip("kv", (keys, values)):
                got = out[f"kv_cache_{role}_{first}"][0]
                made = got.transpose(1, 0, 2) if role == "k" else got.transpose(2, 0, 1)
                p.same(f"Verified pairs ({role})", name, at, made[1:end], expected)
        if name == "verify":
            anchor = p.reply.scores[end - 1].argmax()
            scores, words = self.loop.predict(context, end, anchor, p.drafts)
            actual = out.get("eagle scores", [])
            if len(actual) != p.drafts:
                raise Differs("Expected one EAGLE 3 score row per guess.", 1.)
            for i, (found, wanted) in enumerate(zip(actual, scores)):
                p.same(f"Scores for guess {i+1}", name, at, found.ravel(), wanted)
            p.words(at, out, words)

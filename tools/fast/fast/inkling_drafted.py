"""DFlash 2 beside Inkling. One more tap follows the last block and final norm."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import draft_settings, pass_graph
from .dflash2_settings import BEST
from .drafter import Drafter, configured
from .errors import Refused
from .graph import BOOL, INT32, OP, Model, tfl
from .inkling_graph import Call
from .late import LateDrafted, queues
from .parts import Form


@dataclass(frozen=True)
class Draft(Drafter):
    cap: float = 0.
    embed_eps: float = 0.  # zero reads the shared table directly


def settings(raw, c, *, mask_token=None):
    return build(read(raw, c, mask_token=mask_token), c)


def read(raw, c, *, mask_token=None):
    # The author counts visits in num_target_layers. There is also the readout,
    # whose number is one past the last zero-based visit.
    target = SimpleNamespace(layers=len(c.order), hidden=c.hidden, vocab=c.vocab)
    return draft_settings.read(raw, target, mask_token=mask_token)


def build(s, c):
    visits = len(c.order)
    s = s.copy()
    if s.get("architectures") != ["DFlash2DraftModel"] or s.get("model_type") != "qwen3" or s.get("num_target_layers") != visits:
        raise Refused(f"Give an Inkling DFlash 2 draft model made for {visits} target visits.")
    taps = s.get("target_layer_ids")
    if not taps or taps != sorted(set(taps)) or taps[0] < 0 or taps[-1] != visits:
        raise Refused(f"Inkling needs increasing, distinct target_layer_ids ending at final norm visit {visits}.")
    if s.pop("selector_softcap_mode", None) != "after_correction" or s.pop("final_logit_softcapping", None) != c.cap:
        raise Refused(f"The Inkling selector needs selector_softcap_mode after_correction and final_logit_softcapping {c.cap}.")
    if s.get("is_causal") is not False or s.get("attention_dropout", 0) != 0 or s.get("tie_word_embeddings", False) is not False:
        raise Refused("Use the noncausal Inkling draft block with no dropout and untied embeddings.")
    if c.output < BEST:
        raise Refused(f"The output vocabulary needs at least {BEST} tokens for the draft selector.")
    target = SimpleNamespace(layers=visits+1, hidden=c.hidden, vocab=c.vocab, parts=(), cache=c.cache, logit_scale=1.)
    d = configured(s, target)
    if d.kind != "dflash2" or d.own_head or d.block > 8 or d.best != BEST:
        raise Refused(f"Use DFlash 2 with the shared output matrix, a block_size of at most eight and selector_top_k={BEST}.")
    return Draft(**vars(d), cap=c.cap)


def count(c, d, asked):
    from . import draft_lengths

    drafts = draft_lengths.count(c, d, asked or d.most, d.most)
    if not 1 <= drafts <= d.most or 2 * (drafts + 1) + 5 > c.cache:
        raise Refused(f"Choose 1 to {d.most} drafts and leave room for two verification calls and five more tokens.")
    return drafts


def choose(call, anchor, x):
    """Keep the sixteen largest uncorrected logits, even if two ids have the same low byte."""
    g, d, n = call.g, call.drafter, call.drafts
    scores = call.linear(x, "head", call.c.output)
    shape = [1, n, BEST]
    best = g.op(OP.TOPK_V2, [scores, g.constant([BEST], [], INT32)], shape, options=tfl.TopKV2OptionsT())
    ids = g.tensor(shape, INT32, "candidates")
    g.sub.operators[-1].outputs.append(ids)
    ids = g.reshape(ids, [n * BEST])

    def book(name, indices, rows):
        table = g.weight("draft." + name, [d.config.vocab, d.selector])
        return g.op(OP.EMBEDDING_LOOKUP, [indices, table], [rows, d.selector])

    after = g.reshape(book("succ", ids, n * BEST), [n, BEST, d.selector])
    state = call.linear(x, "draft.state", d.selector)
    words, word = [], anchor
    for i in range(n):
        def row(values):
            return g.slice(values, [0, i, 0], [1, 1, g.shapes[values][-1]]) if n > 1 else values
        before = book("pred", word, 1)
        following = g.slice(after, [i, 0, 0], [1, BEST, d.selector]) if n > 1 else after
        total = g.add(row(best), g.product(g.multiply(row(state), before), following))
        capped = g.multiply(g.each(OP.TANH, g.multiply(total, g.number(1 / d.cap))), g.number(d.cap))
        g.sub.tensors[capped].name = f"fit {i}"
        place = g.reshape(call.largest(capped, 2), [1])
        word = call.picked(ids, g.add(place, g.integers([i * BEST])) if i else place, 0)
        words.append(word)
    return g.reshape(g.concat(words, 0) if n > 1 else word, [1, n])


class Checking(LateDrafted):
    def build(self):
        target = self.target = Call(self.g, self.c, self.t)
        target.delay = self
        target.verify = self.kind == "verify"
        h = target.begin()
        self.inputs, self.outputs = target.inputs, target.outputs
        self.input_pos, self.live = target.pos, target.live
        self.positions = self.g.reshape(self.input_pos, [1, self.t])
        self.names = iter(queues(self.c, self.drafter.config.layers))
        g, w, t = self.g, self.drafts + 1, self.t
        cut = self.count(w)
        self.commit = cut if target.verify else g.add(cut, target.count if target.count is not None else g.integers([1]))
        self.now = g.add(g.integers(range(t)), cut)
        # Leave yesterday's accepted rows at the front. Today's rows follow
        # them without a gap. No operation reads a state outside its kernel.
        index = g.integers(range(w + t))
        after = g.op(OP.GREATER_EQUAL, [index, cut], [w+t], BOOL)
        skip = g.multiply(g.cast(after, INT32), g.subtract(g.integers([w]), cut))
        self.order = self.whole(OP.MINIMUM, [g.add(index, skip), g.integers([w+t-1])], [w+t])
        blocks = target.layers(h, self.passed)
        for port, value in target.outputs.items():
            g.sub.tensors[value].name = "out_" + port
        y = target.finish(blocks)
        self.passed(len(self.c.order), y)
        self.complete(y)

    def rows(self, x, change):
        g, w = self.g, self.drafts + 1
        # A filter can have at most eight taps. Exchange a whole block as
        # one wide row so even the eight-row verifier needs only two taps.
        width = g.shapes[x][-1]
        shape = [1, 1, w * width]
        pending = g.reshape(x, shape) if self.target.verify else None
        old = g.reshape(self.exchange(pending, shape), [1, w, width])

        def place(before, current):
            return g.gather(g.concat([before, current], 1), self.order, 1)

        # The filter stores raw projections. The old dynamic coefficients
        # affect only discarded outputs, so they need no queue of their own.
        if change is not None:
            shape = [1, w, g.shapes[change][-1]]
            change = place(g.constant(np.zeros(shape), shape), change)
        return place(old, x), change, self.commit

    def scores(self, h, all_rows):
        return self.target.scores(h)

    def write_cache(self, k, v, live, ks, vs):
        return pass_graph.cache(self.g, k, v, live, ks, vs, self.input_pos)


def write(c, lengths, d, drafts, check="one_operator"):
    model = Model()
    model.bodies = {}
    calls = [(f"prefill_{length}", "prompt", length) for length in lengths]
    calls += [("decode", "decode", 1), ("verify", "verify", drafts + 1)]
    for name, kind, length in calls:
        call = Checking(model.graph(name), c, Form(), kind, length, d, drafts, check)
        call.build()
        model.signature(call.g, call.inputs, call.outputs)
    return model.serialize()

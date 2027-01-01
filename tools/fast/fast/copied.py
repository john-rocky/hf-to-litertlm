"""Draft from the text itself. Only the positions up to the accepted prefix are visible.

The next call overwrites the first wrong guess (or first padding token). A cut,
a second prompt and plain steps between speculative runs work the same way.
"""

import numpy as np

from . import whole_groups
from .drafted import Drafted, MOST, width
from .drafter import Drafter
from .drafter_weights import DIGIT
from .graph import BOOL, INT32, OP, tfl
from .late import LateDrafted
from .record import Config

DEFAULT = 3


def lookup(config):
    if config.expert_layers:
        raise ValueError("it has layers with experts. Use a trained draft model instead of copy")
    if config.prefill_input != "tokens" or config.places:
        raise ValueError("copy needs token prompts. Use a text-only base file")
    if config.window:
        raise ValueError("copy needs the full conversation and cannot use a sliding window")
    if config.vocab > 2049 * DIGIT:
        raise ValueError("the vocabulary is too large for two exact token digits")
    # One cache pair, no decoder layers to run.
    pair = Config(1, 4, 1, 1, 4, 4, config.vocab, config.cache, config.theta, config.norm_eps)
    return Drafter(pair, "copy", (), MOST if config.conv_layers else 15, 0)


class Copied(Drafted):
    def build(self):
        g = self.g
        h = self.layers(self.begin())
        history = self.history()
        if self.kind == "prompt":
            return
        scores = self.scores(h, all_rows=True)
        if self.kind == "decode":
            # Never convert a position to a half, even to multiply it by zero.
            zero = g.cast(g.multiply(self.inputs["tokens"], g.integers([0])))
            row = g.reshape(zero, [1, 1, 1])
            self.result("activations", g.concat([row] * width(self.drafts), 2))
        else:
            anchor, kept = self.judged(scores)
            last = g.add(g.slice(self.input_pos, [0], [1]), kept)
            ids, length = self.search(history, last, anchor)
            self.result("activations", self.digits(ids))
        self.result("logits", whole_groups.fill(g, scores))

    def right(self, best):
        # A caller of VerifyDraft may give fewer drafts than the graph holds.
        g = self.g
        end = g.reshape(g.slice(self.live, [0, 0, 0, 1], [1, 1, 1, 1]), [1])
        count = g.subtract(end, g.slice(self.input_pos, [0], [1]))
        return self.whole(OP.MINIMUM, [super().right(best), g.subtract(count, g.integers([1]))], [1])

    def history(self):
        """The GPU binds the cache in place only through the cache update operator."""
        g, c, t = self.g, self.c, self.t
        ids, base = self.inputs["tokens"], g.integers([DIGIT])
        high = self.whole(OP.DIV, [ids, base], [1, t], tfl.DivOptionsT())
        low = g.subtract(ids, g.multiply(high, base))
        # In add_values_to_cache_kernel.cc a single head of four numbers
        # makes K's vector index exactly the token position. This agrees with
        # the ordinary CPU layout. V is required by the operator but unused.
        digits = [g.reshape(g.cast(x), [1, 1, t, 1]) for x in (high, low)]
        zero = g.multiply(digits[0], g.number(0))
        key = g.concat([*digits, zero, zero], 3)
        keys, _ = self.written(0, key, g.concat([zero] * 4, 3), self.live)
        if self.kind == "verify":
            rows = g.reshape(keys, [1, g.shapes[keys][2], 4])
            return [g.slice(rows, [0, 0, i], [1, c.cache, 1]) for i in (0, 1)]

    def search(self, history, last, anchor):
        """Return the guesses and match length separately for a future fallback.

        Candidate j ends at j. The query ends one past last, on the bonus
        token. Left padding makes comparisons at j = 0 and 1 unambiguous.
        """
        g, size, n = self.g, self.c.cache, self.drafts
        one, stride = g.integers([1]), g.integers([size])
        high, low = (g.cast(g.reshape(x, [1, size]), INT32) for x in history)
        words = g.add(g.multiply(high, g.integers([DIGIT])), low)
        padded = g.concat([g.constant([-1, -2], [1, 2], INT32), words], 1)
        previous = self.picked(padded, self.plus(last, g.integers([1, 2]), [2]), 1)
        shape = [1, size]

        def same(a, b):
            return g.op(OP.EQUAL, [a, b], shape, BOOL)

        pos = g.constant(np.arange(size), shape, INT32)
        live = g.op(OP.LESS_EQUAL, [pos, last], shape, BOOL)
        single = g.op(OP.LOGICAL_AND, [live, same(words, anchor)], shape, BOOL)
        double = same(g.slice(padded, [0, 1], shape), g.slice(previous, [0, 1], [1, 1]))
        triple = same(g.slice(padded, [0, 0], shape), g.slice(previous, [0, 0], [1, 1]))
        extra = g.multiply(g.cast(double, INT32), g.add(g.cast(triple, INT32), one))
        # Unique INT32 ranks. Zero means no match, then recency within each length.
        rank = g.multiply(g.cast(single, INT32), g.add(g.add(g.multiply(extra, stride), pos), one))
        at = self.whole(OP.MINIMUM, [self.largest(rank, 1), last], [1])
        score = self.picked(rank, at, 1)
        length = self.whole(OP.DIV, [g.subtract(g.add(score, stride), one), stride], [1, 1], tfl.DivOptionsT())

        # The bonus equals words[at], so wrapping to at also covers the bonus
        # without reading a slot beyond last, even at the end of the cache.
        period = g.add(g.subtract(last, at), one)
        step = g.integers(range(1, n + 1))
        turns = self.whole(OP.DIV, [step, period], [n], tfl.DivOptionsT())
        # Keep the computed tensor on the left. WebGPU can reverse a SUB
        # with a constant vector on the left.
        indices = g.subtract(self.plus(at, step, [n]), g.multiply(turns, period))
        found = g.cast(g.op(OP.GREATER, [length, g.integers([0])], [1, 1], BOOL), INT32)
        return g.multiply(self.picked(words, indices, 1), found), length


class LateCopied(Copied, LateDrafted):
    """Reuse the delayed state updates of the linear attention decoder."""

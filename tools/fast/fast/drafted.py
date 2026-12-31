"""Writes the graphs of a language model with a draft model inside, for the released runtime as it is.

    write_drafted(config, form, lengths, drafter, drafts, check) -> bytes

The runtime knows such files by the signature `verify` and by a small model of the kind `tf_lite_mtp_drafter` (hand_out.py). It switches the drafts on where an application asks for
them, and uses `decode` where nobody does. One pass of `verify` reads W = drafts + 1 tokens: the last one of the reply so far, and the drafts of the pass before. The runtime compares the
scores of the pass with the drafts and keeps them up to the first wrong one. This graph does the same by itself. So in the same pass it knows the token behind the last right draft, and lets
the draft model write the next drafts behind that one. They leave the graph in the output `activations`, two numbers for each (token // 512, token % 512). The runtime does not look into
that output: it hands it to the small model, which gives the drafts out one by one.

What the draft model needs of the text are keys and values that come from the results of some layers of the language model. So every graph of the file writes them, a prompt too, into caches
of their own behind those of the language model. The rows of the block go into the same caches, behind the rows of the pass, and the next pass writes over them.
"""
from dataclasses import replace

import numpy as np

from . import dflash2
from .decoder import Call, known
from .drafter_weights import DIGIT, HALF, SMALL
from .graph import BOOL, INT32, OP, Model, filled, tfl
from .operators import cache_update, heads_first, live_range, qkv_norm_rope, rms_norm, rope, sdpa, swiglu
from .parts import forms_of

CHECKS = "one_operator", "pairs"
MOST = 6  # one operator for the state of a convolution keeps 7 rows at most


def width(drafts):
    """How many numbers a row of `activations` has: two for each draft, filled up to a power of two."""
    return 1 << (2 * drafts - 1).bit_length()


def write_drafted(config, form, lengths, drafter, drafts, check="one_operator", *, low_scores=False):
    """`check` says how `verify` writes the attention of the language model and of the block. one_operator: all rows at once. pairs: two rows an operator. For three rows and more LiteRT's
    delegate for Metal takes the kernel of a prompt, which reads the whole talk on a few cores of the GPU however few the rows are; for one or two rows it takes the one of a single token."""
    limit = drafter.most if drafter.kind == "copy" else min(drafter.most, MOST)
    if not 1 <= drafts <= limit:
        raise ValueError(f"this draft model writes 1 to {limit} drafts in a pass, and {drafts} were asked for")
    if check not in CHECKS:
        raise ValueError(f"check: {check!r} is not one of {', '.join(CHECKS)}")
    if config.kv_scales:
        raise ValueError("A draft model cannot use an 8-bit key/value cache.")
    prompt, decode = forms_of(form)
    known(config, lengths, decode)
    if "written" in (prompt.cache, decode.cache):
        raise ValueError("a draft model needs the operator for the cache")
    if "embeddings" in (config.prefill_input, config.decode_input):
        raise ValueError("a draft model needs graphs that look their tokens up themselves")
    # The last layer can have low scores that a prompt ending at its cache never computed.
    attention = "two_products" if low_scores else prompt.attention
    if drafter.taps and max(drafter.taps) == config.layers - 1:
        prompt = replace(prompt, end="logits", attention=attention)
    kind, model = late_class(config), Model()
    if config.linear_heads and config.parts:
        if drafter.kind != "dflash2":
            raise ValueError("dory2 needs a DFlash 2 draft model")
        model.bodies = {}
    if drafter.kind == "copy":
        from .copied import Copied, LateCopied

        kind = LateCopied if config.conv_layers else Copied
    if drafter.kind == "look_ahead":
        from .look_ahead import Look

        kind = Look
    calls = [kind(model.graph(f"prefill_{t}"), config, prompt, "prompt", t, drafter, drafts, check) for t in lengths]
    calls += [kind(model.graph("decode"), config, decode, "decode", 1, drafter, drafts, check)]
    calls += [kind(model.graph("verify"), config, replace(prompt, end="logits", attention=attention), "verify", drafts + 1, drafter, drafts, check)]
    for call in calls:
        call.build()
        model.signature(call.g, call.inputs, call.outputs)
    return model.serialize()


def late_class(config):
    """A state cannot go back behind a wrong draft."""
    if config.linear_heads and config.parts:
        from .pass_drafted import LoopedDrafted

        return LoopedDrafted
    if not config.conv_layers:
        return Drafted
    if not (config.linear_heads or config.mamba_heads):
        raise ValueError("the language model has convolution-only layers whose state cannot go back behind a wrong draft")
    if config.mamba_heads or config.extra_norms or config.expert_layers:
        raise ValueError("a draft model beside layers of this kind is not known here yet")
    from .late import LateDrafted

    return LateDrafted


class Drafted(Call):
    """One signature. `kind`: prompt, decode or verify.

    Letters in the shapes besides those of decoder.py: W rows of a checking pass, B rows of the block, L layers of the draft model."""

    def __init__(self, graph, config, form, kind, tokens, drafter, drafts, check):
        super().__init__(graph, config, form, None if kind == "decode" else tokens)
        self.kind, self.drafter, self.drafts, self.check, self.taps = kind, drafter, drafts, check, {}

    def passed(self, layer, h):
        if layer in self.drafter.taps:
            self.taps[layer] = h

    def begin(self):
        h = super().begin()
        if self.form.rotation == "written":
            self.positions = self.g.reshape(self.input_pos, [1, self.t])
        return h

    def build(self):
        self.complete(self.layers(self.begin()))

    def complete(self, h):
        g = self.g
        context = self.context(g.concat([self.taps[layer] for layer in self.drafter.taps], 2) if len(self.taps) > 1 else self.taps[self.drafter.taps[0]])
        if self.kind == "prompt":
            return
        scores = self.scores(h, all_rows=True)
        if self.kind == "decode":
            self.empty_drafts()
        else:
            anchor, kept = self.judged(scores)
            self.settle(kept)
            self.result("activations", self.digits(self.block(anchor, kept, context)))
        self.result("logits", scores)

    def empty_drafts(self):
        """Decode has no drafts. The runtime still wants a computed output."""
        g, wide = self.g, width(self.drafts)
        at = g.cast(g.reshape(self.input_pos, [1, 1, 1]))
        self.result("activations", g.op(OP.MUL, [at, g.constant(np.zeros(wide), [wide])], [1, 1, wide]))

    def settle(self, kept):
        """What a model with states has to do with the number of right drafts: nothing here."""

    # The attention of a checking pass

    def attend(self, q, k, v, gate, near):
        if self.kind != "verify" or self.form.attention == "two_products" or self.check != "pairs" or self.t < 3:
            return super().attend(q, k, v, gate, near)
        g, c = self.g, self.c
        if not self.q_has_scale:
            q = self.scaled(q, self.q_scale)
        if near not in self.allowed:
            self.allowed[near] = self.two_by_two(self.allowed_slots(near))
        y = self.in_pairs(q, k, v, self.allowed[near], self.live)
        return g.reshape(self.gated(g.transpose(y, [0, 2, 1, 3]), gate), [1, self.t, c.heads * c.head_dim])

    def two_by_two(self, mask):
        """The mask [1, 1, T, C] in pieces of two rows."""
        g, (_, _, t, slots) = self.g, self.g.shapes[mask]
        return [g.slice(mask, [0, 0, at, 0], [1, 1, min(2, t - at), slots]) for at in range(0, t, 2)]

    def in_pairs(self, q, k, v, masks, live):
        g, (_, h, t, size) = self.g, self.g.shapes[q]
        return g.concat([sdpa(g, g.slice(q, [0, 0, 2 * i, 0], [1, h, min(2, t - 2 * i), size]), k, v, mask, live, causal=False) for i, mask in enumerate(masks)], 2)

    # What the draft model reads of the text

    def context(self, taps):
        """The keys and values that these tokens have in all layers of the draft model: [(K [1, J, T, D], V [1, J, T, D])]. They go into its caches; a checking pass keeps them back until
        the rows of the block are there too, because one operator writes both."""
        g, t, c = self.g, self.t, self.drafter.config
        n, j, size = c.layers, c.kv_heads, c.head_dim
        if self.drafter.lifts is not None:
            taps = g.multiply(taps, g.weight("draft.lifts", [len(self.drafter.taps) * self.c.hidden]))
        x = self.linear(taps, "draft.fc", c.hidden)
        x = rms_norm(g, x, g.weight("draft.context_norm", [c.hidden]), replace(c, norm_eps=c.norm_eps / HALF**2))
        row, half = self.linear(x, "draft.kv", 2 * n * j * size), n * j * size
        k, v = (heads_first(g, g.slice(row, [0, 0, at], [1, t, half]), size) for at in (0, half))
        k = g.multiply(rms_norm(g, k, g.constant(np.ones(size), [size]), c), g.weight("draft.kn", [1, n * j, 1, size]))  # the heads of all layers at once
        k = rope(g, k, self.positions, c)
        parts = [[g.slice(x, [0, i * j, 0, 0], [1, j, t, size]) for x in (k, v)] for i in range(n)]
        return parts if self.kind == "verify" else [self.written(i, *part, self.live) for i, part in enumerate(parts)]

    def written(self, i, k, v, live):
        """The caches of layer i of the draft model with these rows in them, from the first token of the pass on."""
        c, own = self.c, self.drafter.config
        names = [f"kv_cache_{x}_{c.layers + i}" for x in "kv"]
        caches = self.port(names[0], [1, own.kv_heads, c.cache, own.head_dim]), self.port(names[1], [1, own.kv_heads, own.head_dim, c.cache])
        made = self.write_cache(k, v, live, *caches)
        for name, x in zip(names, made):
            self.result(name, x)
        return made

    def write_cache(self, k, v, live, ks, vs):
        return cache_update(self.g, k, v, live, ks, vs, *self.starts)

    # Which drafts were right

    def whole(self, code, inputs, shape, options=None):
        """An operator on whole numbers."""
        return self.g.op(code, inputs, shape, INT32, options)

    def plus(self, a, b, shape):
        return self.whole(OP.ADD, [a, b], shape, tfl.AddOptionsT())

    def largest(self, x, axis):
        """Where the largest number of an axis stands."""
        shape = [n for i, n in enumerate(self.g.shapes[x]) if i != axis]
        return self.whole(OP.ARG_MAX, [x, self.g.integers([axis])], shape, filled(tfl.ArgMaxOptionsT(), outputType=INT32))

    def picked(self, x, at, axis):
        """The slices of x whose numbers `at` holds."""
        g = self.g
        shape = [*g.shapes[x][:axis], *g.shapes[at], *g.shapes[x][axis + 1 :]]
        return g.op(OP.GATHER, [x, at], shape, g.types[x], filled(tfl.GatherOptionsT(), axis=axis))

    def judged(self, scores):
        """(the token behind the last right draft [1], how many drafts were right [1]), with the token of the largest score taken in each row, as the runtime does without sampling."""
        g, w = self.g, self.t
        best = self.largest(scores, 2)
        kept = self.right(best)
        return g.reshape(self.picked(g.reshape(best, [1, w, 1]), kept, 1), [1]), kept

    def right(self, best):
        g, w = self.g, self.t
        wrong = g.op(OP.NOT_EQUAL, [g.slice(best, [0, 0], [1, w - 1]), g.slice(self.inputs["tokens"], [0, 1], [1, w - 1])], [1, w - 1], BOOL)
        weight = g.multiply(g.cast(wrong), g.constant(np.arange(w, 1, -1), [1, w - 1]))  # the first wrong draft weighs most
        return self.largest(g.concat([weight, g.constant([[0.5]], [1, 1])], 1), 1)  # and where none is wrong, the place behind them

    # The block

    def block(self, anchor, kept, context):
        """The next drafts [1, drafts], as numbers in the list of tokens that the draft model knows."""
        g, d, c = self.g, self.drafter, self.drafter.config
        n, b, size = c.hidden, d.rows(self.drafts), c.head_dim
        first = self.plus(g.slice(self.input_pos, [0], [1]), kept, [1])
        at = g.reshape(self.plus(first, g.integers(range(1, b + 1)), [b]), [1, b])  # the positions behind the last right draft
        views, live = self.views(b, first, kept)
        ids = g.concat([anchor, g.integers([d.mask] * (b - 1))], 0) if b > 1 else anchor
        x = g.op(OP.EMBEDDING_LOOKUP, [ids, g.weight("embed", [c.vocab, n])], [b, n])
        x = g.reshape(x, [1, b, n])
        x, state = dflash2.begin(self, x) if d.kind == "dflash2" else (self.scaled(x, d.table_scale / d.state), d.state_config)
        for i, pair in enumerate(context):
            name, view = f"d{i}.", views[d.causal[i], d.windows[i]]
            y, behind = dflash2.around(self, rms_norm(g, x, g.weight(name + "in_norm", [n]), state), name + "attention_conv")
            row = self.linear(y, name + "qkv", c.joined)
            q, k, v = qkv_norm_rope(g, row, at, c, c.q_scale, True, [g.weight(name + s, [size]) for s in ("qn", "kn")])
            q = self.scaled(q, c.q_scale)
            keys, values = self.written(i, *(g.concat([before, own], 2) for before, own in zip(pair, (k, v))), live)
            y = self.in_pairs(q, keys, values, view, live) if isinstance(view, list) else sdpa(g, q, keys, values, view, live, causal=False)
            y = g.reshape(g.transpose(y, [0, 2, 1, 3]), [1, b, c.heads * size])
            x = g.add(x, behind(self.linear(self.scaled(y, 1 / d.inner), name + "o", n)))
            y, behind = dflash2.around(self, rms_norm(g, x, g.weight(name + "post_norm", [n]), state), name + "mlp_conv")
            y = self.linear(y, name + "gu", 2 * c.ffn)
            if d.inner != 1:  # the half behind the gate, so that their product stays small too
                y = g.multiply(y, g.constant(np.repeat([1, 1 / d.inner], c.ffn), [1, 1, 2 * c.ffn]))
            y = swiglu(g, y)
            x = g.add(x, behind(self.linear(y, name + "down", n)))
        x = rms_norm(g, g.slice(x, [0, d.front, 0], [1, self.drafts, n]), g.weight("draft.last_norm", [n]), state)
        if d.kind == "dflash2":
            return dflash2.choose(self, anchor, x)
        if d.back:
            x = g.add(x, self.linear(x, "draft.back", n))
        scores = self.linear(x, "draft.head" if d.short else "head", d.short or c.vocab)
        return self.shifted(anchor, scores) if d.rank else self.largest(scores, 2)

    def views(self, b, first, kept):
        """({(causal, window): the mask of the block's rows [1, 1, B, C], or its pieces}, the range of the caches that is in use then). A row of the block sees the reply up to the last right
        draft, and the block, or the part of it in front of the row. The rows of wrong drafts between the two stay hidden."""
        g, c, d, w = self.g, self.c, self.drafter, self.t
        flags = lambda code, x, y: g.op(code, [x, y], [1, 1, b, c.cache], BOOL)
        slots = g.constant(np.arange(c.cache), [1, 1, 1, c.cache], INT32)
        at = g.reshape(self.plus(g.slice(self.input_pos, [0], [1]), g.integers([w - 1]), [1]), [1, 1, 1, 1])  # the slot of the last row of the pass
        column = lambda numbers: self.plus(at, g.constant(numbers, [1, 1, b, 1], INT32), [1, 1, b, 1])
        behind = lambda causal: column(np.arange(1, b + 1) if causal else np.full(b, b))
        own = {causal: flags(OP.LOGICAL_AND, flags(OP.GREATER, slots, column(np.zeros(b))), flags(OP.LESS_EQUAL, slots, behind(causal))) for causal in sorted(set(d.causal))}
        seen = {0: self.picked(self.mask, self.plus(kept, g.integers([0] * b), [b]), 2)}  # the row of the last right draft: the reply so far, and no more
        for far in sorted(set(d.windows) - {0}):
            oldest = g.reshape(self.plus(first, g.integers([1 - far + i for i in range(b)]), [b]), [1, 1, b, 1])
            seen[far] = flags(OP.LOGICAL_AND, seen[0], flags(OP.GREATER, slots, oldest))
        found = {(causal, far): flags(OP.LOGICAL_OR, seen[far], own[causal]) for causal, far in sorted(set(zip(d.causal, d.windows)))}
        if self.check == "pairs" and b > 2:
            found = {key: self.two_by_two(mask) for key, mask in found.items()}
        # The two products take the runtime's range directly. The draft attention also needs the count of new rows.
        live = live_range(g, self.live) if self.form.attention == "two_products" else self.live
        more = self.plus(live, g.constant([0, b, b, b, 0, 0, 0], [1, 1, 1, 7], INT32), [1, 1, 1, 7])
        return found, self.whole(OP.MINIMUM, [more, g.constant([c.cache], [1, 1, 1, 1], INT32)], [1, 1, 1, 7])

    def shifted(self, anchor, scores):
        """DSpark chooses one draft after the other: each of them shifts the scores of the next."""
        g, d = self.g, self.drafter
        known, word, words = d.short or self.c.vocab, anchor, []
        for i in range(self.drafts):
            table = g.weight("draft.w1s", [known, d.rank]) if d.short and i else g.weight("draft.w1", [self.c.vocab, d.rank])  # the token in front of the first draft can be any
            row = g.op(OP.EMBEDDING_LOOKUP, [word, table], [1, d.rank])
            shift = self.linear(g.reshape(row, [1, 1, d.rank]), "draft.w2", known)
            word = self.largest(g.add(g.slice(scores, [0, i, 0], [1, 1, known]), shift), 2)
            words.append(word)
            word = g.reshape(word, [1])
        return g.concat(words, 1) if len(words) > 1 else words[0]

    def digits(self, ids):
        """The drafts as two numbers each, the same for every row of the pass, with zeros behind them: [1, W, width]."""
        g, d, used, wide = self.g, self.drafter, self.drafts, width(self.drafts)
        if d.short:  # from the short list to the tokens
            x = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(ids, [used]), g.weight("draft.names", [d.short, 4])], [used, 4])
            row = g.add(g.multiply(g.slice(x, [0, 0], [used, 2]), g.number(SMALL)), g.slice(x, [0, 2], [used, 2]))
        else:
            digit = g.constant([DIGIT], [1, 1] if self.c.parts else [], INT32)
            high = self.whole(OP.DIV, [ids, digit], [1, used], tfl.DivOptionsT())
            low = g.subtract(ids, g.multiply(high, digit))
            row = g.concat([g.reshape(g.cast(x), [1, used, 1]) for x in (high, low)], 2)
        row = g.reshape(row, [1, 1, 2 * used])
        if wide > 2 * used:
            row = g.concat([row, g.constant(np.zeros(wide - 2 * used), [1, 1, wide - 2 * used])], 2)
        return g.concat([row] * self.t, 1)

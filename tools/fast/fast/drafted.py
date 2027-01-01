"""Writes the graphs of a language model with a draft model inside, for the released runtime as it is.

    write_drafted(config, form, lengths, drafter, drafts, check) -> bytes

The runtime knows such files by the signature `verify` and by a small model of the kind `tf_lite_mtp_drafter` (hand_out.py). It switches the drafts on where an application asks for
them, and uses `decode` where nobody does. One pass of `verify` reads W = drafts + 1 tokens: the last one of the reply so far, and the drafts of the pass before. The runtime compares the
scores of the pass with the drafts and keeps them up to the first wrong one. This graph does the same by itself. So in the same pass it knows the token behind the last right draft, and lets
the draft model write the next drafts behind that one. They leave the graph in the output `activations`, two numbers for each (token // 512, token % 512). The runtime does not look into
that output: it hands it to the small model, which gives the drafts out one by one.

What the draft model needs of the text are keys and values that come from the results of some layers of the language model. So every graph of the file writes them, a prompt too, into caches
of their own behind those of the language model. These caches have room for the block even after the last verifier row. The next pass writes over the block.
"""
from dataclasses import replace

import numpy as np

from . import dflash2, draft_rotation, places, sinks, spark_draft, whole_groups
from .decoder import Call, known
from .draft_caches import scratch
from .drafter_weights import DIGIT, HALF, SMALL
from .errors import Refused
from .graph import BOOL, INT32, OP, Model, filled, tfl
from .operators import cache_update, cut, heads_first, mask_heads, qkv_norm_rope, rms_norm, rope, sdpa, swiglu, turn
from .parts import forms_of
from .precision import LARGEST
from .rotation import OF_DRAFTS

CHECKS = "one_operator", "pairs", "rows"
MOST = 6


def short_experts(c):
    return bool(c.expert_layers and c.conv_layers and not (c.linear_heads or c.mamba_heads))


def maximum(c, drafter):
    if drafter.kind in ("copy", "eagle3"):
        return drafter.most
    if getattr(c, "inkling", False):
        return min(drafter.most, 7)
    if drafter.spark:
        return min(drafter.most, spark_draft.MAX_PROPOSALS)
    if short_experts(c) and drafter.kind == "look_ahead":
        from .draft_settings import LFM_DRAFT
        raise Refused(LFM_DRAFT)
    return min(drafter.most, 8 if short_experts(c) else MOST)


def check_inputs(experts, vectors):
    if experts and vectors:
        raise Refused("Drafts for expert layers require token prompts. Use the base file for pictures or sound, or build a text-only file with model first.")


def width(drafts, config=None):
    """The runtime copies as many activations as there are numbers in a token vector."""
    if config and config.prefill_input == "embeddings":
        return places.width(config)
    return 1 << (2 * drafts - 1).bit_length()


def last_cache(c):
    """The last layer that keeps anything. A prompt that needs no scores ends there."""
    return max((i for i, block in enumerate(c.blocks) if block in "M*"), default=c.layers - 1) if c.blocks else c.layers - 1


def use_rows(c, t):
    """Metal can take three or more rows for a prompt. A mask per head keeps it on the two products."""
    return t > 2 and c.head_dim <= 128 and c.heads > 1


def write_drafted(config, form, lengths, drafter, drafts, check="one_operator", *, low_scores=False, experts=None):
    """`check` chooses the attention of verify. one_operator keeps the prompt form, pairs takes two rows at a time,
    rows puts the heads that share a key head one behind the other where a mask can keep Metal from counting them as tokens."""
    check_inputs(config.expert_layers, config.prefill_input == "embeddings")
    limit = maximum(config, drafter)
    if not 1 <= drafts <= limit:
        raise ValueError(f"this draft model writes 1 to {limit} drafts in a pass, and {drafts} were asked for")
    if check not in CHECKS:
        raise ValueError(f"check: {check!r} is not one of {', '.join(CHECKS)}")
    if config.kv_scales:
        raise ValueError("A draft model cannot use an 8-bit key/value cache.")
    if getattr(config, "inkling", False):
        from .inkling_drafted import Draft, write
        if not isinstance(drafter, Draft) or low_scores or experts:
            raise Refused("Use the Inkling DFlash 2 draft model with the original target projections.")
        return write(config, lengths, drafter, drafts, check)
    prompt, decode = forms_of(form)
    if experts:
        part = next(iter(experts.parts["decode"].values()))
        router = "with_gate" if part.with_gate else "apart"
        prompt, decode = replace(prompt, router=router), replace(decode, router=router)
    known(config, lengths, decode)
    if "written" in (prompt.cache, decode.cache):
        raise ValueError("a draft model needs the operator for the cache")
    if config.decode_input == "embeddings":
        raise ValueError("a draft model needs graphs that look their tokens up themselves")
    if config.prefill_input == "embeddings":
        prompt = replace(prompt, input="embeddings")
    # The last layer can have low scores that a prompt ending at its cache never computed.
    attention = "two_products" if low_scores else prompt.attention
    if drafter.taps and max(drafter.taps) >= last_cache(config):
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
    if drafter.kind == "eagle3":
        from .eagle import Recurrent

        kind = Recurrent
    calls = [kind(model.graph(f"prefill_{t}"), config, prompt, "prompt", t, drafter, drafts, check) for t in lengths]
    calls += [kind(model.graph("decode"), config, decode, "decode", 1, drafter, drafts, check)]
    verify = replace(prompt, end="logits", attention=attention, input="tokens")
    if config.places:
        verify = replace(verify, rotation="fused")
    calls += [kind(model.graph("verify"), config, verify, "verify", drafts + 1, drafter, drafts, check)]
    for call in calls:
        call.experts, call.banks = None, experts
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
    if config.linear_heads and config.extra_norms:
        raise ValueError("a draft model beside layers of this kind is not known here yet")
    from .late import LateDrafted

    return LateDrafted


class Drafted(Call):
    """One signature. `kind`: prompt, decode or verify.

    Letters in the shapes besides those of decoder.py: W rows of a checking pass, B rows of the block, L layers of the draft model."""

    def __init__(self, graph, config, form, kind, tokens, drafter, drafts, check):
        super().__init__(graph, config, form, None if kind == "decode" else tokens)
        self.kind, self.drafter, self.drafts, self.check, self.taps = kind, drafter, drafts, check, {}
        self.waves_at = {}
        self.padded_cache = kind == "prompt" and (config.prefill_input == "embeddings" or bool(config.conv_layers and not config.linear_heads))

    def layers(self, h):
        result = super().layers(h)
        if self.form.products == "fp16":
            from .half_products import insert_casts
            insert_casts(self.g, self.c)
        return result

    def routed(self, layer, x, name):
        if self.banks:
            from .draft_experts import routed
            return routed(self, layer, x)
        return super().routed(layer, x, name)

    def passed(self, layer, h):
        if layer in self.drafter.taps:
            self.taps[layer] = h

    def begin(self):
        h = super().begin()
        if not self.c.places and not hasattr(self, "positions"):  # the language model turns nothing, or by the written form
            self.positions = self.g.reshape(self.input_pos, [1, self.t])
        return h

    def build(self):
        self.complete(self.layers(self.begin()))

    def complete(self, h):
        g, d = self.g, self.drafter
        taps = [self.taps[layer] for layer in d.taps]
        if d.spark:
            taps = [rms_norm(g, x, g.weight(f"draft.fc_norm.{i}", [d.config.hidden]), d.config) for i, x in enumerate(taps)]
        context = self.context(g.concat(taps, 2) if len(taps) > 1 else taps[0])
        if self.kind == "prompt":
            return
        scores = self.scores(h, all_rows=True)
        if self.kind == "decode":
            self.empty_drafts()
        else:
            anchor, kept = self.judged(scores)
            self.settle(kept)
            self.result("activations", self.digits(self.block(anchor, kept, context)))
        self.result("logits", whole_groups.fill(g, scores))

    def empty_drafts(self):
        """Decode has no drafts. The runtime still wants a computed output."""
        g, wide = self.g, width(self.drafts, self.c)
        if self.c.cache <= LARGEST or getattr(self.c, "inkling", False):
            # Inkling commits at most nine rows even when the position exceeds FP16.
            rows = self.commit if getattr(self.c, "inkling", False) else self.input_pos
            at = g.cast(g.reshape(rows, [1, 1, 1]))
            self.result("activations", g.op(OP.MUL, [at, g.constant(np.zeros(wide), [wide])], [1, 1, wide]))
            return
        # A late position can become infinity in half precision. Make the zero in INT32.
        at = g.reshape(self.input_pos, [1, 1, 1])
        zeros = g.constant(np.zeros(wide), [1, 1, wide], INT32)
        self.result("activations", g.cast(self.whole(OP.MUL, [at, zeros], [1, 1, wide])))

    def settle(self, kept):
        """What a model with states has to do with the number of right drafts: nothing here."""

    # The attention of a checking pass

    def attend(self, q, k, v, gate, near):
        if self.kind != "verify" or self.form.attention == "two_products" or self.check == "one_operator" or self.t < 3:
            return super().attend(q, k, v, gate, near)
        g, c = self.g, self.c
        if not self.q_has_scale:
            q = self.scaled(q, self.q_scale)
        key = near, c.heads, c.kv_heads
        if key not in self.allowed:
            self.allowed[key] = self.check_mask(self.allowed_slots(near), c)
        y = self.checked(q, k, v, self.allowed[key], self.live)
        return g.reshape(self.gated(g.transpose(y, [0, 2, 1, 3]), gate), [1, self.t, c.heads * c.head_dim])

    def check_mask(self, mask, c):
        """Once per window. With only one key head keep the query heads apart so the mask still has more than one head."""
        g, (_, heads, t, slots) = self.g, self.g.shapes[mask]
        if self.check == "one_operator" or t < 3 or heads != 1:
            return mask
        if self.check == "rows" and use_rows(c, t):
            j = c.kv_heads if c.kv_heads > 1 else c.heads
            return mask_heads(g, mask, j, c.heads // j)
        return [g.slice(mask, [0, 0, at, 0], [1, 1, min(2, t - at), slots]) for at in range(0, t, 2)]

    def checked(self, q, k, v, masks, live):
        """Keep the live slots and the explicit mask. With is_causal a GPU can discard even a mask with a window."""
        g, (_, h, t, size) = self.g, self.g.shapes[q]
        if not isinstance(masks, list):
            _, heads, rows, _ = g.shapes[masks]
            if rows == t:
                return sdpa(g, q, k, v, masks, live, causal=False)
            if heads < 2 or heads != g.shapes[k][1] or heads * rows != h * t:
                raise ValueError("the rows of the query need a mask for each of two or more key heads")
            folded = g.reshape(q, [1, heads, rows, size])
            return g.reshape(sdpa(g, folded, k, v, masks, live, causal=False), g.shapes[q])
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
        row, half = self.linear(x, "draft.kv", 2 * n * j * size, c.qkv_bias), n * j * size
        k, v = (heads_first(g, g.slice(row, [0, 0, at], [1, t, half]), size) for at in (0, half))
        if not self.drafter.spark:
            k = g.multiply(rms_norm(g, k, g.constant(np.ones(size), [size]), c), g.weight("draft.kn", [1, n * j, 1, size]))  # the heads of all layers at once
        # The block drafter counts rows in its own sequence.
        at = g.reshape(self.input_pos, [1, t]) if self.c.places else self.positions
        k = self.draft_turn(k, at) if c.frequencies else rope(g, k, at, c)
        parts = [[g.slice(x, [0, i * j, 0, 0], [1, j, t, size]) for x in (k, v)] for i in range(n)]
        return parts if self.kind == "verify" else [self.written(i, *part, self.live) for i, part in enumerate(parts)]

    def draft_turn(self, x, at):
        """YaRN and llama3 need explicit angles. A fused rotary kernel only knows a base."""
        c = self.drafter.config
        if draft_rotation.tabled(c):
            return turn(self.g, x, at, c, self.draft_waves(at))
        return self.scaled(turn(self.g, x, at, c), c.rope_gain)

    def draft_waves(self, at):
        """Cosine and sine [1, T, D / 2] out of one table, once for all that turns by the same positions."""
        g, size = self.g, self.drafter.config.head_dim
        if at not in self.waves_at:
            t = g.shapes[at][1]
            rows = draft_rotation.table(self.drafter.config, self.drafter.rows(self.drafts))
            found = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(g.add(at, g.integers([1])), [t]), g.constant(rows, rows.shape, name=OF_DRAFTS)], [t, size])
            found = g.reshape(found, [1, t, size])
            self.waves_at[at] = tuple(g.slice(found, [0, 0, i], [1, t, size // 2]) for i in (0, size // 2))
        return self.waves_at[at]

    def written(self, i, k, v, live):
        """The caches of layer i of the draft model with these rows in them, from the first token of the pass on."""
        c, own = self.c, self.drafter.config
        slots = c.cache + scratch(self.drafter.rows(self.drafts))
        names = [f"kv_cache_{x}_{c.draft_start + i}" for x in "kv"]
        caches = self.port(names[0], [1, own.kv_heads, slots, own.head_dim]), self.port(names[1], [1, own.kv_heads, own.head_dim, slots])
        made = self.write_cache(k, v, live, *caches)
        for name, x in zip(names, made):
            self.result(name, x)
        return made

    def write_cache(self, k, v, live, ks, vs):
        if not hasattr(self, "starts"):  # a language model without attention
            self.starts = self.first_places(False)
        return cache_update(self.g, k, v, live, ks, vs, *self.starts, padded=self.padded_cache)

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
        start = g.slice(self.input_pos, [0], [1])
        first = self.plus(start, kept, [1])
        at = g.reshape(self.plus(first, g.integers(range(1, b + 1)), [b]), [1, b])  # the positions behind the last right draft
        views, live = self.views(b, start, first)
        ids = g.concat([anchor, g.integers([d.mask] * (b - 1))], 0) if b > 1 and not d.own_mask else anchor
        x = g.op(OP.EMBEDDING_LOOKUP, [ids, g.weight("draft.embed", [c.vocab, n])], [b, n]) if d.spark else self.token_rows(ids, 1 if d.own_mask else b)
        if d.own_mask and b > 1:
            x = g.concat([x, *[g.weight("draft.mask", [1, n])] * (b - 1)], 0)
        x = g.reshape(x, [1, b, n])
        x, state = dflash2.begin(self, x) if d.kind == "dflash2" else (self.scaled(x, d.table_scale / d.state), d.state_config)
        for i, pair in enumerate(context):
            name, view = f"d{i}.", views[d.causal[i], d.windows[i]]
            y, behind = dflash2.around(self, rms_norm(g, x, g.weight(name + "in_norm", [n]), state), name + "attention_conv")
            row = self.linear(y, name + "qkv", c.joined, c.qkv_bias)
            if d.spark:
                # The actual projected lengths of Q and K matter. Neither
                # the context keys nor these block heads have a head norm.
                q, k, v = (heads_first(g, part, size) for part in cut(g, row, c))
                q, k = rope(g, q, at, c), rope(g, k, at, c)
                gate = g.each(OP.LOGISTIC, self.linear(y, name + "head_gate", c.heads))
            else:
                q, k, v = qkv_norm_rope(g, row, at, c, c.q_scale, not c.frequencies, [g.weight(name + s, [size]) for s in ("qn", "kn")])
            if c.frequencies:
                q, k = self.draft_turn(q, at), self.draft_turn(k, at)
            q = self.scaled(q, c.q_scale)
            keys, values = self.written(i, *(g.concat([before, own], 2) for before, own in zip(pair, (k, v))), live)
            if c.sinks:
                if not i:  # no constant depends on the number of rows
                    rows = g.reshape(at, [1, 1, b, 1])  # a late position can become infinity in half precision, and infinity times zero is no number
                    if self.c.cache <= LARGEST:
                        zeros = g.multiply(g.cast(rows), g.number(0))
                    else:
                        zeros = g.cast(self.whole(OP.MUL, [rows, g.constant(np.zeros(1), [1, 1, 1, 1], INT32)], [1, 1, b, 1]))
                y = sinks.block(g, q, keys, values, view, live, zeros, g.weight(name + "sinks", [1, c.heads, 1, 1]))
            else:
                y = self.checked(q, keys, values, view, live)
            y = g.transpose(y, [0, 2, 1, 3])
            if d.spark:
                y = g.multiply(y, g.reshape(gate, [1, b, c.heads, 1]))
            y = g.reshape(y, [1, b, c.heads * size])
            x = g.add(x, behind(self.linear(self.scaled(y, 1 / d.inner), name + "o", n, c.qkv_bias)))
            y, behind = dflash2.around(self, rms_norm(g, x, g.weight(name + "post_norm", [n]), state), name + "mlp_conv")
            y = self.linear(y, name + "gu", 2 * c.ffn)
            if d.inner != 1:  # the half behind the gate, so that their product stays small too
                y = g.multiply(y, g.constant(np.repeat([1, 1 / d.inner], c.ffn), [1, 1, 2 * c.ffn]))
            y = swiglu(g, y, gelu=True) if d.spark else swiglu(g, y)
            x = g.add(x, behind(self.linear(y, name + "down", n)))
        x = rms_norm(g, g.slice(x, [0, d.front, 0], [1, self.drafts, n]), g.weight("draft.last_norm", [n]), state)
        if d.kind == "dflash2":
            return dflash2.choose(self, anchor, x)
        if d.back:
            x = g.add(x, self.linear(x, "draft.back", n))
        scores = self.linear(x, "draft.head" if d.own_head else "head", d.short or c.vocab)
        return self.shifted(anchor, scores) if d.rank else self.largest(scores, 2)

    def views(self, b, start, first):
        """({(causal, window): the mask of the block's rows [1, 1, B, C], or its pieces}, the range of the caches that is in use then). A row of the block sees the reply up to the last right
        draft, and the block, or the part of it in front of the row. The rows of wrong drafts between the two stay hidden."""
        g, d, w = self.g, self.drafter, self.t
        length = self.c.cache + scratch(b)
        flags = lambda code, x, y: g.op(code, [x, y], [1, 1, b, length], BOOL)
        slots = g.constant(np.arange(length), [1, 1, 1, length], INT32)
        at = g.reshape(self.plus(start, g.integers([w - 1]), [1]), [1, 1, 1, 1])  # the slot of the last row of the pass
        column = lambda numbers: self.plus(at, g.constant(numbers, [1, 1, b, 1], INT32), [1, 1, b, 1])
        behind = lambda causal: column(np.arange(1, b + 1) if causal else np.full(b, b))
        own = {causal: flags(OP.LOGICAL_AND, flags(OP.GREATER, slots, column(np.zeros(b))), flags(OP.LESS_EQUAL, slots, behind(causal))) for causal in sorted(set(d.causal))}
        # The verifier has a causal mask. Build its accepted prefix once across the wider cache.
        seen = {0: g.op(OP.LESS_EQUAL, [slots, g.reshape(first, [1, 1, 1, 1])], [1, 1, 1, length], BOOL)}
        for far in sorted(set(d.windows) - {0}):
            # first is the last context slot. Spark keeps exactly far
            # context rows for every query, plus the entire separate block.
            offsets = [-far] * b if d.spark else [1 - far + i for i in range(b)]
            oldest = g.reshape(self.plus(first, g.integers(offsets), [b]), [1, 1, b, 1])
            seen[far] = flags(OP.LOGICAL_AND, seen[0], flags(OP.GREATER, slots, oldest))
        found = {(causal, far): flags(OP.LOGICAL_OR, seen[far], own[causal]) for causal, far in sorted(set(zip(d.causal, d.windows)))}
        found = found if d.config.sinks else {key: self.check_mask(mask, d.config) for key, mask in found.items()}
        # The runtime gives zero in the count field. Most target graphs have
        # already filled it. Dory and the two products use the runtime input directly.
        count = w + b if self.live == self.inputs["param_tensor"] else b
        more = g.constant([0, b, b, count, 0, 0, 0], [1, 1, 1, 7], INT32)
        return found, self.plus(self.live, more, [1, 1, 1, 7])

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
        g, d, used, wide = self.g, self.drafter, self.drafts, width(self.drafts, self.c)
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
        return row if self.t == 1 else g.concat([row] * self.t, 1)

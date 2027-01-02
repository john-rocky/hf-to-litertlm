"""Compare draft graphs in full precision with plain token-by-token replies.

Exercise partial prompts, single tokens, overlapping passes and the end of the cache.
Compare target scores and committed states with a fresh reading. Compare draft
cache prefixes and proposals through the final legal verifier start.
"""
from copy import copy
from dataclasses import replace

import numpy as np

from . import attributes, draft_lengths, draft_rotation, progress, prove_dflash2, prove_states, prove_verify, prove_windows, sinks
from .container import Source
from .draft_caches import scratch
from .draft_lengths import Model, shortened, sizes_beside
from .drafted import MOST, width
from .drafter_weights import DIGIT, HALF, SMALL, multipliers
from .errors import Differs, Refused
from .lengths import SHORT, Unsure, len_of, prompt_sizes, proof_sizes, settled, short_cache
from .mamba_step import small_steps
from .pass_proof import prompt_ids
from .prove import LIMIT, PASSING, difference
from .prove_new import as_the_graph_holds_it, stand_in_by_name
from .prove_states import Memory, Pairs, look_shapes
from .reference import ACTIVATIONS, before_a_text, decoder, norm, rotations, turn
from .simulate import run
from .tables import with_tables

FIRST, SECOND = 11, 5  # tokens of the two prompts
FAR = 300  # so many slots are filled by the plain decoder, one token after the other, to see the end of the cache
STATES = 3e-6  # the step kernel divides by sqrt(128), the plain decoder uses the stored 32-bit factor
PASSES = 100 * LIMIT  # a reply is many passes long, and each reads what the ones before have rounded
LET_THROUGH = 10 * PASSING  # the same for such norms: 42 layers came to 1.1e-7, and one gain that is off by the smallest step of 16 bits to 6e-4


def tolerance(c):
    return STATES if c.linear_heads else LET_THROUGH if c.passing_norm else PASSES


def stand_ins(weights, drafter):
    """`weights`, the stand-ins for the language model, with those for the draft model beside them."""
    d, c, found = drafter, drafter.config, copy(weights)
    if d.kind == "copy":
        return found
    found.low = found.low | multipliers(d)
    if d.kind == "look_ahead":
        found.shapes, found.made = weights.shapes | look_shapes(c), dict(weights.made)
        if c.mixture:
            from . import look_experts
            look_experts.stand_ins(found, c)
        return found
    n, keys = c.hidden, c.kv_heads * c.head_dim
    mine = {f"d{name}": shape if len(shape) == 2 else (1, *shape) for name, shape in d.shapes().items() if name.partition(".")[0].isdigit() and len(shape) <= 2}
    mine |= {"draft.fc": (n, len(d.taps) * n), "draft.context_norm": (1, n), "draft.kv": (2 * c.layers * keys, n), "draft.kn": (1, c.layers * keys), "draft.last_norm": (1, n), "draft.back": (n, n)}
    if d.spark:
        del mine["draft.kn"]
        mine["draft.embed"] = (c.vocab, n)
        mine.update({f"draft.fc_norm.{i}": (1, n) for i in range(len(d.taps))})
    if d.kind == "eagle3":
        if d.has_table:
            mine["draft.embed"] = c.vocab, n
        if d.back:
            mine["draft.unturn"] = n, n
    if d.own_mask:
        mine["draft.mask"] = 1, n
    if d.lifts is not None:
        mine["draft.lifts"] = 1, len(d.taps) * n
    if c.qkv_bias:
        mine["draft.kv_bias"] = 1, 2 * c.layers * keys
    if d.rank:
        mine |= {"draft.w1": (c.vocab, d.rank), "draft.w2": (d.short or c.vocab, d.rank), "draft.w1s": (d.short, d.rank)}
    if d.own_head:
        mine["draft.head"] = d.short or c.vocab, n
    found.shapes, found.made = weights.shapes | mine, dict(weights.made)
    if d.short:  # some tokens of the language model, in their order
        found.ids = np.sort(np.random.default_rng(0).choice(c.vocab, d.short, replace=False))
        digits = np.stack([found.ids // DIGIT, found.ids % DIGIT], 1)
        found.made["draft.names"] = np.concatenate([digits // SMALL, digits % SMALL], 1).astype("f8")
    if d.kind == "dflash2":
        prove_dflash2.stand_ins(found, d)
    return found


def turns_of(c, positions):
    return draft_rotation.waves(c, positions) if c.frequencies else rotations(c, None, positions)[1]


class Plainly:
    """The draft model on [tokens, numbers]. It has no cache, and reads what the layers of the language model made of the whole text again."""

    def __init__(self, drafter, drafts, weights, see=lambda name, x: x):
        self.see = see
        self.d, self.c, self.count, self.weights = drafter, drafter.config, drafts, weights
        self.epsilon = float(np.float32(self.c.norm_eps))

    def times(self, name, x):
        # Undo the storage factors here. The proof compares against published units
        # even when the graph carries a much smaller residual.
        y = self.weights(name).times(x)
        layer, _, role = name.partition(".")
        if layer.startswith("d") and layer[1:].isdigit():
            y = y * (self.d.state // self.d.inner) if role in ("o", "down") else y / self.d.norms
            if self.c.qkv_bias and role in ("q", "k", "v", "o"):
                y = y + self.weights(name + "_bias") * (self.d.state if role == "o" else 1)
        if self.c.qkv_bias and name == "draft.kv":
            y = y + self.weights("draft.kv_bias")
        return self.see(name, y)

    def norm(self, x, name):
        gain = self.weights(name)
        if name.endswith((".in_norm", ".post_norm")):
            gain = gain * self.d.norms
        return self.see(name, norm(x, gain, self.epsilon))

    def heads(self, x):
        return x.reshape(len(x), -1, self.c.head_dim).swapaxes(0, 1)

    def context(self, taps):
        if self.d.spark:
            parts = np.split(taps, len(self.d.taps), axis=-1)
            taps = np.concatenate([self.norm(x, f"draft.fc_norm.{i}") for i, x in enumerate(parts)], axis=-1)
        if self.d.lifts is not None:
            taps = self.see("draft.lifted", taps * self.weights("draft.lifts"))
        y = norm(self.times("draft.fc", taps), self.weights("draft.context_norm"), float(np.float32(self.c.norm_eps / HALF**2)))
        return self.times("draft.kv", self.see("draft.context_norm", y))

    def __call__(self, taps, token):
        return self.block(self.context(taps), token)

    def block(self, context, token, ends=None):
        """Scores and words for the text up to the token just chosen by the language model. With `ends`, for several texts at once: each is the
        start of the same context, and has its own token, its own attention and its own rows in each product."""
        d, c, rows = self.d, self.c, prove_windows.block_rows(self.d, self.count)
        text = np.split(context, 2 * c.layers, axis=1)
        own = np.arange(rows)
        ids = np.full((*np.shape(token), rows), d.mask, dtype=int)
        ids[..., 0] = token
        x = self.weights("draft.embed" if d.spark else "embed").take(ids)
        if d.own_mask:
            x = np.concatenate([x[..., :1, :], np.broadcast_to(self.weights("draft.mask"), x[..., 1:, :].shape)], -2)
        self.see("embedding", x)
        if getattr(d, "embed_eps", 0):
            x = norm(x, self.weights("embed_norm"), float(np.float32(d.embed_eps)))
        x = x * float(np.float32(d.table_scale))
        if d.kind == "dflash2" and d.back:
            x = self.times("draft.unturn", x)
        self.see("start", x)

        def attend(i, t, q, k, v, head_gate=None):
            block = np.arange(t, t + rows)
            q, k, v = map(self.heads, (q, k, v))
            before = self.heads(text[i][:t])
            if not d.spark:
                q, k = self.norm(q, f"d{i}.qn"), self.norm(k, f"d{i}.kn")
                unit = self.see("draft.key_norm", norm(before, 1, self.epsilon))
                before = unit * self.weights("draft.kn").reshape(c.layers, c.kv_heads, 1, c.head_dim)[i]
            self.see("draft.keys", before)
            k, v = np.concatenate([before, k], 1), np.concatenate([self.heads(text[c.layers + i][:t]), v], 1)

            def rotated(y, at):
                return turn(y, *(w.astype(y.dtype) for w in turns_of(c, at)))

            q = self.see(f"d{i}.query", rotated(q, block))
            k = self.see(f"d{i}.keys", rotated(k, np.arange(t + rows)))
            if d.spark:
                near = np.broadcast_to(np.arange(t) >= t - d.windows[i], (rows, t))
            else:
                near = np.arange(t) > block[:, None] - (d.windows[i] or t + rows + 1)
            seen = np.concatenate([near, own <= own[:, None] if d.causal[i] else np.ones((rows, rows), bool)], 1)
            k, v = (np.repeat(z, c.heads // c.kv_heads, axis=0) for z in (k, v))
            query = self.see(f"d{i}.scaled_query", q * float(np.float32(c.q_scale)))
            scores = np.where(seen, query @ k.swapaxes(1, 2), -np.inf)
            if c.sinks:
                y = sinks.probabilities(scores, self.weights(f"d{i}.sinks").reshape(-1, 1, 1)) @ v
            else:
                scores = np.exp(scores - scores.max(-1, keepdims=True))
                y = scores / scores.sum(-1, keepdims=True) @ v
            self.see(f"d{i}.attention", y)
            if d.spark:
                factor = self.see(f"d{i}.sigmoid", 1 / (1 + np.exp(-head_gate)))
                y = self.see(f"d{i}.gated", y * factor.T[:, :, None])
            return y.swapaxes(0, 1).reshape(rows, -1)

        for i in range(c.layers):
            self.see(f"d{i}.input", x)
            y, behind = prove_dflash2.around(self, self.norm(x, f"d{i}.in_norm"), f"d{i}.attention_conv")
            parts = [self.times(f"d{i}.{name}", y) for name in ("q", "k", "v", *(("head_gate",) if d.spark else ()))]
            if ends is None:
                y = attend(i, len(context), *parts)
            else:
                y = np.stack([attend(i, *args) for args in zip(ends, *parts, strict=True)])
            del parts
            x = x + behind(self.times(f"d{i}.o", y))
            self.see(f"d{i}.middle", x)
            y, behind = prove_dflash2.around(self, self.norm(x, f"d{i}.post_norm"), f"d{i}.mlp_conv")
            gate = self.times(f"d{i}.gate", y)
            activated = ACTIVATIONS["gelu_tanh"](gate) if d.spark else gate / (1 + np.exp(-gate))
            product = activated * self.times(f"d{i}.up", y)
            x = x + behind(self.times(f"d{i}.down", self.see(f"d{i}.product", product)))
            self.see(f"d{i}.output", x)
            del gate, product, behind
        x = self.norm(x[..., d.front:d.front + self.count, :], "draft.last_norm")
        if d.kind == "dflash2":
            return prove_dflash2.choose(self, x, token)
        x = x + self.times("draft.back", x) if d.back else x
        self.see("head input", x)
        scores = self.times("draft.head" if d.own_head else "head", x)
        if ends is not None:
            return scores, np.stack([self.chosen(s, t) for s, t in zip(scores, token, strict=True)])
        return scores, self.chosen(scores, token)

    def chosen(self, scores, token):
        """DSpark lets each draft shift the scores of the next one."""
        words, table = [], "draft.w1"
        for row in scores:
            if self.d.rank:
                before = self.see(table, self.weights(table).take(np.array([token])))
                row = self.see("shifted", row + self.times("draft.w2", before)[0])
                table = "draft.w1s" if self.d.short else table  # behind the first draft the token in front stands in the short list
            token = int(row.argmax())
            words.append(token)
        return np.array(words)


class Reply:
    """What the plain decoder makes of a text: for every token its scores, and what some layers hand on. The caches hold the keys and values of all tokens."""

    def __init__(self, config, weights, wanted, slots, by_series=False):
        c = self.c = config
        self.by_series = by_series
        self.weights, self.wanted, self.slots, self.taps, self.scores = weights, wanted, slots, [], []
        self.keys = {i: np.zeros((c.kv_heads, slots, c.head_dim)) for i in range(c.layers) if (c.blocks[i] == "*" if c.blocks else i not in c.conv_layers or c.parallel_attention) and (not c.parts or i in c.unrotated)}
        self.values = {i: np.zeros((c.kv_heads, slots, c.head_dim)) for i in self.keys}
        self.history = {i: prove_states.initial(c, before_a_text(c)(i)) for i in c.conv_layers}

    def read(self, token, pictures=None):
        at, found = np.array([len(self.scores)]), {}
        # For a causal reply only the written prefix exists. In particular,
        # the reference for the first eleven tokens is independent of how
        # much unused space each prompt graph has behind that prefix.
        live = len(self.scores) + 1 if self.c.conv_layers else self.slots
        allowed = np.arange(live) <= at[:, None]
        index = len(self.scores)
        h = pictures.vectors(index, [token]) if pictures else self.weights("embed").take(np.array([token]))
        waves = pictures.waves(index, index + 1) if self.c.places else None
        between = {i: rows.get(index, 0.) for i, rows in pictures.extra.items()} if pictures else None
        steps = decoder(self.c, self.weights, h, at, at, allowed, lambda i, q: self.keys[i][:, :live],
                        lambda i: self.values[i][:, :live], given=waves, between=between, history=self.history.get, behind=found.__setitem__, in_32_bits=bool(self.c.parts), small_steps=self.by_series)
        for i, made in enumerate(steps):
            if i in self.history:
                self.history[i] = prove_states.after(self.c, made, 1)
        self.scores.append(made[0])
        if self.wanted:
            self.taps.append(np.concatenate([found[i][0] for i in self.wanted]))

    def prefix(self):
        """A snapshot for the next prompt. read replaces history entries and writes new KV rows."""
        saved = copy(self)
        saved.scores, saved.taps, saved.history = self.scores.copy(), self.taps.copy(), self.history.copy()
        saved.keys, saved.values = ({i: x[:, :FIRST].copy() for i, x in cache.items()} for cache in (self.keys, self.values))
        return saved

    def resume(self, saved):
        self.scores, self.taps, self.history = saved.scores.copy(), saved.taps.copy(), saved.history.copy()
        for i in self.keys:
            self.keys[i][:, :FIRST] = saved.keys[i]
            self.values[i][:, :FIRST] = saved.values[i]


class Passes:
    """The new graphs, called one after the other on the same caches."""

    def __init__(self, model, prompt, config, drafter, drafts, weights, prefixes=None):
        self.model, self.prompt, self.c, self.d, self.drafts, self.weights = model, prompt, config, drafter, drafts, weights
        self.prefill = model
        self.stand_in, self.w, self.worst = stand_in_by_name(weights), drafts + 1, 0.0
        self.plainly = None if drafter.kind in ("look_ahead", "copy", "eagle3") else Plainly(drafter, drafts, weights)
        self.random = np.random.default_rng(5)
        self.prefixes = prefixes
        self.by_series = small_steps(config, model.signature("decode").graph)
        self.caches = {}
        for name, t in model.signature("decode").inputs.items():
            if name.startswith("kv_cache_"):
                shape = list(t.shape)
                if name.startswith(("kv_cache_k_", "kv_cache_v_")):
                    # Signature normalizes the slot axis. Leave state and queue widths alone.
                    axis = 2 if name.startswith("kv_cache_k_") else 3
                    if shape[axis] in model.unsure:
                        shape[axis] = model.unsure[shape[axis]]
                self.caches[name] = np.zeros(shape)
        # Leave room for the second prompt, a full verifier block and a plain step after two accepted tokens.
        if config.parts or config.prefill_input == "embeddings":
            self.second = FIRST + 6 + self.w * (self.w + 1) // 2
        else:
            self.second = min(FIRST + 3 * self.w + 9, config.cache - SECOND - max(self.w, 3))
        self.compared = False
        self.last = config.cache if config.cache <= FAR else 0
        self.write()

    def write(self):
        """The reply that all passes are compared with, with a second prompt in it."""
        self.draw = lambda n: (prompt_ids(self.random, self.c.vocab, n) if self.c.parts else self.random.integers(0, self.c.vocab, n)).tolist()
        self.reply, self.tokens = Reply(self.c, self.weights, self.d.taps, self.c.cache, self.by_series), self.draw(FIRST)
        self.memory = Memory(self.caches, alone=bool(self.c.parts or self.c.mamba_heads))
        self.pending = None
        self.short_conv = bool(self.c.conv_layers and not prove_states.matrices(self.c))
        self.counted = bool(self.c.conv_layers and not self.c.linear_heads)
        self.pairs = Pairs(self) if self.d.kind == "look_ahead" else None
        if self.d.kind == "eagle3":
            from .plain_eagle import Pairs as EaglePairs
            self.pairs = EaglePairs(self)
        self.states = {}
        self.pictures = prove_states.Pictures(self, (1, 6)) if self.c.prefill_input == "embeddings" else None

    def advance(self, end):
        """Keep only the states a cut can still reach."""
        if self.prefixes is not None and not self.reply.scores and end == FIRST:
            key = tuple(self.tokens)
            if key in self.prefixes:
                self.reply.resume(self.prefixes[key])
                self.states[end] = self.reply.history.copy()
                return
        for p in range(len(self.reply.scores), end):
            if p == len(self.tokens):
                self.tokens += self.draw(SECOND) if p == self.second else [int(self.reply.scores[-1].argmax())]
            progress.part(f"the plain decoder writes token {p + 1}")
            self.reply.read(self.tokens[p], self.pictures)
            self.states[p + 1] = self.reply.history.copy()
            self.states.pop(p + 1 - self.w, None)
        if self.prefixes is not None and end == FIRST and not self.prefixes:
            self.prefixes[tuple(self.tokens)] = self.reply.prefix()

    def call(self, name, tokens, at, real):
        """Runs a graph on `tokens`, of which `real` are no padding, and leaves the caches as it does."""
        reader = self.prefill if name.startswith("prefill_") else self.model
        signature, seen, t = reader.signature(name), {}, len(tokens)
        places, mask = prove_verify.positions(at, real, t, self.c.cache)
        given = {
            "tokens": np.array(tokens),
            "input_pos": places,
            "param_tensor": np.array([at, at + real, at + real, 0, 0, 0, 0]),
            "mask": mask,
            **self.caches,
        }
        if "embeddings" in signature.inputs:
            given["embeddings"] = self.pictures.prompt(at, tokens, real)
        names, out = {id(x): k for k, x in signature.inputs.items()}, {id(x): k for k, x in signature.outputs.items()}
        if left := sorted(set(names.values()) - set(given)):
            raise Refused(f"The graph {name} takes {left[0]}, which the runtime does not give it.")
        heads = [o.outputs[0] for o in signature.graph.operators if o.kind == "FULLY_CONNECTED" and o.inputs[1].name.endswith("head")]

        watched = self.pairs.watch(signature.graph) if self.pairs and name in ("decode", "verify") else {}

        def watch(tensor, value):
            if tensor in watched:
                seen.setdefault(watched[tensor], []).append(value)
            if tensor is heads[-1:][0] if heads else False:  # those of the drafts come last
                seen["scores of the drafts"] = value
            if self.d.kind == "dflash2" and (tensor.name in ("group winners", "candidates") or tensor.name.startswith("fit ")):
                seen[tensor.name] = value
            if id(tensor) in out:
                seen[out[id(tensor)]] = value

        inputs = [(np.asarray(given[names[id(x)]]), x) for x in signature.graph.inputs]
        if self.c.conv_layers:
            self.memory.check(signature)
        run(signature.graph, [x.reshape(settled(port.shape, x.size, port.model.unsure)) for x, port in inputs], self.stand_in, kernels=self.memory.kernels, watch=watch, keep=False)
        if self.counted:
            previous = 0 if self.pending is None else at - self.pending
            self.memory.committed(signature, self.c, at, previous + (0 if name == "verify" else real))
            self.pending = at if name == "verify" else None
        if missing := set(signature.outputs) - set(seen):
            raise Refused(f"The graph {name} does not compute {sorted(missing)[0]}.")
        for k in self.caches:
            if k.startswith(("kv_cache_k_", "kv_cache_v_")):
                if self.c.parts and real < t:
                    def tail(x):
                        return x[:, :, at+real:] if k.startswith("kv_cache_k_") else x[..., at+real:]

                    if not np.array_equal(tail(seen[k]), tail(self.caches[k])):
                        raise Differs(f"Padding of {name} changed {k} at position {at+real}.", 1.)
                if self.c.window_layers:
                    block = self.d.rows(self.drafts) if name == "verify" and int(k.rsplit("_", 1)[1]) >= self.c.draft_start else 0
                    prove_windows.unchanged(name, k, self.caches[k], seen[k], at, t + block)
                self.caches[k] = seen[k]
        return seen

    def same(self, what, name, at, made, wanted):
        far = difference(made, wanted)
        self.worst = max(self.worst, far)
        if not far <= tolerance(self.c):
            raise Differs(f"{what} are not those of the plain decoder ({name} at position {at}, difference {far:.1e}).", far)

    def one(self, name, at, right=0, *, piece=None):
        """One call at the position `at`. For `verify` the first `right` drafts are right and the one behind them is wrong. Returns the position behind the right tokens."""
        c, tokens, real = self.c, self.tokens, 1
        committed = self.states.get(at)
        if name == "decode":
            self.advance(at + 1)
            given, end = [tokens[at]], at + 1
        elif name == "verify":
            if at + self.w > c.cache:
                raise Refused("The context is too short to check this many drafts. Choose fewer drafts or a larger context.")
            end, real = at + right + 1, self.w
            self.advance(end)
            others = [int(x) for x in self.random.integers(0, c.vocab, self.drafts - right)]
            if others:
                others[0] = (int(self.reply.scores[end - 1].argmax()) + 1) % c.vocab
            given = tokens[at:end] + others
        else:
            room = len_of(self.prefill.signature(name))
            real = min(room, piece or room, (FIRST if at < FIRST else self.second + SECOND) - at)
            end = at + real
            if self.pictures:
                self.pictures.prefilled[at:end] = True
            self.advance(end)
            given = tokens[at:end] + [c.vocab - 1 if c.parts and at else 0] * (room - real)
        progress.part(f"{name} at position {at}")
        out, reply = self.call(name, given, at, real), self.reply
        if name == "decode" and (not self.pairs or self.d.kind == "eagle3") and np.any(out["activations"]):
            raise Differs("The first decode must return zero activations to start drafting.", 1.)
        if self.pictures:
            self.pictures.check(name, at, end, out)
        for i, state in (committed if name == "verify" else self.states[end]).items():
            for port, wanted in prove_states.items(c, i, state):
                self.same(f"The states of layer {i} ({port})", name, at, out[port][0], wanted)
        for i in reply.keys:
            made = out[f"kv_cache_k_{i}"][0][:, :end], out[f"kv_cache_v_{i}"][0].swapaxes(1, 2)[:, :end]
            self.same(f"The keys and values of layer {i}", name, at, np.stack(made), np.stack([reply.keys[i][:, :end], reply.values[i][:, :end]]))
        if name in ("decode", "verify"):
            actual, expected = out["logits"].reshape(-1, c.vocab)[: end - at], np.stack(reply.scores[at:end])
            self.same("The scores", name, at, actual, expected)
            if c.expert_layers and not np.array_equal(actual.argmax(1), expected.argmax(1)):
                raise Differs(f"The greedy tokens of {name} differ from the plain reply at position {at}.", 1.)
        tail, context = name == "verify" and at + self.w + prove_windows.block_rows(self.d, self.drafts) >= c.cache, None
        if self.plainly and (c.parts or self.short_conv or tail or c.window_layers or self.d.spark):
            context = self.context_rows(name, at, end, out)
        if self.d.kind == "copy":
            from .prove_copy import compare

            compare(self, name, at, end, out)
        elif self.pairs:
            self.pairs.compare(name, at, end, given, out)
        elif name == "verify":
            self.next_drafts(at, end, out, context)
        return end

    def context_rows(self, name, at, end, out):
        """Check the draft cache prefix against projections of the plain decoder's rows."""
        c, plain = self.d.config, self.plainly
        context = plain.context(np.stack(self.reply.taps[:end]))
        parts = np.split(context, 2*c.layers, axis=1)
        turns = turns_of(c, np.arange(end))
        if not self.d.spark:
            gains = self.weights("draft.kn").reshape(c.layers, c.kv_heads, 1, c.head_dim)
        for i in range(c.layers):
            k = plain.heads(parts[i])
            k = turn(k if self.d.spark else norm(k, 1, plain.epsilon) * gains[i], *turns)
            v = plain.heads(parts[i + c.layers])
            for kind, wanted in zip("kv", (k, v)):
                key = f"kv_cache_{kind}_{self.c.draft_start + i}"
                x = out[key][0]
                made = x if kind == "k" else x.swapaxes(1, 2)
                self.same(f"The rows of {key}", name, at, made[:, :end], wanted)
        return context

    def next_drafts(self, at, end, out, context=None):
        if context is None:
            context = self.plainly.context(np.stack(self.reply.taps[:end]))
        scores, words = self.plainly.block(context, int(self.reply.scores[end - 1].argmax()))
        self.same("The scores of the drafts", "verify", at, out["scores of the drafts"].reshape(scores.shape), scores)
        if self.d.kind == "dflash2":
            prove_dflash2.compare(self, at, out)
        words = self.weights.ids[words] if self.d.short else words
        self.words(at, out, words)

    def words(self, at, out, words, name="verify"):
        digits = np.stack([words // DIGIT, words % DIGIT], 1).reshape(-1)
        made, wide = out["activations"], width(self.drafts, self.c)
        if made.shape != (1, self.w if name == "verify" else 1, wide) or not (made == np.pad(digits, (0, wide - len(digits)))).all():
            raise Differs(f"The graph {name} hands on other drafts than those that the draft model writes (at position {at}).", 1.0)
        self.compared |= name == "verify"

    def all_of_them(self):
        p = self.one(self.prompt, 0, piece=3 if self.d.kind == "eagle3" else None)
        while (self.pictures or self.d.kind == "eagle3") and p < FIRST:
            p = self.one(self.prompt, p)
        while p <= FIRST:
            p = self.one("decode", p)
        for right in range(self.w) if self.c.parts or self.pictures else (min(2, self.drafts), 0, self.drafts):
            p = self.one("verify", p, right)
        if self.short_conv:
            self.one("verify", p, 0)  # replay from the very start of this uncommitted pass
        self.one("verify", p, min(3, self.drafts))
        p = self.one("verify", p + 1, 0)  # as if the reply had been cut inside the pass before
        p = self.one("decode", self.one("decode", p))
        while p < self.second:
            p = self.one("verify", p, min(self.drafts, self.second - p - 1))
        # Exercise a padded prompt even when its last padding rows run past the cache.
        room = len_of(self.prefill.signature(self.prompt))
        if p == self.second and self.short_conv and p + 1 + room <= self.c.cache:
            p = self.one(self.prompt, p, piece=1)
        if self.second <= p < self.second + SECOND and (self.short_conv or self.pictures or self.c.parts or p + room <= self.c.cache):
            p = self.one(self.prompt, p)
        while p < self.second + SECOND:
            p = self.one("decode", p)
        p = self.one("verify", p, 1)
        p = self.one("decode", p)
        # A run of rejections reaches the last possible start one slot at a time.
        last_start = self.last - self.w
        boundary = last_start - self.d.rows(self.drafts)
        if self.c.conv_layers and p + self.w < boundary:
            # Also make decode commit a full queue before testing the smallest cuts.
            p = self.one("decode", self.one("verify", p, self.drafts))
        while p < boundary:
            p = self.one("verify", p, min(self.drafts, boundary - p - 1))
        while p <= last_start:
            p = self.one("verify", p, 0)
        while p < self.last:
            p = self.one("decode", p)
        prove_windows.crossing(self)
        if self.short_conv:
            # There is no saved history before the last pass. Refill a changed talk from zero.
            self.begin_with(self.model, self.prompt)

    def begin_with(self, model, prompt):
        """The first prompt once more, in the prompt graph of `model` with this name."""
        self.prefill, self.caches = model, {name: np.zeros_like(x) for name, x in self.caches.items()}
        if self.d.kind != "copy":
            self.model = model
        self.random = np.random.default_rng(5)
        self.write()
        if self.short_conv:
            self.tokens[-1] = (self.tokens[-1] + 1) % self.c.vocab
        self.prompt = prompt
        self.begin()

    def begin(self):
        p = self.one(self.prompt, 0)
        while self.pictures and p < FIRST:
            p = self.one(self.prompt, p)
        while p <= FIRST:
            p = self.one("decode", p)
        p = self.one("verify", p, min(2, self.drafts))
        if self.short_conv:
            self.one("decode", p)


def prove_drafts(graph, config, drafter, drafts, weights, threads=1):
    """The largest difference. `weights`: see stand_ins."""
    progress.step("comparing the graphs with the draft model with a plain decoder and a plain draft model")
    if getattr(config, "inkling", False):
        from .inkling_verify import prove
        return prove(graph, config, drafter, drafts, weights)
    source, c, last = Source(graph), as_the_graph_holds_it(config), FIRST + 3 * (drafts + 1) + 9 + SECOND + 2 * (drafts + 1) + 3 + drafter.block
    full = Model(source)
    if c.window_layers or c.sinks:
        draft_lengths.check(full, c, drafter, drafts)
    expert_sizes = set()
    if c.expert_layers:
        from .draft_experts import choices
        expert_sizes = choices(full, c, weights)
    c, lookup, _ = with_tables(full, c, weights)
    if c.tables:
        weights.made.update({name: lookup(name) for name in ("cos", "sin")})
    prompts = sorted(int(name[8:]) for name in full.signature_names if name.startswith("prefill_"))
    first = min((n for n in prompts if n >= FIRST), default=max(prompts))
    needed = (FIRST + 1) + (drafts + 1)
    extra = scratch(drafter.rows(drafts))
    beside = sizes_beside(c, drafter, drafts) | expert_sizes

    def cache_sizes(tokens):
        sizes = short_cache(c, tokens)
        if sizes and c.sinks:
            sizes[c.cache + 1] = sizes[c.cache] + 1
        if sizes and extra:
            sizes[c.cache + extra] = sizes[c.cache] + extra
            if drafter.config.sinks:
                sizes[c.cache + extra + 1] = sizes[c.cache] + extra + 1
        return sizes

    def finish(worst, compared):
        if needed <= c.cache and not compared:
            raise Refused("The proof did not compare any drafts. Check the length of the cache.")
        for name in full.signature_names:
            signature = full.signature(name)
            attributes.compare(signature, c, prove_states.owners(signature, c, drafter, drafts))
            if drafter.config is not None and draft_rotation.tabled(drafter.config):
                draft_rotation.check_table(signature.graph, drafter.config)
        return max(worst, prove_verify.trials(full, c, drafter, drafts, weights, tolerance(c), threads))

    if c.conv_layers:
        for name in full.signature_names:
            prove_states.settings(full.signature(name), c, drafter)
        if c.parts:
            from .pass_proof import stand_ins as looped

            c = replace(c, norm_eps=float(np.float32(c.norm_eps)))
            weight = looped(weights)
            weights.made.update({name: weight(name) for name in weights.shapes if not name.startswith("d")})
        elif c.mamba_heads:
            from .mamba import stand_in

            for i in c.conv_layers:
                for role in ("rate", "dt_bias", "filter", "conv_bias"):
                    stand_in(weights, f"{i}.{role}")
        else:
            weights = weights.quiet(c)
        if drafter.kind != "copy":
            weights.low.update(multipliers(drafter))
        for i in c.conv_layers:
            if c.linear_heads and not c.parts and c.log_rate:
                weights.made[f"{i}.rate"] = -np.exp(weights(f"{i}.a_log"))
        # Each prompt also has rows of length tokens + drafts + 1. Keep the graph's
        # prompt length and shorten only the cache, separately for each prompt.
        # The reserved cache length can also be a width of a language-model gate.
        taken = beside | proof_sizes(c)
        if drafts > MOST:
            taken.add((drafts + 1) * c.hidden)
        # Same weights, configuration, tolerance and causal positions for
        # these prompts only. Keep one initial text, never a graph result.
        worst, compared, prefixes = 0.0, False, {} if len(prompts) > 1 else None
        for n in prompts:
            # Copy needs the full cache because its history slice keeps the original length.
            sizes = {} if drafter.kind == "copy" else cache_sizes(max(SHORT, n))
            if sizes and sizes[c.cache] < needed:
                sizes = {}
            # The selector's group numbers look exactly like a list of cache slots.
            if drafter.kind == "dflash2" and min(256, drafter.short or drafter.config.vocab) in sizes:
                sizes = {}
            if c.parts and sizes:
                # The fallback bodies of cache_update append room for a partial
                # write. Shorten those temporary arrays by the same amount.
                for more in (n - 1, drafts, extra + n - 1, extra + drafts + drafter.rows(drafts)):
                    sizes[c.cache + more] = sizes[c.cache] + more
            if drafter.kind == "look_ahead" and sizes:
                # The scores of the drafts before stand in front of those of the cache, in fours.
                sizes |= {c.cache + more: sizes[c.cache] + more for more in range(4, drafts + 3, 4)}
                if drafter.groups in sizes:
                    sizes = {}
            # The draft layer also processes the deferred rows of the preceding pass.
            beside = taken | prompt_sizes(c, n + drafts + 1) | prompt_sizes(c, n)
            sizes = {a: Unsure(b) if a in beside else b for a, b in sizes.items()}
            if expert_sizes.intersection(sizes) or c.parts and any(isinstance(b, Unsure) for b in sizes.values()):
                sizes = {}  # expert indices and loop bodies can hold these lengths in constants
            model = Model(source, sizes=sizes)
            name = f"prefill_{n}"
            passes = Passes(model, name, replace(c, cache=sizes.get(c.cache, c.cache)), drafter, drafts, weights, prefixes)
            if n == first:
                passes.all_of_them()
            else:
                passes.begin()
            compared |= passes.compared
            worst = max(worst, passes.worst)
            passes.pairs = None  # drop the back reference before the next prompt
            del passes
        del prefixes
        return finish(worst, compared)
    sizes = cache_sizes(max(16, last - 67))
    if drafter.kind == "copy" and sizes:
        sizes[c.cache + 2] = sizes[c.cache] + 2
    if drafter.kind == "eagle3" and sizes:
        sizes.update({c.cache + i: sizes[c.cache] + i for i in range(4, drafts + 4, 4)})
    if set(sizes) & (beside | proof_sizes(c)) or any(isinstance(n, Unsure) for n in sizes.values()):
        sizes = {}  # the length of the cache is another size as well
    # Keep cache and score widths out of the prompt substitutions.
    beside.update((c.cache, c.cache + int(c.sinks), c.cache + extra, c.cache + extra + int(drafter.config.sinks)))
    models = {n: shortened(source, sizes, n, prompts, c, beside, FIRST) for n in prompts}
    if any(len_of(model.signature(f"prefill_{n}")) > SHORT for n, model in models.items()):  # one that keeps its length needs the room of the long cache
        sizes, models = {}, dict.fromkeys(prompts, Model(source))
    passes = Passes(models[first], f"prefill_{first}", replace(c, cache=sizes.get(c.cache, c.cache)), drafter, drafts, weights)
    if drafter.kind == "copy":
        # A prompt length times its head count can equal the cache length.
        # The shifted history slices in verify always use the cache length.
        passes.model = Model(source, sizes=sizes)
    passes.all_of_them()
    for n in prompts:
        if n != first:
            passes.begin_with(models[n], f"prefill_{n}")
            # Each prompt has its own mask. At slot zero a restarted window looks correct.
            prove_windows.crossing(passes)
    worst, compared = passes.worst, passes.compared
    del passes
    return finish(worst, compared)

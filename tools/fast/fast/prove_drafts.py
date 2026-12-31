"""Shows that the graphs with a draft model inside do what they are meant to do, with random numbers in the place of all weights and all arithmetic in 64 bits.

The measure is a reply that the plain decoder of reference.py writes token by token. The graphs run in the order in which the runtime calls them: a prompt that does not fill its graph,
single tokens, checking passes with none, some and all of the drafts right, a pass that begins inside the one before, and a second prompt. In every pass

    the scores behind the right tokens have to be those of the plain decoder,
    the caches and committed states have to agree with the plain decoder, and
    the next drafts, and their scores, have to be those of the plain draft model, reading the whole reply again.

The drafts can only be right where the caches of the draft model hold what the passes before had to leave there.

Every other prompt graph gets the first prompt too, made as short as that one (lengths.py), with a single token and a pass behind it. And the passes go on to the last slot of the
cache, where the rows of the block no longer fit: the drafts get worse there, and the scores and the caches of the language model must not.
"""
from copy import copy
from dataclasses import replace

import numpy as np

from . import attributes, gated_delta, progress, prove_dflash2, prove_verify
from .container import Source
from .drafted import width
from .drafter_weights import DIGIT, HALF, SMALL, multipliers
from .errors import Differs, Refused
from .graph import WEIGHT
from .lengths import SHORT, NotAlike, Unsure, free, other_sizes, prompt_sizes, rename, settled, short_cache, short_sizes
from .old_graph import Model
from .prove import LIMIT, PASSING, difference
from .prove_new import as_the_graph_holds_it, stand_in_by_name
from .prove_states import Memory, Pairs, look_shapes
from .reference import before_a_text, decoder, norm, rotations, turn
from .simulate import run
from .tables import with_tables

FIRST, SECOND = 11, 5  # tokens of the two prompts
FAR = 300  # so many slots are filled by the plain decoder, one token after the other, to see the end of the cache
STATES = 3e-6  # the step kernel divides by sqrt(128), the plain decoder uses the stored 32-bit factor
PASSES = 100 * LIMIT  # a reply is many passes long, and each reads what the ones before have rounded
LET_THROUGH = 10 * PASSING  # the same for such norms: 42 layers came to 1.1e-7, and one gain that is off by the smallest step of 16 bits to 6e-4


def tolerance(c):
    return STATES if c.linear_heads else LET_THROUGH if c.passing_norm else PASSES


def block_rows(d, count):
    if d.kind in ("dflash", "dflash2"):
        return count + 1
    return count if all(d.causal) else d.block


def stand_ins(weights, drafter):
    """`weights`, the stand-ins for the language model, with those for the draft model beside them."""
    d, c, found = drafter, drafter.config, copy(weights)
    if d.kind == "copy":
        return found
    found.low = found.low | multipliers(d)
    if d.kind == "look_ahead":
        found.shapes, found.made = weights.shapes | look_shapes(c), dict(weights.made)
        return found
    n, keys = c.hidden, c.kv_heads * c.head_dim
    mine = {f"d{name}": shape if len(shape) == 2 else (1, *shape) for name, shape in d.shapes().items() if "." in name and len(shape) <= 2}
    mine |= {"draft.fc": (n, len(d.taps) * n), "draft.context_norm": (1, n), "draft.kv": (2 * c.layers * keys, n), "draft.kn": (1, c.layers * keys), "draft.last_norm": (1, n), "draft.back": (n, n)}
    if d.lifts is not None:
        mine["draft.lifts"] = 1, len(d.taps) * n
    if d.rank:
        mine |= {"draft.w1": (c.vocab, d.rank), "draft.w2": (d.short or c.vocab, d.rank), "draft.w1s": (d.short, d.rank)}
    found.shapes, found.made = weights.shapes | mine | ({"draft.head": (d.short, n)} if d.short else {}), dict(weights.made)
    if d.short:  # some tokens of the language model, in their order
        found.ids = np.sort(np.random.default_rng(0).choice(c.vocab, d.short, replace=False))
        digits = np.stack([found.ids // DIGIT, found.ids % DIGIT], 1)
        found.made["draft.names"] = np.concatenate([digits // SMALL, digits % SMALL], 1).astype("f8")
    if d.kind == "dflash2":
        prove_dflash2.stand_ins(found, d)
    return found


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
        return self.see(name, y)

    def norm(self, x, name):
        gain = self.weights(name)
        if name.endswith((".in_norm", ".post_norm")):
            gain = gain * self.d.norms
        return self.see(name, norm(x, gain, self.epsilon))

    def heads(self, x):
        return x.reshape(len(x), -1, self.c.head_dim).swapaxes(0, 1)

    def context(self, taps):
        if self.d.lifts is not None:
            taps = self.see("draft.lifted", taps * self.weights("draft.lifts"))
        y = norm(self.times("draft.fc", taps), self.weights("draft.context_norm"), float(np.float32(self.c.norm_eps / HALF**2)))
        return self.times("draft.kv", self.see("draft.context_norm", y))

    def __call__(self, taps, token):
        return self.block(self.context(taps), token)

    def block(self, context, token):
        """Scores and words for the text up to the token just chosen by the language model."""
        d, c, t, rows = self.d, self.c, len(context), block_rows(self.d, self.count)
        text = np.split(context, 2 * c.layers, axis=1)
        own, block = np.arange(rows), np.arange(t, t + rows)
        x = self.see("embedding", self.weights("embed").take(np.array([token] + [d.mask] * (rows - 1))))
        x = x * float(np.float32(d.table_scale))
        if d.kind == "dflash2" and d.back:
            x = self.times("draft.unturn", x)
        self.see("start", x)
        for i in range(c.layers):
            self.see(f"d{i}.input", x)
            y, behind = prove_dflash2.around(self, self.norm(x, f"d{i}.in_norm"), f"d{i}.attention_conv")
            q, k, v = (self.heads(self.times(f"d{i}.{name}", y)) for name in "qkv")
            q, k = self.norm(q, f"d{i}.qn"), self.norm(k, f"d{i}.kn")
            unit = self.see("draft.key_norm", norm(self.heads(text[i]), 1, self.epsilon))
            before = unit * self.weights("draft.kn").reshape(c.layers, c.kv_heads, 1, c.head_dim)[i]
            self.see("draft.keys", before)
            k, v = np.concatenate([before, k], 1), np.concatenate([self.heads(text[c.layers + i]), v], 1)

            def rotated(y, at):
                return turn(y, *(w.astype(y.dtype) for w in rotations(c, None, at)[0]))

            q = self.see(f"d{i}.query", rotated(q, block))
            k = self.see(f"d{i}.keys", rotated(k, np.arange(t + rows)))
            near = np.arange(t) > block[:, None] - (d.windows[i] or t + rows + 1)
            seen = np.concatenate([near, own <= own[:, None] if d.causal[i] else np.ones((rows, rows), bool)], 1)
            k, v = (np.repeat(z, c.heads // c.kv_heads, axis=0) for z in (k, v))
            query = self.see(f"d{i}.scaled_query", q * float(np.float32(c.q_scale)))
            scores = np.where(seen, query @ k.swapaxes(1, 2), -np.inf)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            y = scores / scores.sum(-1, keepdims=True) @ v
            self.see(f"d{i}.attention", y)
            x = x + behind(self.times(f"d{i}.o", y.swapaxes(0, 1).reshape(rows, -1)))
            self.see(f"d{i}.middle", x)
            y, behind = prove_dflash2.around(self, self.norm(x, f"d{i}.post_norm"), f"d{i}.mlp_conv")
            gate = self.times(f"d{i}.gate", y)
            product = gate / (1 + np.exp(-gate)) * self.times(f"d{i}.up", y)
            x = x + behind(self.times(f"d{i}.down", self.see(f"d{i}.product", product)))
            self.see(f"d{i}.output", x)
        x = self.norm(x[d.front :][: self.count], "draft.last_norm")
        if d.kind == "dflash2":
            return prove_dflash2.choose(self, x, token)
        x = x + self.times("draft.back", x) if d.back else x
        self.see("head input", x)
        scores = self.times("draft.head" if d.short else "head", x)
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

    def __init__(self, config, weights, wanted, slots):
        c = self.c = config
        self.weights, self.wanted, self.slots, self.taps, self.scores = weights, wanted, slots, [], []
        self.keys = {i: np.zeros((c.kv_heads, slots, c.head_dim)) for i in range(c.layers) if i not in c.conv_layers and (not c.parts or i in c.unrotated)}
        self.values = {i: np.zeros((c.kv_heads, slots, c.head_dim)) for i in self.keys}
        self.history = {i: tuple(x.astype("f8") for x in before_a_text(c)(i)) for i in c.conv_layers}

    def read(self, token):
        at, found = np.array([len(self.scores)]), {}
        # For a causal reply only the written prefix exists. In particular,
        # the reference for the first eleven tokens is independent of how
        # much unused space each prompt graph has behind that prefix.
        live = len(self.scores) + 1 if self.c.linear_heads else self.slots
        allowed = np.arange(live) <= at[:, None]
        h = self.weights("embed").take(np.array([token]))
        steps = decoder(self.c, self.weights, h, at, at, allowed, lambda i, q: self.keys[i][:, :live],
                        lambda i: self.values[i][:, :live], history=self.history.get, behind=found.__setitem__, in_32_bits=bool(self.c.parts))
        for i, made in enumerate(steps):
            if i in self.history:
                self.history[i] = made[0][1:], made[-1]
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
        self.plainly = None if drafter.kind in ("look_ahead", "copy") else Plainly(drafter, drafts, weights)
        self.random = np.random.default_rng(5)
        self.prefixes = prefixes
        self.caches = {}
        for name, t in model.signature("decode").inputs.items():
            if name.startswith("kv_cache_"):
                shape = list(t.shape)
                if name.startswith(("kv_cache_k_", "kv_cache_v_")):
                    # Signature normalizes the slot axis. Leave state and queue widths alone.
                    axis = 2 if name.startswith("kv_cache_k_") else 3
                    if model.unsure.get(shape[axis]) == config.cache:
                        shape[axis] = config.cache
                self.caches[name] = np.zeros(shape)
        # Leave room for the second prompt, a full verifier block and a plain step after two accepted tokens.
        if config.parts:
            self.second = FIRST + 6 + self.w * (self.w + 1) // 2
        else:
            self.second = min(FIRST + 3 * self.w + 9, config.cache - SECOND - max(self.w, 3))
        self.compared = False
        self.last = config.cache if config.cache <= FAR else 0
        self.write()

    def write(self):
        """The reply that all passes are compared with, with a second prompt in it."""
        draw = lambda count: [int(x) for x in self.random.integers(int(bool(self.c.parts)), self.c.vocab, count)]
        self.reply, self.tokens = Reply(self.c, self.weights, self.d.taps, self.c.cache), draw(FIRST)
        self.memory = Memory(self.caches, looped=bool(self.c.parts))
        self.pairs = Pairs(self) if self.d.kind == "look_ahead" else None
        self.states = {}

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
                self.tokens += list(self.random.integers(int(bool(self.c.parts)), self.c.vocab, SECOND)) if p == self.second else [int(self.reply.scores[-1].argmax())]
            progress.part(f"the plain decoder writes token {p + 1}")
            self.reply.read(self.tokens[p])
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
        names, out = {id(x): k for k, x in signature.inputs.items()}, {id(x): k for k, x in signature.outputs.items()}
        if left := sorted(set(names.values()) - set(given)):
            raise Refused(f"The graph {name} takes {left[0]}, which the runtime does not give it.")
        heads = [o.outputs[0] for o in signature.graph.operators if o.kind == "FULLY_CONNECTED" and o.inputs[1].name.endswith("head")]

        watched = self.pairs.watch(signature.graph) if self.pairs and name == "verify" else {}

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
        if self.c.linear_heads:
            self.memory.check(signature)
        run(signature.graph, [x.reshape(settled(port.shape, x.size, port.model.unsure)) for x, port in inputs], self.stand_in, kernels=self.memory.kernels, watch=watch, keep=False)
        if missing := set(signature.outputs) - set(seen):
            raise Refused(f"The graph {name} does not compute {sorted(missing)[0]}.")
        for k in self.caches:
            if k.startswith(("kv_cache_k_", "kv_cache_v_")):
                if self.c.parts and real < t:
                    def tail(x):
                        return x[:, :, at+real:] if k.startswith("kv_cache_k_") else x[..., at+real:]

                    if not np.array_equal(tail(seen[k]), tail(self.caches[k])):
                        raise Differs(f"Padding of {name} changed {k} at position {at+real}.", 1.)
                self.caches[k] = seen[k]
        return seen

    def same(self, what, name, at, made, wanted):
        far = difference(made, wanted)
        self.worst = max(self.worst, far)
        if not far <= tolerance(self.c):
            raise Differs(f"{what} are not those of the plain decoder ({name} at position {at}, difference {far:.1e}).", far)

    def one(self, name, at, right=0):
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
            real = min(room, (FIRST if at < FIRST else self.second + SECOND) - at)
            end = at + real
            self.advance(end)
            given = tokens[at:end] + [0] * (room - real)
        progress.part(f"{name} at position {at}")
        out, reply = self.call(name, given, at, real), self.reply
        for i, state in (committed if name == "verify" else self.states[end]).items():
            for port, wanted in zip(c.states(i), state):
                self.same(f"The states of layer {i} ({port})", name, at, out[port][0], wanted)
        for i in reply.keys:
            made = out[f"kv_cache_k_{i}"][0][:, :end], out[f"kv_cache_v_{i}"][0].swapaxes(1, 2)[:, :end]
            self.same(f"The keys and values of layer {i}", name, at, np.stack(made), np.stack([reply.keys[i][:, :end], reply.values[i][:, :end]]))
        if name in ("decode", "verify"):
            self.same("The scores", name, at, out["logits"].reshape(-1, c.vocab)[: end - at], np.stack(reply.scores[at:end]))
        if c.parts:
            self.context_rows(name, at, end, out)
        if self.d.kind == "copy":
            from .prove_copy import compare

            compare(self, name, at, end, out)
        elif self.pairs:
            self.pairs.compare(name, at, end, given, out)
        elif name == "verify" and at + self.w + block_rows(self.d, self.drafts) <= c.cache:
            self.next_drafts(at, end, out)
        return end

    def context_rows(self, name, at, end, out):
        """Check the actual draft cache even where the block no longer fits."""
        c, plain = self.d.config, self.plainly
        parts = np.split(plain.context(np.stack(self.reply.taps[:end])), 2*c.layers, axis=1)
        turns = rotations(c, None, np.arange(end))[0]
        gains = self.weights("draft.kn").reshape(c.layers, c.kv_heads, 1, c.head_dim)
        for i in range(c.layers):
            k = turn(norm(plain.heads(parts[i]), 1, plain.epsilon) * gains[i], *turns)
            v = plain.heads(parts[i + c.layers])
            for kind, wanted in zip("kv", (k, v)):
                key = f"kv_cache_{kind}_{self.c.layers + i}"
                x = out[key][0]
                made = x if kind == "k" else x.swapaxes(1, 2)
                self.same(f"The rows of {key}", name, at, made[:, :end], wanted)

    def next_drafts(self, at, end, out):
        scores, words = self.plainly(np.stack(self.reply.taps[:end]), int(self.reply.scores[end - 1].argmax()))
        self.same("The scores of the drafts", "verify", at, out["scores of the drafts"].reshape(scores.shape), scores)
        if self.d.kind == "dflash2":
            prove_dflash2.compare(self, at, out)
        words = self.weights.ids[words] if self.d.short else words
        self.words(at, out, words)

    def words(self, at, out, words):
        digits = np.stack([words // DIGIT, words % DIGIT], 1).reshape(-1)
        made = out["activations"].reshape(self.w, width(self.drafts))
        if not (made == np.pad(digits, (0, width(self.drafts) - len(digits)))).all():
            raise Differs(f"The graph verify hands on other drafts than those that the draft model writes (at position {at}).", 1.0)
        self.compared = True

    def all_of_them(self):
        p = self.one(self.prompt, 0)
        while p <= FIRST:
            p = self.one("decode", p)
        for right in range(self.w) if self.c.parts else (min(2, self.drafts), 0, self.drafts):
            p = self.one("verify", p, right)
        self.one("verify", p, min(3, self.drafts))
        p = self.one("verify", p + 1, 0)  # as if the reply had been cut inside the pass before
        p = self.one("decode", self.one("decode", p))
        while p < self.second:
            p = self.one("verify", p, min(self.drafts, self.second - p - 1))
        # The cache update writes the padding too. A graph too wide here already ran at zero.
        if p == self.second and p + len_of(self.prefill.signature(self.prompt)) <= self.c.cache:
            p = self.one(self.prompt, p)
        while p < self.second + SECOND:
            p = self.one("decode", p)
        p = self.one("verify", p, 1)
        p = self.one("decode", p)
        while p + self.w <= self.last:
            p = self.one("verify", p, self.drafts)
        while p < self.last:
            p = self.one("decode", p)

    def begin_with(self, model, prompt):
        """The first prompt once more, in the prompt graph of `model` with this name."""
        self.prefill, self.caches = model, {name: np.zeros_like(x) for name, x in self.caches.items()}
        if self.d.kind != "copy":
            self.model = model
        self.random = np.random.default_rng(5)
        self.write()
        self.prompt = prompt
        self.begin()

    def begin(self):
        p = self.one(self.prompt, 0)
        while p <= FIRST:
            p = self.one("decode", p)
        self.one("verify", p, min(2, self.drafts))


def len_of(signature):
    return int(np.prod(signature.inputs["input_pos"].shape))


def sizes_beside(drafter, drafts):
    """Numbers in the graphs that are neither the length of a prompt nor that of the cache."""
    d, c = drafter, drafter.config
    heads = c.layers * c.kv_heads
    keys = heads * c.head_dim
    fixed = {DIGIT, SMALL, d.mask, d.short, d.rank, d.block, heads, keys, 2 * keys, len(d.taps) * c.hidden, *d.windows}
    fixed.update(i * c.kv_heads for i in range(c.layers))
    if d.kind != "look_ahead":
        rows = block_rows(d, drafts)
        fixed.update((rows - 1, rows, rows + drafts + 1))
        fixed.update(range(0, rows, 2))  # starts of pairs of rows
    if d.kind == "dflash2":
        fixed.update(prove_dflash2.fixed_sizes(d, drafts))
    return other_sizes(c) | fixed


def shortened(source, sizes, tokens, prompts, c, beside):
    """The model with its prompt graph for `tokens` tokens about as long as the first prompt, if it can be made so. Two graphs of the same file show which numbers are its length.
    `sizes` makes the cache shorter."""
    if tokens <= SHORT:
        return Model(source, sizes=sizes)
    name, few = f"prefill_{tokens}", free(c, FIRST, beside)
    unsure = {a: Unsure(b) for a, b in sizes.items()} if c.heads // c.kv_heads * tokens == c.cache else sizes  # that number stands in the graph as well
    for others in [n for n in prompts if 1 < n != tokens][-2:]:
        model = Model(source, sizes=unsure)
        try:
            rename(model.signature(name).graph, Model(source, sizes=unsure).signature(f"prefill_{others}").graph, tokens, others, few)
            return model
        except (NotAlike, Refused):
            continue
    more = {a: b for a, b in short_sizes(c, tokens).items() if a != c.cache}
    return Model(source, sizes=sizes if set(more) & (beside | {c.cache}) else sizes | more)


def owners(signature, c, d):
    """Trace the draft context and the second token lookup independently of the language head."""
    own = replace(d.config, cache=c.cache)
    context, configs = set(), {}
    lookups, embedding = 0, False
    for op in signature.graph.operators:
        if op.kind == "EMBEDDING_LOOKUP" and op.inputs[1].name in (WEIGHT + "embed", WEIGHT + "head"):
            lookups += 1
            embedding = d.kind == "look_ahead"
        if d.kind == "copy" and op.kind == "odml.cache_update" and op.inputs[3] is signature.inputs[f"kv_cache_k_{c.layers}"]:
            configs[op] = own
        if lookups > 1:
            configs[op] = own
        elif any(t in context or t.name == WEIGHT + "draft.fc" for t in op.inputs if t is not None):
            context.update(op.outputs)
            configs[op] = own
        if c.parts and op.kind == "odml.swiglu" and op not in configs:
            configs[op] = replace(c, ffn=c.linear_heads * c.linear_value)  # the only gate of a looped file stands behind a linear read
        if op.kind == "odml.rms_norm":
            gain = op.inputs[1].name
            if gain.endswith(".out_norm") and c.linear_heads:
                configs[op] = replace(c, norm_eps=c.norm_eps * gated_delta.KEY_WIDTH)
            elif c.parts and op not in configs and not gain.startswith(WEIGHT):
                # unit() of pass_graph.py: the queries and keys of a linear layer, or its reads in front of the last matrix.
                reads = (op.inputs[1].values() == 1).all()
                configs[op] = replace(c, norm_eps=c.linear_width * c.norm_eps if reads else 1e-6 / c.linear_width)
            elif gain == WEIGHT + "draft.context_norm":
                configs[op] = replace(own, norm_eps=own.norm_eps / HALF**2)
            elif lookups > 1 and not embedding and gain != WEIGHT + "look.kn":
                configs[op] = d.state_config
            embedding = False
    return configs


def linear_settings(signature, c, drafter):
    from . import late, recurrent, short_conv

    queues = set(late.queues(c, drafter.config.layers))
    for op in signature.graph.operators:
        if op.kind == gated_delta.NAME:
            expected = recurrent.attributes(c)
            if signature.name == "verify":
                expected["norm_eps"] = late.RAW[1]
        elif op.kind == "gated_delta_update":
            expected = gated_delta.PLAIN if c.parts else None
        elif op.kind == short_conv.NAME:
            expected = recurrent.conv_attributes(c)
            state = op.inputs[1]
            if state.name in queues:
                expected.update(conv_L_cache=state.shape[1] + 1, use_silu=False)
            elif c.parts:
                expected["channels_last"] = True
        else:
            continue
        if op.attributes != expected:
            raise Refused(f"The settings of {op.kind} in {signature.name} do not match the linear layer. Keep the original file.")


def prove_drafts(graph, config, drafter, drafts, weights):
    """The largest difference. `weights`: see stand_ins."""
    progress.step("comparing the graphs with the draft model with a plain decoder and a plain draft model")
    source, c, last = Source(graph), as_the_graph_holds_it(config), FIRST + 3 * (drafts + 1) + 9 + SECOND + 2 * (drafts + 1) + 3 + drafter.block
    full = Model(source)
    c, lookup, _ = with_tables(full, c, weights)
    if c.tables:
        weights.made.update({name: lookup(name) for name in ("cos", "sin")})
    prompts = sorted(int(name[8:]) for name in full.signature_names if name.startswith("prefill_"))
    first = min((n for n in prompts if n >= FIRST), default=max(prompts))
    needed = (FIRST + 1) + (drafts + 1) + block_rows(drafter, drafts)

    def finish(worst, compared):
        if needed <= c.cache and not compared:
            raise Refused("The proof did not compare any drafts. Check the length of the cache.")
        for name in full.signature_names:
            signature = full.signature(name)
            attributes.compare(signature, c, owners(signature, c, drafter))
        return max(worst, prove_verify.trials(full, c, drafter, drafts, weights, tolerance(c)))

    if c.linear_heads:
        for name in full.signature_names:
            linear_settings(full.signature(name), c, drafter)
        if c.parts:
            from .pass_proof import stand_ins as looped

            c = replace(c, norm_eps=float(np.float32(c.norm_eps)))
            weight = looped(weights)
            weights.made.update({name: weight(name) for name in weights.shapes if not name.startswith("d")})
        else:
            weights = weights.quiet(c)
        if drafter.kind != "copy":
            weights.low.update(multipliers(drafter))
        for i in c.conv_layers:
            if not c.parts and c.log_rate:
                weights.made[f"{i}.rate"] = -np.exp(weights(f"{i}.a_log"))
        # Each prompt also has rows of length tokens + drafts + 1. Keep the graph's
        # prompt length and shorten only the cache, separately for each prompt.
        taken = sizes_beside(drafter, drafts)
        if drafter.kind == "look_ahead":
            from .look_ahead import COLUMNS, GROUPS

            taken.update((COLUMNS, GROUPS, c.vocab // GROUPS))
        # Same weights, configuration, tolerance and causal positions for
        # these prompts only. Keep one initial text, never a graph result.
        worst, compared, prefixes = 0.0, False, {} if len(prompts) > 1 else None
        for n in prompts:
            # Copy needs the full cache because its history slice keeps the original length.
            sizes = {} if drafter.kind == "copy" else short_cache(c, max(SHORT, n))
            if sizes and sizes[c.cache] < needed:
                sizes = {}
            # The selector's group numbers look exactly like a list of cache slots.
            if drafter.kind == "dflash2" and c.cache == min(256, drafter.short or drafter.config.vocab):
                sizes = {}
            if c.parts and sizes:
                # The fallback bodies of cache_update append room for a partial
                # write. Shorten those temporary arrays by the same amount.
                for rows in (n, drafts + 1, drafts + 1 + drafter.rows(drafts)):
                    sizes[c.cache + rows - 1] = sizes[c.cache] + rows - 1
            if drafter.kind == "look_ahead" and sizes:
                # The scores of the drafts before stand in front of those of the cache, in fours.
                sizes |= {c.cache + more: sizes[c.cache] + more for more in range(4, drafts + 3, 4)}
            # The draft layer also processes the deferred rows of the preceding pass.
            beside = taken | prompt_sizes(c, n + drafts + 1) | prompt_sizes(c, n)
            sizes = {a: Unsure(b) if a in beside else b for a, b in sizes.items()}
            if c.parts and any(isinstance(b, Unsure) for b in sizes.values()):
                sizes = {}  # the bodies of a looped file also hold the length of the cache in constants
            model = Model(source, sizes=sizes)
            name = f"prefill_{n}"
            passes = Passes(model, name, replace(c, cache=sizes.get(c.cache, c.cache)), drafter, drafts, weights, prefixes)
            if n == first:
                passes.all_of_them()
            else:
                passes.begin()
            compared |= passes.compared
            worst = max(worst, passes.worst)
        return finish(worst, compared)
    sizes = short_cache(c, max(16, last - 67))
    beside = sizes_beside(drafter, drafts)
    if c.cache in beside or any(isinstance(n, Unsure) for n in sizes.values()):
        sizes = {}  # the length of the cache is another size as well
    if drafter.kind == "copy" and sizes:
        sizes[c.cache + 2] = sizes[c.cache] + 2
    models = {n: shortened(source, sizes, n, prompts, c, beside) for n in prompts}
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
    return finish(passes.worst, passes.compared)

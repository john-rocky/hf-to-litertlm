"""Long prompts and long caches made short for the proof, which saves nearly all of its time.

The number of tokens of a prompt graph, and the number of slots of the cache, only stand in the shapes and in the constants that hold
sizes. Where such a length has a value of its own it can be renamed everywhere (`short_sizes`). Where it equals another size of the
model, two prompt graphs of the same file tell the two apart: what differs between them is the length, what is equal is not (`rename`).
No file has a second graph with another cache. Where the length of the cache equals another size, say that of a row of all heads, the shapes stay
as they are written, and what a number means is settled where the value is made (`Unsure`, `settled`).
"""
from dataclasses import replace
from math import prod

import numpy as np

from .errors import Refused, Unusable

SHORT = 16  # prompts up to this length are run as they are


class NotAlike(Exception):
    """Two prompt graphs differ in more than their length."""


class Unsure(int):
    """A shorter length for a number that also stands for something else in the shapes of a graph."""


def settled(shape, count, unsure, source=None):
    """The shape that a value of `count` numbers has when some sizes in it may stand for a length that was made short. There has to be one way only."""
    if not unsure or count > 0 and prod(shape) == count:
        return shape
    ways = [()]
    for n in shape:
        ways = [w + (m,) for w in ways for m in dict.fromkeys((n, unsure.get(n, n)))]
    fit = [w for w in ways if prod(w) == count]
    if len(fit) > 1 and source:
        # A reshape cannot transpose the slots. Keep a shortened input axis only
        # at the same row-major stride (e.g. [1,G,T,C] -> [1,1,G*T,C]).
        # This preserves exactly the same groups of numbers. A transposed input
        # stays transposed and must still fit the product and the numerical check.
        written, actual = source

        def changes(before, after):
            return [(a, b, prod(after[i + 1:])) for i, (a, b) in enumerate(zip(before, after)) if a != b]

        axes = changes(written, actual)
        if len(written) == len(actual) and axes and all(unsure.get(a) == b for a, b, _ in axes):
            fit = [w for w in fit if changes(shape, w) == axes]
    if len(fit) != 1:
        raise Refused(f"A value of {count} numbers does not fit the shape {list(shape)} in one way only.")
    return fit[0]


def other_sizes(c, *, proof=True):
    """The sizes of a decoder that do not change with the length of a prompt or of the cache, and may stand in its shapes and constants."""
    d, h, j = c.head_dim, c.heads, c.kv_heads
    heads = {h, j, h + j, h + 2 * j}
    groups = {h // j, c.norm_groups, c.hidden // c.norm_groups}
    for count in c.heads_per_layer:
        heads.update((count, count + j, count + 2 * j))
        groups.add(count // j)
    wide = set(range(0, c.input_width + 1, c.hidden)) | {c.input_width}  # where the vectors of a wide input begin
    if c.layer_width:
        wide.update({c.layers, c.full_width, c.full_width // 2, *(n * c.full_width for n in heads)})
        wide.update(n * c.layer_width for n in range(1, c.layers + 1))
    if c.places:
        wide.add(c.hidden + 4)
        if c.vectors_between:
            wide.update((2*c.hidden, 3*c.hidden, 4*c.hidden, 4*c.hidden + 4))
    parts = {n for turned in (c.turned, 2 * len(c.frequencies)) for n in (turned, turned // 2, d - turned)}
    if getattr(c, "latent", None):
        wide.update((c.latent.query or c.hidden, c.heads * c.latent.rank))
    if c.query_rank:  # the layers with a state have heads of their own width
        joined = c.linear_heads * c.linear_value
        wide.update((c.query_rank, c.kv_rank, c.heads * c.kv_rank, joined, 2 * joined))
    if c.conv_layers:
        wide.update((2 * c.hidden, 3 * c.hidden, c.conv_length, c.conv_length - 1))
    if c.mamba_heads:
        wide.update((c.mamba_heads, c.mamba_width, c.mamba_heads * c.mamba_width, c.state_size, c.mamba_width * c.state_size, c.channels))
        wide.update(c.mamba_state)
    if c.blocks:
        wide.update((c.groups, c.groups * c.state_size, c.mamba_heads * c.mamba_width // c.groups))
        if proof and c.mamba_heads:  # where the time steps begin in the joined input, and its width
            steps = c.mamba_heads * c.mamba_width + c.channels
            wide.update((steps, steps + c.mamba_heads))
    if c.blocks and c.mixture:
        m = c.mixture
        wide.update((c.shared_width, m.width, m.experts, m.chosen, m.chosen + m.inside, m.chosen + (-m.chosen % 4)))
        wide.update(range(m.experts, m.experts + m.inside + 1))
    if c.linear_heads:
        wide.update((c.linear_heads, c.linear_keys, c.linear_value, c.channels, 128 * c.linear_keys, 256 * c.linear_keys))
        wide.update(c.linear_heads * (c.linear_value + extra) for extra in range(3 if proof else 1))
    return heads | {n * d for n in heads} | groups | wide | parts | {c.hidden, c.ffn, 2 * c.ffn, c.vocab, d, d // 2, 2 * d, c.window}


def proof_sizes(c):
    """Include expert and compressed dimensions when deciding which lengths the proof can shorten."""
    sizes = other_sizes(c)
    if c.mixture:
        m = c.mixture
        sizes.update((m.width, m.padded, m.chosen, m.padded + m.inside, m.chosen + m.inside, c.shared_width, 2 * c.shared_width))
    return sizes


def free(c, start, taken=frozenset()):
    """The first number from `start` on that is no size of the model, neither itself nor times the query heads of a key head."""
    used = proof_sizes(c) | taken
    return next(n for n in range(start, 1 << 20) if not {n, n - 1, *(r * n for r in c.repeats)} & used)


def prompt_sizes(c, tokens):
    """Dimensions and offsets tied to this prompt, including those inside composite bodies."""
    found = {tokens, tokens - 1, *(r * tokens for r in c.repeats)}
    if c.linear_heads:
        # Counted positions, convolution history, flattened head norms, and
        # delta_block.chunks (the last group may be padded to a full block).
        width = min(64, 1 << (tokens - 1).bit_length())
        blocks = (tokens + width - 1) // width
        found.update((tokens + 1, tokens + c.conv_length - 2, tokens + c.conv_length - 1,
                      tokens * c.linear_heads, tokens * c.linear_keys, width, blocks, blocks * width))
        if c.parts:
            found.update((3 * tokens, 4 * tokens * c.linear_keys, 3 * tokens * c.linear_keys, 4 * tokens * c.linear_heads))
        if c.basis:
            found.update(tokens * n // c.basis for n in (c.hidden, c.ffn, c.heads * c.head_dim, c.linear_heads * c.linear_value))
    return found


def short_cache(c, tokens):
    """{slots: fewer slots}, Unsure where the length of the cache is another size as well. Slots have to stay outside a window. A table with a row
    for every position keeps its rows, for the positions stay those of the long cache."""
    if getattr(c, "dash", False) or getattr(c, "alibi", ""):
        # The block thresholds and the two position tables use absolute slots.
        return {}
    prompt, beside = prompt_sizes(c, tokens), tokens + 67
    if c.cache == getattr(c, "learned_positions", 0):
        return {}
    if c.cache <= c.window + (beside if c.linear_heads else 2 * beside):
        return {}
    short = free(c, c.window + beside, prompt)
    if short >= c.cache:
        return {}
    kind = Unsure if c.cache in proof_sizes(c) | prompt else int
    return {c.cache: kind(short)}


def short_sizes(c, tokens):
    """{size: smaller size} for the tokens of a prompt and the slots of the cache; without the tokens where they equal another size.

    The number of tokens also stands in a graph once for each query head that shares a key head, and as the place of the last token."""
    few = free(c, 11)
    if c.linear_heads or tokens <= SHORT or {tokens, tokens - 1, *(r * tokens for r in c.repeats)} & (proof_sizes(c) | {c.cache}):
        return short_cache(c, tokens)
    return {tokens: few, tokens - 1: few - 1, **{r * tokens: r * few for r in c.repeats}} | short_cache(c, few)


def holds_numbers(tensor):
    return tensor.place is not None and tensor.place[1] > 0


def window_constants(signature, c, lengths=None):
    """Find the window in Call.in_window: slots > reshape(input_pos) - window.

    Check the original operands before rename or a shorter cache can hide a wrong length or a wrong slot in the discarded tail.
    In particular a prompt length in place of the window would change along with the prompt. The window can also equal a head
    width or a row count. Only the scalar used by this subtraction may change. All layers that use a window share the mask.
    A prompt ending at the last cache omits that layer's attention.
    """
    name, ports = signature.name, signature.inputs
    t = ports["tokens"].shape[-1] if name == "verify" else 1 if name == "decode" else int(name.split("_")[1])
    if ports["input_pos"].shape != (t,) or ports["mask"].shape != (1, 1, t, c.cache):
        raise Refused(f"The positions or mask of {name} do not fit {t} tokens and {c.cache} slots.")
    for side in (ports, signature.outputs):
        for key, tensor in side.items():
            if key.startswith(("kv_cache_k_", "kv_cache_v_")):
                axis = 2 if key.startswith("kv_cache_k_") else 3
                slots = lengths.get(key) if lengths is not None else c.cache
                if slots is None:
                    raise Refused(f"The cache {key} of {name} has no input.")
                if len(tensor.shape) != 4 or tensor.shape[axis] != slots:
                    raise Refused(f"The cache {key} of {name} needs {slots} slots.")
    ops = signature.graph.operators
    made = {x: o for o in ops for x in o.outputs}
    widths = set()
    for op in ops:
        if op.kind != "GREATER" or op.inputs[0].type != "INT32":
            continue
        slots, before = op.inputs
        sub = made.get(before)
        if not sub or sub.kind != "SUB":
            continue
        at, width = sub.inputs
        position = made.get(at)
        if not position or position.kind != "RESHAPE" or position.inputs[0] is not ports["input_pos"]:
            continue
        shape = position.inputs[1]
        if at.shape != (1, 1, t, 1) or not holds_numbers(shape) or not np.array_equal(shape.values(), at.shape):
            raise Refused(f"The window of {name} needs {t} positions.")
        if slots.shape != (1, 1, 1, c.cache) or not holds_numbers(slots) or not np.array_equal(slots.values().ravel(), np.arange(c.cache)):
            raise Refused(f"The window of {name} needs the slots from 0 to {c.cache - 1}.")
        if width.shape != (1, 1, 1, 1) or width.type != "INT32" or not holds_numbers(width) or width.values().item() != c.window:
            raise Refused(f"The window of {name} must be {c.window} slots long.")
        widths.add(width)
    if not widths and ("logits" in signature.outputs or min(c.window_layers) < c.layers - 1):
        raise Refused(f"The graph {name} lacks the window of {c.window} slots.")
    return [width.index for width in widths]


class ProofLengths:
    """A new decoder can use a window large enough for the short prompt and its three preceding slots.
    Keep the original sizes for the last decode, for retries at full length and for other spellings of a window in old files."""

    def __init__(self, model, c, old):
        self.original = self.short = c
        self.windows = {}
        if old or not c.window:
            return
        width = free(c, SHORT + 4)
        if width < c.window < c.cache:
            self.short = replace(c, window=width)
        elif not short_cache(c, 1) and all(name == "decode" or int(name.split("_")[1]) <= SHORT for name in model.signature_names):
            return  # All trials use the original lengths.
        self.windows = {name: window_constants(model.signature(name), c) for name in model.signature_names}

    def apply(self, signature, sizes, decode=None):
        """Set the window after comparing prompt graphs. A padded prompt and its following decode share the same sizes."""
        if not sizes:
            return self.original
        c = self.short
        if c is not self.original:
            for call in (signature, decode) if decode else (signature,):
                for index in self.windows[call.name]:
                    call.graph.tensors[index].values = lambda: np.full((1, 1, 1, 1), c.window, np.int32)
        return replace(c, cache=sizes.get(c.cache, c.cache))


def rename(graph, other, tokens, others, few, kept=0, rotary_tail=False):
    """Gives a prompt graph for `tokens` tokens the length `few`. `other` is the graph of the same file for `others` tokens.

    Raises NotAlike where the graphs do not have the same operators, or differ in a number that does not go with the length."""

    counted = getattr(graph, "counted", {}) and getattr(other, "counted", {})

    def new(a, b):
        if a == b:
            return a
        if counted and a == tokens + 1 and b == others + 1:
            return few + 1  # The first position is repeated in front of the positions to compare neighbours.
        if kept and a - tokens == b - others and a - tokens in (kept - 1, kept):
            return few + a - tokens
        if a % tokens == 0 and a // tokens * others == b:
            return a // tokens * few
        if a == tokens - 1 and b == others - 1:
            return few - 1
        raise NotAlike

    def tensor(x, y):
        if (x is None) != (y is None):
            raise NotAlike
        if x is None or id(x) in seen:
            return
        seen[id(x)] = x
        if x.type != y.type or len(x.shape) != len(y.shape) or holds_numbers(x) != holds_numbers(y):
            raise NotAlike
        if (holds_numbers(x) and x.type in ("INT32", "FLOAT32") and len(x.shape) == 3 and x.shape[:2] == (1, tokens)
                and y.shape == (1, others, x.shape[-1]) and (x.shape[-1] <= 4 or (kept or rotary_tail) and x.type == "FLOAT32")):
            # Expert choices and the fixed tails of rotary tables repeat a row.
            a, b = x.values(), y.values()
            if not np.all(a == a[:, :1]) or not np.all(b == a[:, :1]):
                raise NotAlike
            x.values = lambda: a[:, :few]
        elif (kept and holds_numbers(x) and x.type == "FLOAT32" and x.shape == (1, tokens)
              and y.shape == (1, others) and np.array_equal(x.values()[0], np.arange(1, tokens + 1))
              and np.array_equal(y.values()[0], np.arange(1, others + 1))):
            row = x.values()[:, :few]
            x.values = lambda: row
        elif holds_numbers(x) and x.type in ("INT32", "INT64"):
            a, b = x.values(), y.values()
            if kept and a.shape == (tokens + kept, 1) and b.shape == (others + kept, 1):
                if not all(np.array_equal(z[:, 0], np.arange(len(z))) for z in (a, b)):
                    raise NotAlike
                a = b = a[: few + kept]
                x.values = lambda: a
            if a.shape != b.shape:
                raise NotAlike
            numbers = np.array([new(int(m), int(n)) for m, n in zip(a.reshape(-1), b.reshape(-1))], a.dtype).reshape(a.shape)
            x.values = lambda: numbers
        x.shape = tuple(new(m, n) for m, n in zip(x.shape, y.shape))
        if counted and holds_numbers(x) and x.type == "BOOL" and x.values().size == tokens:
            # The first position always counts. Check the entire flag in both graphs before taking its prefix.
            for flag, size in ((x, tokens), (y, others)):
                if not np.array_equal(flag.values().reshape(-1), np.arange(size) == 0):
                    raise NotAlike
            flag = x.values().reshape(-1)[:few].reshape(x.shape)
            x.values = lambda: flag

    def walk(a, b):
        if len(a.operators) != len(b.operators) or len(a.inputs) != len(b.inputs):
            raise NotAlike
        for x, y in zip(a.inputs, b.inputs):
            tensor(x, y)
        for o, p in zip(a.operators, b.operators):
            if o.kind != p.kind or len(o.inputs) != len(p.inputs) or len(o.outputs) != len(p.outputs):
                raise NotAlike
            for x, y in zip(o.inputs + o.outputs, p.inputs + p.outputs):
                tensor(x, y)
            if o.body is not None:
                walk(o.outputs[0].model.graph(o.body), p.outputs[0].model.graph(p.body))

    seen = {}
    walk(graph, other)


def without_doubles(config):
    """A cache whose length is no other size of the model. Many are 4,096 wide, and then the proof of the graph can not tell the two apart and has
    to run at full length, which takes ten times as long."""
    sizes = other_sizes(config, proof=False)
    if getattr(config, "sinks", False):
        # Sink attention has two cache widths. Keep both clear of fixed sizes.
        # The paired prompt graphs distinguish repeated query rows from slots.
        sizes |= {n - 1 for n in sizes}
    else:
        sizes |= {r * tokens for r in config.repeats for tokens in (64, 256, 1024)}
    return replace(config, cache=next((n for n in range(config.cache, 63, -64) if n not in sizes), config.cache))


def final_context(config, context, longest):
    """The context that the file gets, at most `longest`. Without --context it is no other size of the model. A size of the heads would hide a
    wrong shape from the check of the file, so it is never taken."""
    if context is None:
        config = without_doubles(config)
        if config.window >= config.cache:
            config = replace(config, window=0, window_layers=())
    taken = config.kv_heads, config.head_dim
    if config.cache not in taken:
        return config
    for n in (config.cache + 4, config.cache - 4, config.cache + 8, config.cache - 8):
        if 64 <= n <= longest and n not in taken:
            if context is None:
                return replace(config, cache=n)
            raise Unusable(f"The file check cannot distinguish context {context} from a model dimension. Take --context {n}.")
    raise Unusable("No context fits this model and its file check. Use a checkpoint that allows a longer context.")


def len_of(signature):
    """The number of tokens that a graph takes at once."""
    return signature.inputs["input_pos"].shape[0]


def proof_tokens(c, lengths):
    """The most tokens that a prompt graph may have in the proof, where no second graph shows which numbers go with its length."""
    return max(short_sizes(c, n).get(n, n) for n in lengths) if len(lengths) == 1 else SHORT


def with_own_sizes(attempt, sizes):
    """Runs attempt(sizes). A refusal only counts, and its words are only true of the file, when the graph had its own sizes."""
    try:
        return attempt(sizes)
    except Refused:
        if not sizes:
            raise
        return attempt({})

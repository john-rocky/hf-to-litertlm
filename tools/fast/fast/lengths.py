"""Long prompts and long caches made short for the proof, which saves nearly all of its time.

The number of tokens of a prompt graph, and the number of slots of the cache, only stand in the shapes and in the constants that hold
sizes. Where such a length has a value of its own it can be renamed everywhere (`short_sizes`). Where it equals another size of the
model, two prompt graphs of the same file tell the two apart: what differs between them is the length, what is equal is not (`rename`).
"""
import numpy as np

SHORT = 16  # prompts up to this length are run as they are


class NotAlike(Exception):
    """Two prompt graphs differ in more than their length."""


def other_sizes(c):
    """The sizes of a decoder that do not change with the length of a prompt or of the cache, and may stand in its shapes and constants."""
    d, h, j = c.head_dim, c.heads, c.kv_heads
    heads = {h, j, h + j, h + 2 * j}
    groups = {h // j, c.norm_groups, c.hidden // c.norm_groups}
    wide = set(range(0, c.input_width + 1, c.hidden)) | {c.input_width}  # where the vectors of a wide input begin
    return heads | {n * d for n in heads} | groups | wide | {c.hidden, c.ffn, 2 * c.ffn, c.vocab, d, d // 2, 2 * d, c.turned, c.turned // 2, d - c.turned}


def free(c, start, taken=frozenset()):
    """The first number from `start` on that is no size of the model, neither itself nor times the query heads of a key head."""
    group = c.heads // c.kv_heads
    return next(n for n in range(start, 1 << 20) if not {n, n - 1, group * n} & (other_sizes(c) | taken))


def short_cache(c, tokens):
    """{slots: fewer slots} where the length of the cache has a value of its own and no table has as many rows."""
    prompt = {tokens, tokens - 1, c.heads // c.kv_heads * tokens}  # the numbers that a prompt of this length puts into its graph
    if c.cache in other_sizes(c) | prompt or c.tables or c.cache <= 2 * tokens + 134:
        return {}
    return {c.cache: free(c, tokens + 67, prompt)}


def short_sizes(c, tokens):
    """{size: smaller size} for the tokens of a prompt and the slots of the cache; without the tokens where they equal another size.

    The number of tokens also stands in a graph once for each query head that shares a key head, and as the place of the last token."""
    group, few = c.heads // c.kv_heads, free(c, 11)
    if tokens <= SHORT or {tokens, tokens - 1, group * tokens} & (other_sizes(c) | {c.cache}):
        return short_cache(c, tokens)
    return {tokens: few, tokens - 1: few - 1, group * tokens: group * few} | short_cache(c, few)


def holds_numbers(tensor):
    return tensor.place is not None and tensor.place[1] > 0


def rename(graph, other, tokens, others, few):
    """Gives a prompt graph for `tokens` tokens the length `few`. `other` is the graph of the same file for `others` tokens.

    Raises NotAlike where the graphs do not have the same operators, or differ in a number that does not go with the length."""

    def new(a, b):
        if a == b:
            return a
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
        if holds_numbers(x) and x.type in ("INT32", "INT64"):
            a, b = x.values(), y.values()
            if a.shape != b.shape:
                raise NotAlike
            numbers = np.array([new(int(m), int(n)) for m, n in zip(a.reshape(-1), b.reshape(-1))], a.dtype).reshape(a.shape)
            x.values = lambda: numbers
        x.shape = tuple(new(m, n) for m, n in zip(x.shape, y.shape))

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

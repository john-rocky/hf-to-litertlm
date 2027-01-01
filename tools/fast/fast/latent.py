"""Attention in the coordinates of the compressed cache."""
from dataclasses import replace

import numpy as np

from .operators import heads_first, rms_norm


def settings(c):
    """The sizes of this attention, and the names of the matrices that make the queries and the rows of the cache.
    Ling keeps the names of its original, because its other layers have a q of their own."""
    return (c.compressed, "qb", "kva") if c.query_rank else (c, "q", "kv")


def project(call, x, name, with_q):
    g, t = call.g, call.t
    c, queries, rows = settings(call.c)
    a, d, r = c.latent, c.head_dim, c.turned
    unit = replace(call.c, norm_eps=1e-6)

    def norm(row, role):
        return rms_norm(g, row, g.weight(name + role, [g.shapes[row][-1]]), unit)

    def turn(row, n, normalize=False):
        first = g.slice(row, [0, 0, 0, 0], [1, n, t, a.rank])
        tail = g.slice(row, [0, 0, 0, a.rank], [1, n, t, r])
        if normalize:
            first = norm(first, "kn")
        if getattr(call.form, "kimi_cache", None) == "split":
            return first, call.turn(tail)
        return g.concat([first, call.turn(tail)], 3)

    call.q_has_scale = False
    q = None
    if with_q:
        z = norm(call.linear(x, name + "qa", a.query), "qn") if a.query else x
        q = turn(heads_first(g, call.linear(z, name + queries, c.heads * d), d), c.heads)
    kv = turn(g.reshape(call.linear(x, name + rows, d), [1, 1, t, d]), 1, True)
    if isinstance(kv, tuple):
        first, tail = kv
        value = g.reshape(first, [1, 1, a.rank, 1]) if t == 1 else g.transpose(first, [0, 1, 3, 2])
        return q, tail, value
    # The cache operator cannot take the very same tensor twice.
    row = g.reshape(kv, [1, t, d])
    key = g.reshape(row, [1, 1, t, d])
    value = g.reshape(row, [1, 1, t, d]) if call.form.cache == "operator" else call.laid_out(row)
    return q, key, value


def split_attention(call, q, k, v, gate):
    """The latent coordinates serve both score and value products."""
    from .delta_block import times

    g, c, t = call.g, call.c, call.t
    def rows(x):
        return call.scaled(g.reshape(x, [1, 1, c.heads * t, g.shapes[x][-1]]), call.q_scale)

    plain, tail = map(rows, q)
    scores = g.add(times(g, plain, v), g.product(tail, k))
    if False not in call.allowed:
        call.allowed[False] = call.allowed_slots(False)
    y = g.product(g.softmax(g.add(scores, call.allowed[False])), v)
    if t > 1:
        y = g.transpose(g.reshape(y, [1, c.heads, t, c.kv_rank]), [0, 2, 1, 3])
    return g.reshape(call.gated(y, gate), [1, t, c.heads * c.kv_rank])


def value_attention(call, q, k, v, gate):
    """Keep heads separate so they can share the mask and both cache views."""
    g, c, t = call.g, call.c, call.t
    scores = g.product(call.scaled(q, call.q_scale), k)
    weights = g.softmax(g.add(scores, call.mask))
    values = g.slice(v, [0] * 4, [1, 1, c.kv_rank, c.cache])
    y = g.transpose(g.product(weights, values), [0, 2, 1, 3])
    return g.reshape(call.gated(y, gate), [1, t, c.heads * c.kv_rank])


def contents(call, y):
    if getattr(call.form, "kimi_cache", None) == "split" or getattr(call.form, "kimi_values", None) == "latent":
        return y
    g, c, t = call.g, settings(call.c)[0], call.t
    rank = c.latent.rank
    heads = g.reshape(y, [1, t, c.heads, c.head_dim])
    part = g.slice(heads, [0, 0, 0, 0], [1, t, c.heads, rank])
    return g.reshape(part, [1, t, c.heads * rank])


def plain(c, weight, x, prefix, waves):
    from .reference import arrays, norm, turn

    c, queries, rows = settings(c)
    rank, xp = c.latent.rank, arrays(x)

    def unit(row, role):
        return norm(row, weight(prefix + role), float(np.float32(1e-6)))

    z = unit(weight(prefix + "qa").times(x), "qn") if c.latent.query else x
    q = weight(prefix + queries).times(z).reshape(*x.shape[:-1], c.heads, c.head_dim).swapaxes(-3, -2)
    kv = weight(prefix + rows).times(x)
    key = xp.concatenate([unit(kv[..., :rank], "kn"), turn(kv[..., rank:], *waves)], axis=-1)[..., None, :, :]
    return xp.concatenate([q[..., :rank], turn(q[..., rank:], *waves)], axis=-1), key, key

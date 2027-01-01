"""Read the source projections by head. Only the requested output rows live in memory."""
import numpy as np


def sources(c):
    a, n, h, r = c.latent, c.heads, c.hidden, c.turned
    raw = dict(kv=(a.rank + r, h), kn=(a.rank,), kb=(n * (a.plain + a.value), a.rank),
               o=(h, n * a.value))
    if a.query:
        return raw | dict(qa=(a.query, h), qn=(a.query,), qb=(n * (a.plain + r), a.query))
    return raw | dict(q=(n * (a.plain + r), h))


def stored(c):
    """The matrices as the file holds them, once `fold` has put the expansion into q and o."""
    a = c.latent
    made = dict(kv=(c.head_dim, c.hidden), q=(c.heads * c.head_dim, a.query or c.hidden), o=(c.hidden, c.heads * a.rank))
    return made | (dict(qa=(a.query, c.hidden)) if a.query else {})


def order(c):
    r = c.turned
    return np.arange(r).reshape(-1, 2).T.ravel() if c.latent.interleave else np.arange(r)


class Projection:
    def __init__(self, c, role, source, expansion=None):
        self.c, self.role, self.source, self.expansion = c, role, source, expansion
        self.name, self.path = source.name, source.path
        self.shape = stored(c)[role]

    def rows(self, start, count):
        c, a = self.c, self.c.latent
        rank, d, p, v = a.rank, c.head_dim, a.plain, a.value
        if self.role == "kv":
            x = self.source.rows(0, d)
            x[rank:] = x[rank + order(c)]
            return x[start:start + count]
        result = np.empty((count, self.shape[1]), "<f4")
        if self.role == "o":
            out = self.source.rows(start, count).astype("f8")
            for i in range(c.heads):
                values = self.expansion.rows(i * (p + v) + p, v)
                result[:, i*rank:(i+1)*rank] = out[:, i*v:(i+1)*v] @ values.astype("f8")
            return result
        for i in range(start // d, (start + count + d - 1) // d):
            q = self.source.rows(i * (p + c.turned), p + c.turned)
            keys = self.expansion.rows(i * (p + v), p)
            folded = np.concatenate((keys.astype("f8").T @ q[:p].astype("f8"), q[p + order(c)]))
            lo, hi = max(i*d, start), min((i+1)*d, start + count)
            result[lo-start:hi-start] = folded[lo-i*d:hi-i*d]
        return result


def fold(c, weights):
    for i in range(c.layers):
        prefix = f"{i}."
        expansion = weights.pop(prefix + "kb")
        q = weights.pop(prefix + ("qb" if c.latent.query else "q"))
        weights[prefix + "q"] = Projection(c, "q", q, expansion)
        for part in ("o", "kv"):
            weights[prefix + part] = Projection(c, part, weights[prefix + part], expansion)

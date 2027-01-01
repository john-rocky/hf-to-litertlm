"""Full-sequence oracle for the small hybrid decoders. No cached input or hashed lookups."""
import numpy as np

from .graph import frequencies
from .reference import norm, turn


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def probabilities(x):
    y = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return y / y.sum(-1, keepdims=True)


def memory(c, w, ids, pos, keys):
    history = [ids] + [np.where(pos >= i, np.roll(ids, i), 0) for i in (1, 2)]
    if c.erase:
        a, b, z = [w["embed"][x] @ w[f"factor{j}"].T for j, x in enumerate(reversed(history))]
        fallback = (b * z * w["absorb"], a * b * z)
    code = ids.copy()
    result = 0
    for i, word in enumerate(("bigram", "trigram")):
        code += c.vocab ** (i + 1) * history[i + 1]
        bank = keys[word]
        at = np.minimum(np.searchsorted(bank, code), len(bank) - 1)
        rows = np.where(bank[at] == code, at + 1, 0)
        x = w[word][rows]
        if c.erase:
            x += (rows == 0)[:, None] * w["miss_scale"][i] * norm(fallback[i], 1, 1e-6)
            x[pos <= i] = 0
        result += x @ w[f"out{i + 2}"].T
    return result


def decode(c, w, tokens, keys, limits=None, *, head=None):
    """Return all logits and the live rows of every state after this prefix."""
    ids = np.asarray(tokens, dtype="i8")
    n, h, d = len(ids), c.linear_heads, c.linear_value
    index = np.arange(n)
    start = np.zeros(n, dtype=int)
    if c.lexical:
        start[1:] = np.maximum.accumulate(np.where(ids[:-1] == c.eos, index[1:], 0))
    pos = index - start
    can = (index[None] >= start[:, None]) & np.tri(n, dtype=bool)
    angles = (pos if c.erase else index).astype("f4")[:, None] * frequencies(c.theta, c.turned or c.head_dim)
    waves = np.cos(angles), np.sin(angles)
    hidden = w["embed"][ids]
    cache, first = {}, {}
    if c.lexical:
        sources = [hidden, memory(c, w, ids, pos, keys)]
        partial = None

    def route(j):
        values = np.stack(sources + ([] if partial is None else [partial]), axis=1)
        logits = norm(values, 1, 1e-6 if c.erase else c.norm_eps) @ w["depth"][j]
        return (values * probabilities(logits)[..., None]).sum(1)

    for step, i in enumerate(c.visits):
        if head is not None:
            cache.clear()
        p, norms = f"{i}.", c.norms(step)
        if c.lexical:
            if step and step % c.group == 0:
                sources.append(partial)
                partial = None
            hidden = route(step * 2)
        x = norm(hidden, w[norms + "in_norm"], c.norm_eps)
        recurrent = step in c.conv_layers

        def project(role):
            return x @ w[p + role].T

        def mix(y):
            first.setdefault(recurrent, y)
            if p + "first" not in w:
                return y
            return (y * w[p + "current"][:, None] + first[recurrent] * w[p + "first"][:, None])

        if recurrent:
            signals = np.concatenate([project(r) for r in "qkv"], axis=1)
            history = np.pad(signals, ((3, 0), (0, 0)))
            saved = history[-3:]
            if not step and c.lexical:
                info = np.pad(np.stack([ids, start, ids, start], axis=1), ((3, 0), (0, 0)))
                saved = np.concatenate([saved, info[-3:]], 1)
            taps = [w[p + f"tap{j}"] for j in range(4)] if c.lexical else w[p + "filter"].reshape(4, -1)
            conv = sum(history[j:j + n] * tap * (pos >= 3-j)[:, None] for j, tap in enumerate(taps))
            q, k, v = (conv * sigmoid(conv)).reshape(n, 3, h, d).transpose(1, 0, 2, 3)
            for y in (q, k):
                square = (y * y).sum(-1, keepdims=True)
                y /= np.sqrt(square + 1e-6) if c.lexical else np.maximum(np.sqrt(square), 1e-6)
            if c.lexical:
                def low(role):
                    return project(role + "0") @ w[p + role + "1"].T

                q *= d ** -.5
                if c.erase:
                    q *= w[p + "gain"].reshape(h, d)
                a = low("f")
                erase = sigmoid(low("erase") if c.erase else project("erase")).reshape(n, h, d)
                value = v * sigmoid(project("write")).reshape(n, h, d)
                gate = sigmoid(low("g") + w[p + "g_bias"])
            else:
                value = mix(v)
                a = project("a")
                beta = 2 * sigmoid(project("b") + w[p + "beta_bias"])
                gate = project("z") * sigmoid(project("z"))
            log = np.logaddexp(0., a + w[p + "a_bias"]).reshape(n, h, -1) * w[p + "rate"][:, None]
            if c.lexical:
                log = np.maximum(log, -20)
            state = np.zeros((h, d, d), dtype=x.dtype)
            output = []
            for j in range(n):
                if not pos[j]:
                    state.fill(0)
                state *= np.exp(log[j])[:, :, None]
                key, add = k[j], value[j]
                if c.erase:
                    key = key * np.sqrt(erase[j])
                    read = key
                elif c.lexical:
                    read = key * erase[j]
                else:
                    read = key
                diff = add - np.einsum("hi,hij->hj", read, state)
                if not c.lexical:
                    diff *= beta[j, :, None]
                state += np.einsum("hi,hj->hij", key, diff)
                if c.erase:
                    residual = (k[j] - key) * np.sqrt(-np.expm1(2 * log[j]))
                    state += np.einsum("hi,hj->hij", residual, add)
                output.append(np.einsum("hi,hij->hj", q[j], state))
            conv_port, matrix_port = c.states(step)
            cache[conv_port], cache[matrix_port] = saved[None], state[None]
            y = norm(np.stack(output), w[p + "out_norm"], c.output_eps).reshape(n, -1) * gate
        else:
            def rotated(role):
                y = norm(project(role).reshape(n, -1, c.head_dim), w[p + role + "n"], c.norm_eps)
                return turn(y.transpose(1, 0, 2), *waves)

            q, k = rotated("q"), rotated("k")
            v = mix(project("v").reshape(n, -1, c.head_dim)).transpose(1, 0, 2)
            cache[f"kv_cache_k_{step}"] = k[None]
            cache[f"kv_cache_v_{step}"] = v.transpose(0, 2, 1)[None]
            repeat = c.heads // c.kv_heads
            scores = (q @ np.repeat(k, repeat, 0).swapaxes(1, 2)) * c.q_scale
            if limits is not None:
                limits.append(float(scores[:, can].min()))
            prob = probabilities(np.where(can, scores, -np.inf))
            y = (prob @ np.repeat(v, repeat, 0)).transpose(1, 0, 2).reshape(n, -1) * sigmoid(project("channel_gate"))
        y = y @ w[p + "o"].T
        if c.lexical:
            partial = y if partial is None else partial + y
            hidden = route(2 * step + 1)
        else:
            hidden += y
        x = norm(hidden, w[norms + "post_norm"], c.norm_eps)
        gate = project("gate")
        out = (gate * sigmoid(gate) * project("up")) @ w[p + "down"].T
        if c.lexical:
            partial += out
        else:
            hidden += out
    last = route(2 * c.layers) if c.lexical else hidden
    inputs = norm(last, w["norm"], c.norm_eps)
    return (head.times(inputs) if head is not None else inputs @ w["head"].T), cache


def keys_of(original):
    return {word: original.vectors[word + "_index"].keys for word in ("bigram", "trigram") if word in original.weights}


def vectors(original):
    return {name: v.data if hasattr(v, "data") else np.frombuffer(v.codes(0, 1), "<f4") for name, v in original.vectors.items()}


def numbers(original):
    w = {name: v.rows(0, v.shape[0]) for name, v in original.weights.items() if name != "head"}
    return w | {"head": w["embed"]} | vectors(original)


class Rows:
    """Read only the lookups and current projection while sampling the head."""
    def __init__(self, weight):
        self.weight = weight

    def __getitem__(self, ids):
        return np.concatenate([self.weight.rows(int(i), 1) for i in ids])

    @property
    def T(self):
        return self.weight.rows(0, self.weight.shape[0]).T


def original_scores(original, tokens, *, head=None):
    w = numbers(original) if head is None else {name: Rows(v) for name, v in original.weights.items()} | vectors(original)
    return decode(original.config, w, tokens, keys_of(original), head=head)[0]

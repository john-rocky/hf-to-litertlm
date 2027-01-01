"""The look-ahead layer in numpy, with all pairs in front of it and no caches."""
import numpy as np

from .reference import norm, rotations, turn


def pair(d, weight, vectors, states, again=False, see=lambda name, x: x):
    x = see("embedding", vectors) * float(np.float32(d.table_scale))
    x = norm(x, 1, float(np.float32(d.config.norm_eps)))
    name = "look.h2" if again else "look.h"
    e = see("look.e", weight("look.e").times(see("embedding norm", x)))
    return see("look.input", e + see(name, weight(name).times(states)))


def layer(c, weight, rows, last=False, state=1, see=lambda name, x: x, waves=None):
    """Return the normalized states and the keys and values of the pairs. Only the last query is needed to draft."""
    epsilon = float(np.float32(c.norm_eps))
    unit = lambda x: norm(x, 1, epsilon)

    def times(part, x):
        y = weight("look." + part).times(x)
        return see("look." + part, y * state if part in ("o", "down") else y)

    x = see("look.in_norm", unit(rows))
    if waves is None:
        waves = tuple(y.astype(rows.dtype) for y in rotations(c, None, np.arange(len(rows)))[1])

    def heads(name):
        y = times(name, x).reshape(len(rows), -1, c.head_dim).swapaxes(0, 1)
        if name == "v":
            return y
        return see("look." + name + "n", turn(norm(y, weight("look." + name + "n"), epsilon), *waves))

    q, k, v = map(heads, "qkv")
    if last:
        rows, x, q = rows[-1:], x[-1:], q[:, -1:]
    keys, values = (np.repeat(y, c.heads // c.kv_heads, axis=0) for y in (k, v))
    scores = see("look.query", q * float(np.float32(c.q_scale))) @ keys.swapaxes(1, 2)
    if last:
        see("look.attention_scores", scores)
    if not last:
        scores[:, *np.triu_indices(len(rows), 1)] = -np.inf
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    mix = ((scores / scores.sum(-1, keepdims=True)) @ values).swapaxes(0, 1).reshape(len(rows), -1)
    gated = see("look.gated", mix / (1 + np.exp(-times("channel_gate", x))))
    rows = rows + times("o", gated)
    see("look.attention", mix)
    x = see("look.post_norm", unit(see("look.middle", rows)))
    gate = times("gate", x)
    product = see("look.product", gate / (1 + np.exp(-gate)) * times("up", x))
    feed = times("down", product)
    if c.mixture:
        inputs = x * weight("look.post_norm")
        gate = weight("look.shared_gate")
        score = gate.times(inputs) if hasattr(gate, "times") else inputs @ gate[:, None]
        feed = feed / (1 + np.exp(-score)) + see("look.routed", weight("look.moe")(inputs))
    end = see("look.output", rows + feed)
    return see("look.last_norm", unit(end)), k, v


def choose(d, weights, state, see=lambda name, x: x):
    low = see("look.small_in", weights("look.small_in").times(state))
    scores = see("look.small_out", weights("look.small_out").times(low))
    # Read each residue class independently of the graph's slices and reshapes.
    flat, at, ids = scores.ravel(), 0, []
    for group in range(d.groups):
        words = range(group, d.config.vocab, d.groups)
        ids.append(words[flat[at:at + len(words)].argmax()])
        at += len(words)
    ids = np.asarray(ids)
    vectors = see("look.candidates", weights(d.table).take(ids))
    back = see("look.back", weights("look.back").times(state))
    true = vectors @ see("look.head", state + back)[0]
    return scores, ids, see("look.true", true)

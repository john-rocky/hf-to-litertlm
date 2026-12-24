"""The decoder that a Config describes, written out in numpy, one plain line for each step.

It is the measure for the graphs: an old graph is understood when it gives the same numbers as this with the same stand-in weights,
and a new graph is right when it does so too.
"""
import numpy as np

from .errors import Refused
from .graph import frequencies


def norm(x, gain, epsilon, groups=1, by_sum=False):
    """RMS norm. `by_sum`: the graph multiplies the sum of the squares by 1 / n, and it holds 1 / n in 32 bits."""
    parts = x.reshape(*x.shape[:-1], groups, -1)
    squares = parts * parts
    mean = squares.sum(-1, keepdims=True) * float(np.float32(1 / parts.shape[-1])) if by_sum else squares.mean(-1, keepdims=True)
    return (parts / np.sqrt(mean + epsilon)).reshape(x.shape) * gain


def turn(x, cosine, sine):
    """Rotary positions on [heads, tokens, width]. With cosine and sine of n pairs, number i of a head is paired with number i + n, and
    the numbers from 2 n on stay as they are."""
    if cosine.shape[-1] == x.shape[-1]:  # one number for each of both halves
        a, b = np.split(x, 2, axis=-1)
        return x * cosine + np.concatenate([-b, a], axis=-1) * sine
    n = cosine.shape[-1]
    a, b, rest = x[..., :n], x[..., n : 2 * n], x[..., 2 * n :]
    return np.concatenate([a * cosine - b * sine, b * cosine + a * sine, rest], axis=-1)


def rotations(c, weight, positions, in_32_bits=False):
    """Two pairs (cosine, sine) for these positions: by theta, and for the layers that turn by numbers of their own.

    `in_32_bits`: the angle is rounded once, as a graph rounds it. At position 32,767 that moves a head by up to 0.002."""

    def computed(row, factor):
        angle = positions[:, None].astype(np.float64) * np.asarray(row, np.float64)
        angle = angle.astype(np.float32).astype(np.float64) if in_32_bits else angle
        return np.cos(angle) * factor, np.sin(angle) * factor

    width = c.turned or c.head_dim
    by_theta = computed(frequencies(c.theta, width), 1.0)
    if c.tables:  # these numbers hold the factor already
        tables = [weight(n) for n in ("cos", "sin")]
        if positions.max() >= len(tables[0]):
            raise Refused(f"The table for the rotation of the heads ends at position {len(tables[0])}, before the end of the context.")
        return by_theta, tuple(t[positions][:, : width // 2] for t in tables)
    return by_theta, computed(c.frequencies, c.rope_gain) if c.frequencies else by_theta


def decoder(config, weight, h, positions, slots, allowed, keys, values, hidden=-np.inf, given=None, between=None, in_32_bits=False):
    """Yields (k, v) of every layer, the numbers that go into the cache, and at last the scores of the next token.

    weight(name)  the stand-in of a matrix, or the numbers of a gain
    h             [tokens, hidden]
    slots         where in the cache the tokens go
    allowed       [tokens, cache], true where a slot may be read
    keys, values  keys(layer, q) and values(layer) give [key heads, cache, width], what the cache holds before. q [heads, tokens, width] is what the
                  scores are made with
    hidden        the score of a slot that may not be read
    given         cosine and sine [tokens, width] where the Config says that they come from outside
    between       {layer: [tokens, hidden]}, what is added to the hidden state behind a layer
    in_32_bits    see rotations
    """
    c, t = config, len(positions)
    epsilon = float(np.float32(c.norm_eps))
    unit = lambda x, name, groups=1: norm(x, weight(name), epsilon, groups, c.mean_by_sum)
    by_theta, by_own = rotations(c, weight, positions, in_32_bits)
    heads = lambda x, n: x.reshape(t, n, c.head_dim).swapaxes(0, 1)
    h = h * c.embed_scale
    for layer in range(c.layers):
        p = f"{layer}."
        x = h if c.norms_behind else unit(h, p + "in_norm", c.norm_groups)
        row = lambda n: weight(p + n).times(x) + (weight(p + n + "_bias") if c.qkv_bias else 0.0)
        q, k, v = heads(row("q"), c.heads), heads(row("k"), c.kv_heads), heads(row("v"), c.kv_heads)
        if c.qk_norm == "whole":  # over all heads at once
            q, k = (heads(unit(x.swapaxes(0, 1).reshape(t, -1), p + n), len(x)) for x, n in ((q, "qn"), (k, "kn")))
        if c.qk_norm == "before":
            q, k = unit(q, p + "qn"), unit(k, p + "kn")
        if layer not in c.unrotated:
            waves = given if c.given_rotation else by_own if not c.frequency_layers or layer in c.frequency_layers else by_theta
            q, k = turn(q, *waves), turn(k, *waves)
        if c.qk_norm == "after":
            q, k = unit(q, p + "qn"), unit(k, p + "kn")
        yield k, v
        scale = c.unrotated_q_scale or c.q_scale if layer in c.unrotated else c.q_scale
        all_k, all_v = keys(layer, q * scale), values(layer)
        all_k[:, slots], all_v[:, slots] = k, v
        share = c.heads // c.kv_heads
        scores = q * scale @ np.repeat(all_k, share, axis=0).swapaxes(1, 2)
        scores = np.where(allowed, scores, hidden)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        a = scores / scores.sum(-1, keepdims=True) @ np.repeat(all_v, share, axis=0)
        a = weight(p + "o").times(a.swapaxes(0, 1).reshape(t, -1))
        h = h + (unit(a, p + "attn_post_norm") if c.norms_behind else a)
        x = h if c.norms_behind else unit(h, p + "post_norm", c.norm_groups)
        gate = weight(p + "gate").times(x)
        a = weight(p + "down").times(gate / (1 + np.exp(-gate)) * weight(p + "up").times(x))
        h = h + (unit(a, p + "ffn_post_norm") if c.norms_behind else a)
        if layer in c.norms_between:
            h = unit(h, "norm", c.norm_groups)
        if layer in c.vectors_between:
            h = h + between[layer]
    yield weight("head").times(unit(h, "norm", c.norm_groups)) * c.logit_scale

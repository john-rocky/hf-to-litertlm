"""The operators for which the GPU paths have kernels of their own, each with a body that computes the same thing.

Every function adds one operator to the graph `g` and returns the tensor, or the tensors, that hold the result. A GPU goes by the
name and the attributes of an operator and never reads its body. The body is what runs where no kernel for the name exists, on a
CPU for instance. It follows the arithmetic of the file that a model comes from, so that a CPU gives the same bits as before.

Letters in the shapes: T tokens, H query heads, J key heads, D numbers a head, C slots in the cache. `c` is the Config.
"""
import math

import numpy as np

from .graph import BOOL, INT32, OP, filled, frequencies, single, tfl
from .rotation import partial

# `odml.qkv_norm_rope` always puts a norm on q and k: x * gain / sqrt(mean(x^2) + epsilon). With epsilon = PASS^2, far above any
# mean square of a real model, the norm does nothing but multiply by gain / PASS. 16 bits hold PASS exactly.
PASS = 36928.0

# What a slot that must not be seen gets for a score, so that the softmax gives it nothing. Some heads of Qwen 2.5 have true scores below
# -10,000, the number that many graphs and the kernels of LiteRT's GPU delegate take for it.
HIDDEN = -1e30  # in the body of an operator, which only a CPU reads
# In the graph itself, where a GPU reads it: the lowest number of 16 bits. A lower one is minus infinity there, and the softmax of a row that may
# see no slot, as the runtime puts them behind a short prompt, is no number, unless the program asks the GPU to cap infinities.
HIDDEN_16 = -65504.0


# The order of the axes


def heads_last(g, x, width):
    """[1, T, n D] to [1, T, n, D]. What is cut into heads already stays as it is."""
    s = g.shapes[x]
    return x if len(s) == 4 else g.reshape(x, [1, s[1], s[2] // width, width])


def heads_first(g, x, width):
    """[1, T, n D] or [1, T, n, D] to [1, n, T, D]. For one token that is a single reshape."""
    _, t, *rest = g.shapes[x]
    if t == 1:
        return g.reshape(x, [1, math.prod(rest) // width, 1, width])
    return g.transpose(heads_last(g, x, width), [0, 2, 1, 3])


def time_first(g, x):
    """[1, n, T, D] to [1, T, n, D]."""
    _, n, t, width = g.shapes[x]
    return g.reshape(x, [1, 1, n, width]) if t == 1 else g.transpose(x, [0, 2, 1, 3])


# Norms


def unit(g, x, epsilon, keep=False, by_sum=False):
    """x / sqrt(mean(x^2) + epsilon), the mean over the last axis. `by_sum`: the mean is the sum times 1 / n."""
    s = g.shapes[x]
    short = s[:-1] + [1]
    scalar = short if keep else ()
    options = filled(tfl.ReducerOptionsT(), keepDims=keep)
    mean = g.op(OP.SUM if by_sum else OP.MEAN, [g.multiply(x, x), g.integers([len(s) - 1])], short if keep else s[:-1], options=options)
    if by_sum:
        mean = g.multiply(mean, g.number(np.float32(1) / np.float32(s[-1]), scalar))
    mean = g.add(mean, g.number(epsilon, scalar))
    return g.multiply(x, g.each(OP.RSQRT, mean if keep else g.reshape(mean, short)))


def layer_norm(g, x, gain, epsilon, epsilon_shape=()):
    """A norm that takes the mean away first: y * gain / sqrt(mean(y^2) + epsilon) with y = x - mean(x), over the last axis. It needs no operator of its
    own: a GPU finds these eight in this order and makes one kernel of all but the gain, with its sums in 32 bits, see `norms` in contract.py."""
    s = g.shapes[x]
    mean = lambda y: g.op(OP.MEAN, [y, g.integers([len(s) - 1])], s[:-1] + [1], options=filled(tfl.ReducerOptionsT(), keepDims=True))
    y = g.subtract(x, mean(x))
    root = g.each(OP.RSQRT, g.add(mean(g.multiply(y, y)), g.number(epsilon, epsilon_shape)))
    return g.multiply(g.multiply(y, root), gain)


def rms_norm(g, x, gain, c, *, epsilon=None):
    epsilon = c.norm_eps if epsilon is None else epsilon
    one_token = len(g.shapes[x]) <= 3 and g.shapes[x][1] == 1

    def body(b, x, gain):
        return [b.multiply(unit(b, x, epsilon, one_token, c.mean_by_sum), gain)]

    return g.composite("odml.rms_norm", [x, gain], [g.shapes[x]], {"epsilon": single(epsilon)}, body)[0]


# Rotary positions


def timescales(c, rotated=True):
    """With a proportion of 0 the kernels leave q and k as they are."""
    turn = partial(c.frequencies) if c.frequencies and not c.frequency_layers else None
    proportion = turn[1] if turn else 1.0
    return {"min_timescale": 1.0, "max_timescale": single(c.max_timescale), "proportion": proportion if rotated else 0.0}


def turned_width(c, stretched=False):
    """How many numbers of a head the positions turn, the first ones. The others pass as they are. The `stretched` layers, which turn by frequencies
    of their own, may turn another part than the layers that go by theta."""
    return 2 * len(c.frequencies) if stretched and c.frequencies else c.turned or c.head_dim


def own_frequencies(c):
    """The frequencies of the layers that turn by theta: the numbers of the file, where it holds them, for they differ from the formula in
    the last digit. In a model where only some layers are stretched the numbers belong to those."""
    return c.frequencies if c.frequencies and not c.frequency_layers else frequencies(c.theta, turned_width(c))


def phase(g, positions, c):
    """Cosine and sine [1, T, n] of position * frequency for the n pairs that turn. The product is taken in 32 bits from the whole position."""
    t, half = g.shapes[positions][1], turned_width(c) // 2
    if c.tables:
        rows = g.reshape(positions, [t])
        parts = (g.gather(g.weight(name, [c.cache, 2 * half]), rows) for name in ("cos", "sin"))
        return tuple(g.reshape(g.slice(x, [0, 0], [t, half]), [1, t, half]) for x in parts)
    p = g.cast(g.reshape(positions, [1, t, 1]))
    angle = g.op(OP.MUL, [p, g.constant(own_frequencies(c), [1, 1, half])], [1, t, half])
    return g.each(OP.COS, angle), g.each(OP.SIN, angle)


def turn(g, x, positions, c, waves=None):
    """Turns x [1, n, T, D] by its positions [1, T], all numbers of it. `waves`: their cosine and sine, where the caller has them."""
    t, half = g.shapes[positions][1], turned_width(c) // 2
    cosine, sine = waves or phase(g, positions, c)
    if t > 1:
        cosine, sine = g.reshape(cosine, [1, t, 1, half]), g.reshape(sine, [1, t, 1, half])
    x = time_first(g, x)
    part = g.shapes[x][:3] + [half]
    a, b = g.slice(x, [0, 0, 0, 0], part), g.slice(x, [0, 0, 0, half], part)
    first = g.subtract(g.multiply(a, cosine), g.multiply(b, sine))
    second = g.multiply(b, cosine)
    second = g.add(second, g.multiply(a, sine))
    return heads_first(g, g.concat([first, second], 3), 2 * half)


def rope(g, x, positions, c):
    return g.composite("odml.rope", [x, positions], [g.shapes[x]], timescales(c), lambda b, x, p: [turn(b, x, p, c)])[0]


def cut(g, row, c, with_q=True):
    """The joined row [1, T, (H + 2 J) D] as q, k and v; q is None where nothing reads it."""
    t, d, by_head = g.shapes[row][1], c.head_dim, c.split == "heads" and c.qk_norm != "whole"
    if by_head:
        row = g.reshape(row, [1, t, c.heads + 2 * c.kv_heads, d])
    parts = []
    for at, n in ((0, c.heads), (c.heads, c.kv_heads), (c.heads + c.kv_heads, c.kv_heads)):
        if at == 0 and not with_q:
            parts.append(None)
        elif by_head:
            parts.append(g.slice(row, [0, 0, at, 0], [1, t, n, d]))
        else:
            parts.append(g.slice(row, [0, 0, at * d], [1, t, n * d]))
    return parts


def qkv_norm_rope(g, row, positions, c, q_scale, rotated, gains, *, query_only=False):
    """Cuts the joined row into q, k and v with their heads first, puts a norm with a gain on q and k, and turns them.

    A model without norms on q and k: the norm lets the numbers pass, and the scale of q sits in its gain.
    A model with such norms in front of the rotation: `gains` are the two gains, and q leaves the operator without its scale.
    A model with such norms behind the rotation: a rotation keeps the mean square, so the operator may divide first. The gains are
    ones here, and the caller multiplies by the real ones: they differ between the two halves of a turned pair."""
    t, h, j, d = g.shapes[row][1], c.heads, c.kv_heads, c.head_dim
    if query_only:
        j = 0
    if c.qk_norm == "none":
        gains = np.float32(PASS) * np.float32([q_scale, 1])
        if c.passing_norm:  # the body multiplies by them too, and the old file holds them in 16 bits
            gains = gains.astype("f2").astype("f4")
        gains = [g.constant(np.full(d, x), [d]) for x in gains]
    elif c.qk_norm == "after":
        gains = [g.constant(np.ones(d), [d], shared=False) for _ in range(2)]
    epsilon = PASS * PASS if c.qk_norm == "none" else single(c.norm_eps)
    attributes = {**timescales(c, rotated), "num_heads": h, "num_kv_heads": j, "head_dim": d, "epsilon": epsilon, "has_v_norm": bool(c.layer_width and j)}

    def body(b, row, positions, *gains):
        if query_only:
            q = rms_norm(b, heads_first(b, row, d), gains[0], c)
            return [turn(b, q, positions, c)]
        q, k, v = cut(b, row, c)
        pair = []
        for x, gain in zip((q, k), gains):
            x = heads_first(b, x, d)
            if c.qk_norm == "before":
                x = rms_norm(b, x, gain, c)
            elif c.qk_norm == "none" and c.passing_norm:
                x = b.multiply(unit(b, x, epsilon), gain)
            pair.append(turn(b, x, positions, c) if rotated else x)
        if c.qk_norm == "after":
            pair = [unit(b, x, c.norm_eps, by_sum=c.mean_by_sum) for x in pair]
        v = heads_first(b, v, d)
        if c.layer_width:
            v = unit(b, v, c.norm_eps)
        if c.qk_norm == "none" and not c.passing_norm and q_scale != 1:
            pair[0] = b.multiply(pair[0], b.number(q_scale))
        return [*pair, v]

    shapes = [[1, h, t, d], [1, j, t, d], [1, j, t, d]]
    if query_only:
        shapes = shapes[:1]
    return g.composite("odml.qkv_norm_rope", [row, positions, *gains], shapes, attributes, body)


# Cache and attention


def write_cache(b, old, new, at):
    steps = b.sub.tensors[old].quantization.scale
    if not steps:
        return b.update(old, new, at)
    codes = b.cache_scale(b.each(OP.QUANTIZE, new), steps[0])
    return b.cache_scale(b.update(old, codes, at), steps[0])


def padded_bytes(b, old, new, at, live, axis):
    """Keep the original slot numbers when the last prompt runs past the cache."""
    shape = b.shapes[old]
    step = b.sub.tensors[old].quantization.scale[0]
    extra = shape.copy()
    extra[axis] = b.shapes[new][axis] - 1
    tail = b.cache_scale(b.slice(old, [0] * 4, extra), step)
    room = b.cache_scale(b.concat([old, tail], axis), step)
    written = write_cache(b, room, new, at)
    prefix = b.cache_scale(b.slice(written, [0] * 4, shape), step)
    mask = [1] * 4
    mask[axis] = shape[axis]
    end = b.slice(live, [0, 0, 0, 1], [1] * 4)
    slots = b.constant(np.arange(shape[axis]), mask, INT32)
    valid = b.op(OP.LESS, [slots, end], mask, BOOL)
    return b.cache_scale(b.select(valid, prefix, old), step)


def cache_update(g, k, v, live, k_cache, v_cache, k_at, v_at, *, padded=False):
    """Writes k [1, J, T, D] into the cache [1, J, C, D], and v, transposed, into the cache [1, J, D, C]."""
    _, j, slots, d = g.shapes[k_cache]
    one_token = g.shapes[k][2] == 1

    def body(b, k, v, live, k_cache, v_cache, k_at, v_at):
        if padded and not one_token:
            if scales:
                return (padded_bytes(b, k_cache, k, k_at, live, 2),
                        padded_bytes(b, v_cache, b.transpose(v, [0, 1, 3, 2]), v_at, live, 3))
            # DYNAMIC_UPDATE_SLICE shifts a padded write backwards when the
            # padding crosses the cache end. Replace only the live slots.
            start = b.slice(k_at, [2], [1])
            end = b.slice(b.reshape(live, [7]), [1], [1])
            index = b.integers(range(slots))
            inside = b.op(OP.LOGICAL_AND, [b.op(OP.GREATER_EQUAL, [index, start], [slots], BOOL),
                                           b.op(OP.LESS, [index, end], [slots], BOOL)], [slots], BOOL)
            rows = b.op(OP.MAXIMUM, [b.subtract(index, start), b.integers([0])], [slots], INT32)
            rows = b.op(OP.MINIMUM, [rows, b.integers([b.shapes[k][2] - 1])], [slots], INT32)
            keys, values = (b.gather(x, rows, 2) for x in (k, v))
            return (b.select(b.reshape(inside, [1, 1, slots, 1]), keys, k_cache),
                    b.select(b.reshape(inside, [1, 1, 1, slots]), b.transpose(values, [0, 1, 3, 2]), v_cache))
        k = write_cache(b, k_cache, k, k_at)
        v = b.reshape(v, [1, j, d, 1]) if one_token else b.transpose(v, [0, 1, 3, 2])
        return [k, write_cache(b, v_cache, v, v_at)]

    attributes = {"cache_size": slots, "head_size": d, "is_ring_buffer": False, "kv_cache_batch_size": j}
    scales = g.sub.tensors[k_cache].quantization.scale
    if scales:
        attributes.update(scale_k=scales[0], scale_v=g.sub.tensors[v_cache].quantization.scale[0])
    inputs = [k, v, live, k_cache, v_cache, k_at, v_at]
    return g.composite("odml.cache_update", inputs, [g.shapes[k_cache], g.shapes[v_cache]], attributes, body)


def live_range(g, params):
    """The runtime gives [start, end, end, 0, ...]. The published graphs put the count of new tokens in the fourth place. A kernel reads it only
    where the cache is a ring, and no graph of this package has one."""
    end = g.slice(params, [0, 0, 0, 1], [1, 1, 1, 1])
    count = g.subtract(end, g.slice(params, [0, 0, 0, 0], [1, 1, 1, 1]))
    front = g.slice(params, [0, 0, 0, 0], [1, 1, 1, 3])
    return g.concat([front, count, g.slice(params, [0, 0, 0, 4], [1, 1, 1, 3])], 3)


def mask_rows(g, mask, group):
    """The mask [1, 1, T, C] once for every query head that shares a key head: [1, 1, group T, C]."""
    if group == 1:
        return mask
    s = g.shapes[mask]
    every = g.concat([g.cast(mask)] * group, 1)
    return g.reshape(g.op(OP.NOT_EQUAL, [every, g.number(0)], g.shapes[every], BOOL), [1, 1, group * s[2], s[3]])


def mask_heads(g, mask, heads, group=1):
    """Give each head a copy of the T rows, in the same order as the queries."""
    every = g.concat([g.cast(mask)] * (heads * group), 1)
    if group > 1:
        _, _, t, slots = g.shapes[mask]
        every = g.reshape(every, [1, heads, group * t, slots])
    return g.op(OP.NOT_EQUAL, [every, g.number(0)], g.shapes[every], BOOL)


def sdpa(g, q, k, v, mask, live, causal, *, flat=False):
    """softmax(q k^T, masked) v with q [1, H, T, D] and the two caches; q is scaled already.

    The query heads that share a key head may also come as the rows of one head, [1, J, H / J * T, D]. Each key head then needs its own
    mask. For a single token one row of that mask suffices."""

    def body(b, q, k, v, mask, live):
        k, v = b.unpack_cache(k), b.unpack_cache(v)
        s, j = b.shapes[q], b.shapes[k][1]
        group = s[1] // j
        q = b.reshape(q, [1, j, group * s[2], s[3]])
        if group > 1 and b.shapes[mask][1] == s[1]:
            mask = b.reshape(mask, [1, j, group * s[2], b.shapes[mask][3]])
        else:
            mask = mask_rows(b, mask, group)
        scores = b.softmax(b.select(mask, b.product(q, k), b.number(HIDDEN)))
        return [b.reshape(b.product(scores, v), shape)]

    attributes = {"from_cache_update": True, "is_causal": causal, "k_ts_idx": 2, "v_ts_idx": 3}
    shape = g.shapes[q]
    if flat:
        shape = [1, 1, shape[1] * shape[3]]
    return g.composite("odml.sdpa_transposed", [q, k, v, mask, live], [shape], attributes, body)[0]


def runtime_bmm(g, a, cache, live, values):
    """a times the transposed cache of k, or, with `values`, of v. A kernel stops at the last used slot; the body takes all of them."""
    attributes = {"is_global": True, "is_src": values, "rhs_cache_update": True}
    shape = g.shapes[a][:-1] + [g.shapes[cache][2]]
    return g.composite("odml.runtime_bmm", [a, cache, live], [shape], attributes, lambda b, a, cache, live: [b.product(a, b.unpack_cache(cache))])[0]


# Feed-forward


def activated(g, gate, kind):
    """gate * sigmoid(gate), or the GELU with the error function. `odml.swiglu` knows SiLU and the GELU with tanh, and takes SiLU for any other."""
    if kind in ("gelu", "gelu_tanh"):
        return g.each(OP.GELU, gate, filled(tfl.GeluOptionsT(), approximate=kind == "gelu_tanh"))
    return g.multiply(gate, g.each(OP.LOGISTIC, gate))


def swiglu(g, x, *, gelu=False):
    """SiLU or tanh GELU times up, from one joined row [1, T, 2 W]."""
    *front, both = g.shapes[x]
    shape = [*front, both // 2]

    def body(b, x):
        gate, up = b.slice(x, [0, 0, 0], shape), b.slice(x, [0, 0, both // 2], shape)
        if gelu:
            return [b.multiply(b.each(OP.GELU, gate, filled(tfl.GeluOptionsT(), approximate=True)), up)]
        return [b.multiply(b.multiply(gate, b.each(OP.LOGISTIC, gate)), up)]

    attributes = {"gate_size": both // 2}
    if gelu:
        attributes["activation"] = "gelu_tanh"
    return g.composite("odml.swiglu", [x], [shape], attributes, body)[0]

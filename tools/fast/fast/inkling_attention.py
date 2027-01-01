"""Attention and the four filters per visit. All visits share the position arithmetic."""
import numpy as np

from . import contract
from . import operators as ops
from .convolutions import last_rows, real_tokens
from .graph import BOOL, INT32, OP, filled, single, tfl
from .pass_graph import cache, shared

WIDEST = contract.WIDEST // 2  # half of the limit, in case a GPU works in smaller groups


def convolution(call, j, name, x, dynamic=None):
    g, c, t = call.g, call.c, call.t
    width = g.shapes[x][-1]
    port = f"kv_cache_c_{j}_{('k', 'v', 'attn', 'mlp').index(name)}"
    history = call.port(port, [1, 3, width])
    heads = c.kv_heads if dynamic is not None else 0
    scale = single(1 / 3 if heads else 5**-.5)
    suffix = "_static" if heads else "_filter"
    count = call.count
    taps = g.weight(call.p + name + suffix, [1, 4, width])
    change = call.fc(dynamic, name + "_dynamic", heads * 4) if heads else None
    if call.delay:
        x, change, count = call.delay.rows(x, change)
        t = g.shapes[x][1]
    args = [x, history, taps]
    if heads:
        args.append(change)
    if count is not None:
        args.append(count)

    def body(b, x, old, taps, *extra):
        joined = b.concat([old, x], 1)
        new = last_rows(b, joined, 3, extra[-1] if count is not None else None)
        if heads:
            # The dynamic coefficients and rows start at lag zero. The kernel's fixed taps end there.
            change = b.reshape(extra[0], [t, heads, 1, 4])
            taps = b.gather(taps, b.integers([3, 2, 1, 0]), 1)
            fixed = b.transpose(b.reshape(taps, [1, 4, heads, c.head_dim]), [0, 2, 3, 1])
            shape = [t, heads, c.head_dim, 4]
            weights = b.op(OP.ADD, [fixed, change], shape)
            rows = b.gather(joined, b.integers((np.arange(t)[:, None] + np.arange(3, -1, -1)).ravel()), 1)
            rows = b.transpose(b.reshape(rows, [t, 4, heads, c.head_dim]), [0, 2, 3, 1])
            y = b.op(OP.SUM, [b.multiply(rows, weights), b.integers([3])], shape[:-1], options=tfl.ReducerOptionsT())
            y = b.reshape(y, [1, t, width])
        else:
            index = np.arange(t)[:, None] + np.arange(4)
            rows = b.reshape(b.gather(joined, b.integers(index.ravel()), 1), [t, 4, width])
            y = b.op(OP.SUM, [b.multiply(rows, taps), b.integers([1])], [t, width], options=tfl.ReducerOptionsT())
        return b.multiply(b.add(x, y), b.number(scale)), new

    attrs = dict(conv_L_cache=4, is_gated=False, channels_last=True, num_heads=heads, residual_scale=scale)
    y, new = shared(g, "odml.short_conv_step", args, [g.shapes[x], g.shapes[history]], attrs, body)
    if call.delay:
        y = g.gather(y, call.delay.now, 1)
    call.outputs[port] = new
    return y


def clip(g, x, threshold, gain=None):
    def body(b, x, *scale):
        if scale:
            x = b.multiply(x, scale[0])
        shape = b.shapes[x][:-1] + [1]
        sq = b.op(OP.SUM, [b.each(OP.SQUARE, x), b.integers([3])], shape, options=filled(tfl.ReducerOptionsT(), keepDims=True))
        length = b.add(b.each(OP.SQRT, sq), b.number(1e-6))
        ratio = b.op(OP.DIV, [b.number(threshold), length], shape, options=tfl.DivOptionsT())
        return [b.multiply(x, b.op(OP.MINIMUM, [ratio, b.number(1.)], shape))]

    return g.composite("odml.l2_clip", [x] if gain is None else [x, gain], [g.shapes[x]], {"threshold": single(threshold)}, body)[0]


def positions(call):
    g, c, t = call.g, call.c, call.t
    call.count = None
    if t > 1 and not call.verify:
        # On the first chunk the runtime can include the token held back for decode
        # in param_tensor's end. Only rows with a live mask advance the filters.
        _, call.count = real_tokens(g, call.mask, t)
        start = g.slice(call.pos, [0], [1])
        end = g.add(start, call.count)
        rest = g.slice(g.reshape(call.live, [7]), [3], [4])
        call.live = g.reshape(g.concat([start, end, end, rest], 0), [1, 1, 1, 7])
    scale = c.cache > c.floor and len(c.window_layers) < c.layers
    pos = g.reshape(call.pos, [t, 1]) if t > 1 or scale else call.pos
    dist = g.op(OP.SUB, [pos, g.constant(range(c.cache), [1, c.cache], INT32)], [t, c.cache], INT32)
    nonnegative = g.op(OP.MAXIMUM, [dist, g.integers([0])], [t, c.cache], INT32)
    call.distance = {}
    for extent in sorted({c.window, c.extent}):
        index = g.op(OP.MINIMUM, [nonnegative, g.integers([extent-1])], [t, c.cache], INT32)
        if t > 1:
            index = g.add(index, g.constant(np.arange(t) * extent, [t, 1], INT32))
        valid = g.op(OP.LESS, [dist, g.integers([extent])], [t, c.cache], BOOL)
        call.distance[extent] = pieces(g, index), g.reshape(valid, [1, 1, t, c.cache])
    call.local = g.op(OP.LOGICAL_AND, [call.mask, call.distance[c.window][1]], g.shapes[call.mask], BOOL)
    # Even the last slot of a short cache is below the onset of log scaling.
    call.tau = None
    if not scale:
        return
    count = g.add(pos, g.integers([1]))
    if c.cache > 65504:
        # Divide before casting. Through 2**20 both digits are exact even in FP16.
        base = g.integers([1024])
        high = g.op(OP.DIV, [count, base], [t, 1], INT32, tfl.DivOptionsT())
        low = g.subtract(count, g.multiply(high, base))
        ratio = g.add(g.multiply(g.cast(high), g.number(1024 / c.floor)), g.multiply(g.cast(low), g.number(1 / c.floor)))
    else:
        ratio = g.multiply(g.cast(count), g.number(1 / c.floor))
    log = g.each(OP.LOG, g.op(OP.MAXIMUM, [ratio, g.number(1.)], [t, 1]))
    call.tau = g.reshape(g.add(g.multiply(log, g.number(c.alpha)), g.number(1.)), [1, t, 1, 1])
    call.scaled_tau = g.multiply(call.tau, g.number(c.q_scale))


def pieces(g, index):
    """The rows of a table of places, one behind the other, in lists that are not too long for a GPU."""
    t, slots = g.shapes[index]
    rows = t
    while rows > 1 and rows * slots > WIDEST:
        rows = (rows + 1) // 2
    cut = [index] if rows == t else [g.slice(index, [at, 0], [min(rows, t - at), slots]) for at in range(0, t, rows)]
    return [g.reshape(x, [g.shapes[x][0] * slots]) for x in cut]


def project(call, x, local):
    """Only join projections that read the same input on every visit to the layer."""
    g, c = call.g, call.c
    sizes = [c.heads*c.head_dim, c.heads*c.relative, c.heads, c.heads*c.head_dim]
    name = "query_parts"
    if local and not c.first <= call.layer < c.end:
        sizes.extend([c.kv_heads*c.head_dim] * 2)
        name = "attention_parts"
    whole = call.fc(x, name, sum(sizes))
    tensors = [whole, g.integers(sizes), g.constant([2], [], INT32)]
    options = filled(tfl.SplitVOptionsT(), numSplits=len(sizes))
    first = g.op(OP.SPLIT_V, tensors, [1, call.t, sizes[0]], options=options)
    parts = [first] + [g.tensor([1, call.t, n]) for n in sizes[1:]]
    g.sub.operators[-1].outputs = parts
    return parts


def attend(call, j, local, x, key, value):
    g, c, t = call.g, call.c, call.t
    h, k, d, r = c.heads, c.kv_heads, c.head_dim, c.relative
    extent = c.window if local else c.extent
    q, rel, sinks, gate, *both = project(call, x, local)

    def query(data, role, width, threshold):
        y = g.reshape(data, [1, t, h, width])
        return clip(g, y, threshold, g.weight(call.p + role + "_scale", [1, 1, h, width]))

    scaled = not local and call.tau is not None
    q = g.multiply(query(q, "q", d, c.clip), call.scaled_tau if scaled else g.number(c.q_scale))
    rel = query(rel, "rel", r, c.rel_clip)
    if scaled:
        rel = g.multiply(rel, call.tau)
    pair, before = [], []
    for name, states in zip("kv", (key, value)):
        data = both.pop(0) if both else call.fc(states, name, k*d)
        y = convolution(call, j, name, data, None if local else states)
        y = g.reshape(y, [1, k, 1, d] if t == 1 else [1, t, k, d])
        y = clip(g, y, c.clip) if name == "k" else ops.rms_norm(g, y, g.constant(np.ones(d), [d]), c)
        pair.append(y if t == 1 else g.transpose(y, [0, 2, 1, 3]))
        before.append(call.port(f"kv_cache_{name}_{j}", [1, k, c.cache, d] if name == "k" else [1, k, d, c.cache]))
    keys, values = cache(g, *pair, call.live, *before, call.pos)
    call.outputs[f"kv_cache_k_{j}"], call.outputs[f"kv_cache_v_{j}"] = keys, values

    # Gather one distance per slot. The prompt flattens token and distance together.
    index, valid = call.distance[extent]
    profile = g.weight(call.p + "profile", [r, extent])
    rel = g.op(OP.BATCH_MATMUL, [rel, profile], [1, t, h, extent], options=tfl.BatchMatMulOptionsT())
    if t > 1:
        rel = g.reshape(g.transpose(rel, [0, 2, 1, 3]), [1, h, t*extent])
        found = [g.reshape(g.gather(rel, at, 2), [1, h, g.shapes[at][0]//c.cache, c.cache]) for at in index]
        rel = g.concat(found, 2) if len(found) > 1 else found[0]
        q = g.transpose(q, [0, 2, 1, 3])
    else:
        rel = g.gather(rel, index[0], 3)
    if not local:
        rel = g.select(valid, rel, g.number(0.))
    grouped = [1, k, h//k*t]
    q = g.reshape(q, grouped + [d])
    scores = ops.runtime_bmm(g, q, keys, call.live, False)
    scores = g.add(scores, g.reshape(rel, grouped + [c.cache]))
    if t > 1:
        scores = g.reshape(scores, [1, h, t, c.cache])
        sinks = g.transpose(sinks, [0, 2, 1])
    scores = g.select(call.local if local else call.mask, scores, g.number(ops.HIDDEN))
    sinks = g.reshape(sinks, g.shapes[scores][:-1] + [1])
    probs = g.softmax(g.concat([scores, sinks], 3))
    probs = g.slice(probs, [0]*4, g.shapes[scores])
    out = ops.runtime_bmm(g, g.reshape(probs, grouped + [c.cache]), values, call.live, True)
    if t > 1:
        out = g.transpose(g.reshape(out, [1, h, t, d]), [0, 2, 1, 3])
    gate = g.each(OP.LOGISTIC, gate)
    return call.fc(g.multiply(g.reshape(out, [1, t, h*d]), gate), "o", c.hidden)

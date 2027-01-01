"""One part per layer. The middle reuses matrices, but each visit owns its states."""
from types import SimpleNamespace

import numpy as np
from flatbuffers import flexbuffers

from . import operators as ops
from .condition import projections
from .graph import BOOL, FLOAT32, INT32, OP, Model, filled, tfl
from .passes import FF, FULL


def shared(g, name, inputs, shapes, attributes, body):
    """The CPU body unrolls the whole prompt. Store it only once for a given shape."""
    model = g.model
    key = name, tuple(tuple(g.shapes[x]) for x in inputs)
    if key not in model.bodies:
        b = model.graph(f"{name}.body_{len(model.bodies)}")
        b.sub.inputs = [b.tensor(g.shapes[x], g.types[x]) for x in inputs]
        b.sub.outputs = list(body(b, *b.sub.inputs))
        model.bodies[key] = b.index
    outputs = [g.tensor(s) for s in shapes]
    options = filled(tfl.StableHLOCompositeOptionsT(), name=name, decompositionSubgraphIndex=model.bodies[key],
                     compositeAttributes=np.frombuffer(bytes(flexbuffers.Dumps(attributes)), "u1"))
    g.sub.operators.append(filled(tfl.OperatorT(), opcodeIndex=model.code(OP.STABLEHLO_COMPOSITE), inputs=inputs, outputs=outputs,
                                  builtinOptions2Type=tfl.BuiltinOptions2.StableHLOCompositeOptions, builtinOptions2=options))
    return outputs


def delta(g, inputs):
    _, h, t, v_width = g.shapes[inputs[2]]
    _, keys, _, width = g.shapes[inputs[0]]

    def body(b, q, k, v, beta, decay, s, *length):
        if length:
            # The GPU stops at valid_len and writes zero reads for the tail.
            live = b.cast(b.op(OP.LESS, [b.integers(range(t)), length[0]], [t], BOOL))
            beta, decay = [b.multiply(x, live) for x in (beta, decay)]
            q = b.multiply(q, b.reshape(live, [1, 1, t, 1]))
        q, k = [b.gather(x, b.integers(np.repeat(np.arange(keys), h // keys)), 1) for x in (q, k)]
        beta, keep = [b.reshape(x, [1, h, t, 1]) for x in (beta, b.each(OP.EXP, decay))]

        def row(x, i):
            return b.slice(x, [0, 0, i, 0], [1, h, 1, b.shapes[x][-1]])

        def read(x, state):
            return b.op(OP.BATCH_MATMUL, [x, state], [1, h, 1, v_width], options=tfl.BatchMatMulOptionsT())

        ys = []
        for i in range(t):
            ki = row(k, i)
            s = b.multiply(s, row(keep, i))
            d = b.multiply(b.subtract(row(v, i), read(ki, s)), row(beta, i))
            s = b.add(s, b.op(OP.MUL, [b.reshape(ki, [1, h, width, 1]), d], [1, h, width, v_width]))
            ys.append(read(row(q, i), s))
        return b.concat(ys, 2), s

    return shared(g, "gated_delta_update", inputs, [g.shapes[inputs[i]] for i in (2, 5)], dict(mode=0, state_dtype="float32"), body)


def convolution(g, x, state, taps, count):
    _, t, d = g.shapes[x]

    def body(b, x, s, w, bias, *n):
        cat = b.concat([s, x], 1)
        for i in range(4):
            a = b.multiply(b.slice(cat, [0, i, 0], [1, t, d]), b.slice(w, [0, i, 0], [1, 1, d]))
            u = a if i == 0 else b.add(u, a)
        u = b.add(u, bias)
        new = b.gather(cat, b.add(b.integers([0, 1, 2]), n[0]), 1) if n else b.slice(cat, [0, 1, 0], [1, 3, d])
        return b.multiply(u, b.each(OP.LOGISTIC, u)), new

    ins = [x, state, taps, g.constant(np.zeros(d), [1, 1, d])]
    if count is not None:
        ins.append(count)
    return shared(g, "odml.short_conv_step", ins, [[1, t, d], [1, 3, d]], dict(channels_last=True, conv_L_cache=4, is_gated=False, use_silu=True), body)


def cache(g, k, v, param, kin, vin, pos, *, legacy=False):
    _, j, t, d = g.shapes[k]
    size = g.shapes[kin][2]
    extra = 0 if legacy else t - 1

    steps = [g.sub.tensors[x].quantization.scale for x in (kin, vin)]

    def body(b, k, v, live, ks, vs, pos, _):
        at, z = b.slice(pos, [0], [1]), b.integers([0])
        if extra and steps[0]:
            return (ops.padded_bytes(b, ks, k, b.concat([z, z, at, z], 0), live, 2),
                    ops.padded_bytes(b, vs, b.transpose(v, [0, 1, 3, 2]), b.concat([z, z, z, at], 0), live, 3))
        if extra:
            # Otherwise DYNAMIC_UPDATE_SLICE shifts the write backwards when
            # padding or the draft block runs out of room.
            keys = b.concat([ks, b.slice(ks, [0]*4, [1, j, extra, d])], 2)
            values = b.concat([vs, b.slice(vs, [0]*4, [1, j, d, extra])], 3)
        else:
            keys, values = ks, vs
        a = ops.write_cache(b, keys, k, b.concat([z, z, at, z], 0))
        c = ops.write_cache(b, values, b.transpose(v, [0, 1, 3, 2]), b.concat([z, z, z, at], 0))
        if extra:
            a, c = b.slice(a, [0]*4, b.shapes[ks]), b.slice(c, [0]*4, b.shapes[vs])
        if t > 1:
            end = b.slice(live, [0, 0, 0, 1], [1, 1, 1, 1])
            slots = b.constant(np.arange(size), [1, 1, 1, size], INT32) if not legacy else b.integers(np.arange(size))
            ok = b.op(OP.LESS, [slots, end], [1, 1, 1, size], BOOL)
            a, c = b.select(b.reshape(ok, [1, 1, size, 1]), a, ks), b.select(ok, c, vs)
            if steps[0]:
                b.cache_scale(a, steps[0][0])
                b.cache_scale(c, steps[1][0])
        return a, c

    if steps[0]:
        attributes = dict(cache_size=size, head_size=d, is_ring_buffer=False, kv_cache_batch_size=j,
                          scale_k=steps[0][0], scale_v=steps[1][0])
        return g.composite("odml.cache_update", [k, v, param, kin, vin, pos, pos], [g.shapes[kin], g.shapes[vin]], attributes, body)
    return shared(g, "odml.cache_update", [k, v, param, kin, vin, pos, pos], [g.shapes[kin], g.shapes[vin]],
                  dict(cache_size=size, head_size=d, is_ring_buffer=False, kv_cache_batch_size=j), body)


def unit(g, x, scale, epsilon):
    size = g.shapes[x][-1]
    return ops.rms_norm(g, x, g.constant(np.full(size, scale), [size]), SimpleNamespace(norm_eps=epsilon, mean_by_sum=False))


def linear(g, c, x, p, fc, port, outs, count, valid, j):
    t, h, k, d, w = g.shapes[x][1], c.linear_heads, c.linear_keys, c.linear_width, c.linear_value
    cn, sn = c.states(j)
    cs, s = port(cn, [1, 3, c.channels]), port(sn, [1, h, d, w])
    rs = g.reshape

    def heads(a, n, width):
        if t == 1:
            return rs(a, [1, n, 3, width])
        return rs(g.transpose(rs(a, [1, t, n, 3*width]), [0, 2, 1, 3]), [1, n, 3*t, width])

    u, outs[cn] = convolution(g, fc(x, "vkq"), cs, g.weight(p + "filter", [1, 4, c.channels]), count)
    v = heads(g.slice(u, [0, 0, 0], [1, t, 3*h*w]), h, w)
    kq = rs(g.slice(u, [0, 0, 3*h*w], [1, t, 4*k*d]), [1, t*k, 4, d])
    kq = unit(g, kq, d**-0.5, 1e-6/d)
    # Of the three reads only the last survives, so the first two queries can be keys.
    key, q = [heads(g.slice(kq, [0, 0, i, 0], [1, t*k, 3, d]), k, d) for i in (0, 1)]
    ab = rs(fc(x, "ab"), [1, t*h, 4])
    b = g.each(OP.LOGISTIC, g.slice(ab, [0, 0, 1], [1, t*h, 3]))
    a = g.slice(ab, [0, 0, 0], [1, t*h, 1])
    a = log_gate(g, a)
    a = g.op(OP.MUL, [a, g.weight(p + "fade", [1, t*h, 3])], [1, t*h, 3])
    if t > 1:
        a, b = [rs(g.transpose(rs(g.multiply(rs(r, [1, t, 3*h]), valid), [1, t, h, 3]), [0, 2, 1, 3]), [1, h, 3*t]) for r in (a, b)]
    y, outs[sn] = delta(g, [q, key, v, b, a, s])
    if t == 1:
        y = g.slice(y, [0, 0, 2, 0], [1, h, 1, w])
    else:
        y = g.transpose(g.gather(y, g.integers(np.arange(2, t*3, 3)), 2), [0, 2, 1, 3])
    return finish(g, c, x, p, fc, y)


def log_gate(g, a):
    # In half precision log(sigmoid(a)) can reach -inf and log(1+y) can lose y.
    # This rational approximation keeps small changes, and only the first step fades.
    far = g.each(OP.EXP, g.each(OP.NEG, g.each(OP.ABS, a)))
    top = g.multiply(far, g.add(far, g.number(8.8756)))
    bottom = g.add(g.multiply(far, g.number(5.3719)), g.number(8.8756))
    near = g.op(OP.DIV, [top, bottom], g.shapes[a])
    return g.subtract(g.op(OP.MINIMUM, [a, g.number(0)], g.shapes[a]), near)


def finish(g, c, x, p, fc, y):
    t, h, k, d, w = g.shapes[x][1], c.linear_heads, c.linear_keys, c.linear_width, c.linear_value
    rs = g.reshape
    y = ops.swiglu(g, g.concat([fc(x, "z"), rs(y, [1, t, h*w])], 2))
    # Unit queries multiply the read by sqrt(d), hence the factor d on epsilon.
    y = unit(g, rs(y, [1, t*k, h*w//k]), 1, d*c.norm_eps)
    return fc(g.multiply(rs(y, [1, t, h*w]), g.weight(p + "out_norm", [h*w])), "out")


def build(model, c, t, draft=None, decode=False, *, legacy=False):
    g = draft.g if draft else model.graph("decode" if decode else f"prefill_{t}")
    ins, outs = (draft.inputs, draft.outputs) if draft else ({}, {})
    d = c.hidden

    def port(name, shape, kind=FLOAT32):
        ins[name] = g.tensor(shape, kind, name)
        return ins[name]

    add, mul, rs = g.add, g.multiply, g.reshape
    ids, pos = port("tokens", [1, t], INT32), port("input_pos", [t], INT32)
    mask, param = port("mask", [1, 1, t, c.cache], BOOL), port("param_tensor", [1, 1, 1, 7], INT32)
    h = rs(g.op(OP.EMBEDDING_LOOKUP, [rs(ids, [t]), g.weight("embed", [c.vocab, d])], [t, d]), [1, t, d])
    positions = rs(pos, [1, t])
    count = valid = None
    prompt = draft.kind == "prompt" if draft else t > 1
    if prompt and t > 1:
        if legacy:  # Reconstruct a stored decoder for exact comparison only.
            rows = g.op(OP.NOT_EQUAL, [ids, g.integers([0])], [1, t], BOOL)
        else:
            live = g.op(OP.REDUCE_ANY, [mask, g.integers([3])], [1, 1, t], BOOL, tfl.ReducerOptionsT())
            rows = rs(live, [1, t])
        valid = g.cast(rows)
        count = g.cast(g.op(OP.SUM, [valid, g.integers([1])], [1], options=tfl.ReducerOptionsT()), INT32)
        if not draft:
            valid = rs(valid, [1, t, 1])
    if draft:
        draft.input_pos, draft.mask, draft.live, draft.positions = pos, mask, param, positions
        draft.prepare(count)
    for j, i in enumerate(c.order):
        part, p = c.parts[i], f"{j}."
        if prompt and j == c.layers - 1 and part == FF and c.last and (not draft or j not in draft.drafter.taps):
            break
        first, last, _ = projections(c, part)
        widths = {role: sum(group.values()) for role, group in first.items()} | {last: d, "reduce": c.rank, "expand": d, "update": d}
        repeated = c.first <= j < c.layers - c.last

        def row(role, n=d):
            return g.weight(p + role, [n])

        def fc(x, role):
            bias = role in ("ab", "reduce", "expand", "update") or j >= c.layers - c.last and role in first
            w = g.weight(p + role, [widths[role], g.shapes[x][-1]])
            return g.linear(x, w, row(role + "_bias", widths[role]) if bias else -1)

        if c.starts(j):
            if j == c.first:
                base = state = h
            u = h = add(state, base)
            if j != c.first:
                h = add(add(ops.rms_norm(g, h, row("entry_norm"), c), row("entry_beta")), mul(base, row("input_mix")))
        x = ops.rms_norm(g, h, row("in_norm"), c)
        if repeated:
            x = add(x, fc(mul(fc(x, "reduce"), row("control", c.rank)), "expand"))
        if part == FF:
            up = fc(x, "up")
            g.sub.operators[-1].builtinOptions.fusedActivationFunction = tfl.ActivationFunctionType.RELU
            y = fc(mul(up, up), "down")
        elif part == FULL:
            kn, vn = f"kv_cache_k_{j}", f"kv_cache_v_{j}"
            ks = port(kn, [1, c.kv_heads, c.cache, c.head_dim])
            vs = port(vn, [1, c.kv_heads, c.head_dim, c.cache])
            # This operator has a rotary base but turns zero pairs.
            q, k, v = ops.qkv_norm_rope(g, fc(x, "qkv"), positions, c, c.q_scale, False, None)
            if c.kv_scales:
                g.cache_scale(ks, c.kv_scales[j][0])
                g.cache_scale(vs, c.kv_scales[j][1])
            kc, vc = cache(g, k, v, param, ks, vs, pos, legacy=legacy)
            outs[kn], outs[vn] = kc, vc
            if draft and draft.kind == "verify" and draft.check == "pairs" and t > 2:
                y = draft.in_pairs(q, kc, vc, draft.masks, param)
            else:
                y = ops.sdpa(g, q, kc, vc, mask, param, True)
            if t > 1:
                y = g.transpose(y, [0, 2, 1, 3])
            y = fc(rs(y, [1, t, c.heads*c.head_dim]), "o")
        elif draft:
            y = draft.state_layer(j, x, fc)
        else:
            y = linear(g, c, x, p, fc, port, outs, count, valid, j)
        h = add(h, mul(y, row("gate_gain")) if repeated else y)
        if draft:
            draft.passed(j, h)
        if c.ends(j):
            beta = g.each(OP.LOGISTIC, fc(u, "update"))
            state = h = add(state, mul(mul(beta, row("step")), g.subtract(h, state)))
    if draft:
        for name, value in outs.items():
            draft.result(name, value)
        return h
    if decode:
        x = ops.rms_norm(g, h, g.weight("norm", [d]), c)
        outs["logits"] = g.linear(x, g.weight("head", [c.vocab, d]))
    for name, value in outs.items():
        g.sub.tensors[value].name = name
    model.signature(g, ins, outs)


def write(c, lengths, *, legacy=False):
    model = Model()
    model.bodies = {}
    if c.kv_balance:
        model.schema.description = c.kv_balance
    for t in lengths:
        build(model, c, t, legacy=legacy)
    build(model, c, 1, decode=True)
    return model.serialize()


def fades(x, shape):
    y = np.zeros(shape, x.dtype)
    y.reshape(-1, 3)[:, 0] = np.tile(x, shape[1] // x.size)
    return y

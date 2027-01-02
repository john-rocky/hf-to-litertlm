"""Write the router and the expert operator of one layer."""
import numpy as np
from flatbuffers import flexbuffers

from . import head_gate
from .choice import ranked as by_rank
from .errors import Refused
from .record import scheduled_layers
from .squared_relu import Folded, LABEL
from .graph import BOOL, INT32, OP, WEIGHT, filled, tfl


def picked(g, probabilities, numbers):
    # Subtracting the correction from TOPK values could lose the whole probability in half precision.
    _, t, n = g.shapes[probabilities]
    k = g.shapes[numbers][-1]
    if t == 1:
        selected = g.gather(g.reshape(probabilities, [1, n]), g.reshape(numbers, [k]), axis=1)
    else:
        # The GPU takes only a vector of indices in GATHER.
        ids = g.reshape(g.cast(numbers), [t, k, 1])
        distance = g.op(OP.SUB, [ids, g.constant(range(n), [1, 1, n])], [t, k, n])
        mask = g.op(OP.SUB, [g.number(1), g.each(OP.ABS, distance)], [t, k, n])
        parts = g.multiply(g.each(OP.RELU, mask), g.reshape(probabilities, [t, 1, n]))
        selected = g.op(OP.SUM, [parts, g.integers([-1])], [t, k], options=tfl.ReducerOptionsT())
    return g.reshape(selected, [1, t, k])


def short_routing(call):
    """Fewer copies around TOPK. A choice by rank already gives GATHER a vector of its own."""
    return bool(getattr(call.c, "blocks", ()) and call.short) and call.form.choice != "by_rank"


def padded_scores(g, scores, m):
    real = g.constant(np.arange(m.padded) < m.experts, [1, 1, m.padded], BOOL)
    finite = g.op(OP.LESS, [g.each(OP.ABS, scores), g.number(np.inf)], g.shapes[scores], BOOL)
    # Even an entirely invalid row has finite, tied real scores above the filling rows.
    clean = g.select(finite, scores, g.number(-65504.))
    return g.select(real, clean, g.number(-np.inf))


def choose(call, layer, x):
    g, m, t = call.g, call.c.mixture, call.t
    n, k, p = m.padded, m.chosen, f"{layer}.expert_"
    rank = call.form.choice == "by_rank"
    joined = call.form.router == "with_gate"
    scores = g.linear(x, g.weight(p + "router", [n + 4 * joined, call.c.hidden]))
    if joined:
        call.shared_gate = g.slice(scores, [0, 0, n], [1, t, 1])
        if not rank:
            scores = g.slice(scores, [0, 0, 0], [1, t, n])
        elif m.shares == "all" or m.bias or n != m.experts:
            # Normalize exactly the old row, or add exactly the original correction.
            scores = g.gather(scores, g.integers(range(n)), axis=2)
    if n != m.experts:
        ranked = padded_scores(g, scores, m)
    else:
        ranked = g.softmax(scores) if m.shares == "all" else scores
    # Keep the original gated graph, which takes the sigmoid after TOPK.
    late = m.shares == "sigmoid" and m.gate and not (m.bias or m.total)
    if m.shares == "corrected" or m.shares == "sigmoid" and not late:
        probabilities = g.softmax(scores) if m.shares == "corrected" else g.each(OP.LOGISTIC, scores)
        ranked = g.add(probabilities, g.weight(p + "bias", [1, 1, n])) if m.bias else probabilities
    reuse = t == 1 and getattr(call.form, "kimi_router", None) == "reuse"
    compact = reuse or getattr(call.form, "kimi_groups", None) == "compact"
    if getattr(m, "groups", 1) > 1:
        from .expert_groups import mask
        ranked = mask(g, probabilities, ranked, m, compact, reuse=reuse)
        if not reuse:
            ranked = g.add(ranked, g.weight(p + "bias", [1, 1, n]))
    log_space = m.direct or m.epsilon == 1e-6
    selected = scores if log_space else probabilities if m.bias else None
    padded_all = n != m.experts and m.shares == "all"
    if padded_all:
        probabilities = selected = g.softmax(ranked)
    short = short_routing(call)
    width = k + (-k % 4) if short else k
    if rank:
        values, numbers = by_rank(g, ranked, n, k, selected, corrected=m.bias, real=m.experts)
    else:
        count = g.constant([width], [], INT32)
        values = g.op(OP.TOPK_V2, [ranked, count], [1, t, width], options=tfl.TopKV2OptionsT())
        numbers = g.tensor([1, t, width], INT32)
        g.sub.operators[-1].outputs.append(numbers)
    shares = values
    if m.shares == "chosen":
        shares = g.softmax(values)
    if late:
        shares = g.each(OP.LOGISTIC, values)
    if getattr(call.c, "inkling", False):
        shares = call.shares(probabilities, numbers)
    elif short:
        # Gather with an aligned vector of indices. The correction affects only rank.
        shares = g.gather(probabilities, g.reshape(numbers, [width]), axis=2)
        if width != k:
            numbers = g.slice(numbers, [0, 0, 0], [1, 1, k])
            shares = g.slice(shares, [0, 0, 0], [1, 1, k])
    elif compact or padded_all and not rank:
        from . import expert_groups
        shares = expert_groups.picked(g, probabilities, numbers)
    elif selected is not None and not rank:
        shares = picked(g, selected, numbers)
    if log_space:
        # log(sigmoid(s)) = -softplus(-s). A reciprocal of a tiny sum would overflow.
        log_scores = g.each(OP.NEG, head_gate.activate(g, g.each(OP.NEG, shares), "softplus"))
        if m.epsilon == 1e-6:
            # One extra softmax entry adds epsilon to the sum even if half precision flushes tiny sigmoids.
            extra = g.constant(np.full(t, np.log(m.epsilon)), [1, t, 1])
            whole = g.softmax(g.concat([log_scores, extra], 2))
            shares = g.slice(whole, [0, 0, 0], [1, t, k])
        else:
            shares = g.softmax(log_scores)
        shares = g.multiply(shares, g.number(m.total))
    elif m.minimum or m.total and (getattr(call.c, "blocks", ()) or m.gate):
        options = filled(tfl.ReducerOptionsT(), keepDims=True)
        total = g.op(OP.SUM, [shares, g.integers([-1])], [1, t, 1], options=options)
        if m.minimum:
            total = g.op(OP.MAXIMUM, [total, g.number(m.minimum)], [1, t, 1])
        elif m.epsilon:
            total = g.add(total, g.number(m.epsilon))
        normalized = g.op(OP.DIV, [shares, total], [1, t, k], options=tfl.DivOptionsT())
        unit = m.total == 1 and getattr(call.form, "flint_router", None) == "unit"
        shares = normalized if m.minimum or short or unit or getattr(call.c, "inkling", False) else g.multiply(normalized, g.number(m.total))
    elif m.total:
        positive = g.op(OP.MAXIMUM, [shares, g.number(2**-14)], [1, t, k])
        shares = g.multiply(g.softmax(g.each(OP.LOG, positive)), g.number(m.total))

    if m.share_scale != 1:
        shares = g.multiply(shares, g.number(m.share_scale))
    return numbers, shares


def write(call, layer, x):
    g, c, t = call.g, call.c, call.t
    m, h, p = c.mixture, c.hidden, f"{layer}.expert_"
    n, k, f = m.padded, m.chosen, m.width
    numbers, shares = choose(call, layer, x)
    if m.inside:
        if layer not in c.shared_layers or (c.shared_width or c.ffn) != m.inside * f:
            raise Refused("Give each expert layer one dense part of the width of all its pieces together.")
        # Only the routed experts compete in TOPK and share its normalization.
        shape = [1, t, m.inside]
        pieces = g.constant(np.tile(np.arange(n, n + m.inside), t), shape, INT32)
        numbers = g.concat([numbers, pieces], 2)
        if layer in c.gated_shared:
            gate = g.each(OP.LOGISTIC, call.shared_gate) if call.form.router == "with_gate" else call.dense_gate(x, f"{layer}.")
            shares = g.concat([shares] + [gate] * m.inside, 2)
        else:
            shares = g.concat([shares, g.constant(np.ones(shape), shape)], 2)
        n += m.inside
        k += m.inside

    args = [x, shares, numbers]
    code_type = tfl.TensorType.INT4 if m.bits == 4 else tfl.TensorType.INT8
    parts = [("up", f, h), ("down", h, f)]
    if m.gate:
        parts.insert(0, ("gate", f, h))
    for part, rows, width in parts:
        block = m.block_for(layer) or width
        codes = g.tensor([rows, n, 1, width], code_type, WEIGHT + p + part + "_codes")
        shape = [rows, n, 1, width // block]
        scales = g.tensor(shape, tfl.TensorType.FLOAT16, WEIGHT + p + part + "_scales")
        linked = scales
        if part == "up" and not m.gate:
            # Both inputs read the same codes. Their one quantization names the first scale table.
            linked = g.tensor(shape, tfl.TensorType.FLOAT16, WEIGHT + p + "gate_scales")
            args.extend([codes, linked])
        args.extend([codes, scales])
        q = g.sub.tensors[codes].quantization
        q.detailsType = tfl.QuantizationDetails.BlockwiseQuantization
        q.details = filled(tfl.BlockwiseQuantizationT(), scales=linked, zeroPoints=-1, blockSize=block, blockShape=[1, 1, 1, block])
    short, factors = short_routing(call), np.full(n, 1. if m.gate else m.square.weight)
    if short or getattr(c, "inkling", False):
        factors[:m.experts] *= m.total
    args.append(g.constant(factors, [1, 1, 1, n]))
    # A cache-only prompt can end before the first expert. Then no other slot gives the bare multiplier.
    if short and not m.inside and not scheduled_layers(c.blocks, False) and not isinstance(m.square, Folded):
        g.sub.tensors[args[-1]].name = LABEL + str(m.square.weight)

    attrs = dict(activation=c.activation if m.gate else "gelu_tanh", hidden_dim=f, model_dim=h, num_active_experts=k,
                 num_experts=n, renormalized_top_weights=True, weight_type=f"int{m.bits}")
    if getattr(c, "inkling", False):
        attrs.update(gate_softcap=float(c.gate_cap), up_softcap=float(c.up_cap))
    model, key = g.model, (b"moe", 1)
    if key not in model.codes:
        model.codes[key] = len(model.codes)
        model.schema.operatorCodes.append(filled(tfl.OperatorCodeT(), builtinCode=OP.CUSTOM, deprecatedBuiltinCode=OP.CUSTOM, customCode=key[0], version=1))
    y = g.tensor([1, t, h])
    options = np.frombuffer(flexbuffers.Dumps(attrs), "u1")
    g.sub.operators.append(filled(tfl.OperatorT(), opcodeIndex=model.codes[key], inputs=args, outputs=[y], customOptions=options))
    return y


def with_dense(call, layer, x, chains=None):
    """The routed and shared parts, from the same normalized input."""
    g, c, name = call.g, call.c, f"{layer}."
    separate = layer in c.shared_layers and not (c.mixture and c.mixture.inside)
    copied = call.experts.parts[g.sub.name][layer] if call.experts else None
    joined = copied.with_gate if copied else call.form.router == "with_gate"
    if separate:
        dense = call.feed_forward(x, name, c.shared_width)
        if layer in c.gated_shared and not joined:
            dense = g.multiply(dense, call.dense_gate(x, name))
    y = call.routed(layer, x, name)
    if chains:
        chains.after(g)
    if separate:
        if joined:
            gate = g.slice(g.router_scores, [0, 0, copied.n], [1, call.t, 1]) if copied else call.shared_gate
            dense = g.multiply(dense, g.each(OP.LOGISTIC, gate))
        y = g.add(dense, y)
    return y

"""Write the router and the expert operator of one layer."""
import numpy as np
from flatbuffers import flexbuffers

from .errors import Refused
from .record import scheduled_layers
from .squared_relu import Folded, LABEL
from .graph import INT32, OP, WEIGHT, filled, tfl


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


def write(call, layer, x):
    g, c, t = call.g, call.c, call.t
    m, h, p = c.mixture, c.hidden, f"{layer}.expert_"
    n, k, f = m.experts, m.chosen, m.width
    scores = g.linear(x, g.weight(p + "router", [n, h]))
    ranked = g.softmax(scores) if m.shares == "all" else scores
    # Keep the original gated graph, which takes the sigmoid after TOPK.
    late = m.shares == "sigmoid" and m.gate and not (m.bias or m.total)
    if m.shares == "sigmoid" and not late:
        probabilities = g.each(OP.LOGISTIC, scores)
        ranked = g.add(probabilities, g.weight(p + "bias", [1, 1, n])) if m.bias else probabilities
    short = bool(c.blocks and call.short)
    width = k + (-k % 4) if short else k
    count = g.constant([width], [], INT32)
    values = g.op(OP.TOPK_V2, [ranked, count], [1, t, width], options=tfl.TopKV2OptionsT())
    numbers = g.tensor([1, t, width], INT32)
    g.sub.operators[-1].outputs.append(numbers)
    shares = g.softmax(values) if m.shares == "chosen" else values
    if late:
        shares = g.each(OP.LOGISTIC, values)
    if short:
        # Gather with an aligned vector of indices. The correction affects only rank.
        shares = g.gather(probabilities, g.reshape(numbers, [width]), axis=2)
        if width != k:
            numbers = g.slice(numbers, [0, 0, 0], [1, 1, k])
            shares = g.slice(shares, [0, 0, 0], [1, 1, k])
    elif m.bias:
        shares = picked(g, probabilities, numbers)
    if m.total and (c.blocks or m.gate):
        options = filled(tfl.ReducerOptionsT(), keepDims=True)
        total = g.op(OP.SUM, [shares, g.integers([-1])], [1, t, 1], options=options)
        normalized = g.op(OP.DIV, [shares, g.add(total, g.number(1e-20))], [1, t, k], options=tfl.DivOptionsT())
        shares = normalized if short else g.multiply(normalized, g.number(m.total))
    elif m.total:
        positive = g.op(OP.MAXIMUM, [shares, g.number(2**-14)], [1, t, k])
        shares = g.multiply(g.softmax(g.each(OP.LOG, positive)), g.number(m.total))

    if m.inside:
        if layer not in c.shared_layers or (c.shared_width or c.ffn) != m.inside * f:
            raise Refused("Give each expert layer one dense part of the width of all its pieces together.")
        # Only the routed experts compete in TOPK and share its normalization.
        shape = [1, t, m.inside]
        pieces = g.constant(np.tile(np.arange(n, n + m.inside), t), shape, INT32)
        numbers = g.concat([numbers, pieces], 2)
        if layer in c.gated_shared:
            gate = g.each(OP.LOGISTIC, call.linear(x, f"{layer}.shared_gate", 1))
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
        block = m.block or width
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
    factors = np.full(n, 1. if m.gate else m.square.weight)
    if short:
        factors[:m.experts] *= m.total
    args.append(g.constant(factors, [1, 1, 1, n]))
    # A cache-only prompt can end before the first expert. Then no other slot gives the bare multiplier.
    if short and not m.inside and not scheduled_layers(c.blocks, False) and not isinstance(m.square, Folded):
        g.sub.tensors[args[-1]].name = LABEL + str(m.square.weight)

    attrs = dict(activation=c.activation if m.gate else "gelu_tanh", hidden_dim=f, model_dim=h, num_active_experts=k,
                 num_experts=n, renormalized_top_weights=True, weight_type=f"int{m.bits}")
    model, key = g.model, (b"moe", 1)
    if key not in model.codes:
        model.codes[key] = len(model.codes)
        model.schema.operatorCodes.append(filled(tfl.OperatorCodeT(), builtinCode=OP.CUSTOM, deprecatedBuiltinCode=OP.CUSTOM, customCode=key[0], version=1))
    y = g.tensor([1, t, h])
    options = np.frombuffer(flexbuffers.Dumps(attrs), "u1")
    g.sub.operators.append(filled(tfl.OperatorT(), opcodeIndex=model.codes[key], inputs=args, outputs=[y], customOptions=options))
    return y

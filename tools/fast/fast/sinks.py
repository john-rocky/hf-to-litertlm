"""A learned extra logit per query head. Its value vector is zero."""
import numpy as np

from .errors import Refused
from .graph import OP
from .operators import HIDDEN_16, mask_rows, runtime_bmm
from .precision import LARGEST


def probabilities(scores, sinks, on_best=None):
    """Include the sink in the maximum and denominator of each row."""
    peak = np.maximum(scores.max(-1, keepdims=True), sinks)
    if on_best is not None:
        on_best(peak)
    shares = np.exp(scores - peak)
    return shares / (shares.sum(-1, keepdims=True) + np.exp(sinks - peak))


def softmax(call, scores):
    """Rows within a key head run over query heads first, then tokens.
    Append one score to each masked row and discard its share before the
    bounded value product. The cache and its live range stay unchanged.
    """
    g, heads, t = call.g, call.c.heads, call.t
    shape = g.shapes[scores]
    if getattr(call.form, "flint_sink", None) == "column":
        extra = g.weight(call.layer_name + "sinks", [*shape[:-1], 1])
        return g.slice(g.softmax(g.concat([scores, extra], 3)), [0] * 4, shape)
    # Share a column of zeros across layers. No constant depends on prompt length.
    if not hasattr(call, "sink_zeros"):
        if call.c.cache <= LARGEST:
            column = g.cast(g.reshape(call.input_pos, [1, 1, t, 1]))
            call.sink_zeros = g.multiply(column, g.number(0))
        else:
            column = g.cast(g.multiply(call.input_pos, g.integers([0])))
            call.sink_zeros = g.reshape(column, [1, 1, t, 1])
    return shares(g, scores, call.sink_zeros, g.weight(call.layer_name + "sinks", [1, heads, 1, 1]))


def shares(g, scores, zeros, vector):
    """`zeros` has one number for each token, [1, 1, T, 1], and `vector` one score for each query head."""
    shape, heads, t = g.shapes[scores], g.shapes[vector][1], g.shapes[zeros][2]
    extra = g.op(OP.ADD, [zeros, vector], [1, heads, t, 1])
    extra = g.reshape(extra, [*shape[:-1], 1])
    return g.slice(g.softmax(g.concat([scores, extra], 3)), [0] * 4, shape)


def block(g, q, k, v, mask, live, zeros, vector):
    """softmax(q k^T, masked, with the sink) v for the rows of a draft block, q [1, H, T, D]. No kernel of a whole attention takes a sink."""
    (_, h, t, d), j = g.shapes[q], g.shapes[k][1]
    scores = runtime_bmm(g, g.reshape(q, [1, j, h // j * t, d]), k, live, values=False)
    scores = g.select(mask_rows(g, mask, h // j), scores, g.number(HIDDEN_16))
    return g.reshape(runtime_bmm(g, shares(g, scores, zeros, vector), v, live, values=True), [1, h, t, d])


def stored(layer):
    """Find the constant behind an extra column of the decode softmax."""
    flow, slots = layer.flow, layer.roles.cache
    for step in layer.scores:
        if step.kind != "CONCATENATION" or len(step.inputs) != 2:
            continue
        if not any(s.kind == "SOFTMAX" for s in flow.readers[step.outputs[0]]):
            continue
        if [flow.tensors[i].shape[-1] for i in step.inputs] != [slots, 1]:
            continue
        column = step.inputs[-1]
        if column in flow.fixed and flow.tensors[column].shape == (*flow.tensors[step.inputs[0]].shape[:-1], 1):
            return column
        extra = flow.maker.get(column)
        if extra and extra.kind == "RESHAPE":
            extra = flow.maker.get(extra.inputs[0])
        if extra and extra.kind == "ADD" and extra.inputs[1] in flow.fixed:
            return extra.inputs[1]
        raise Refused(f"Check the extra attention score of layer {layer.layer}.")


def read(layers, weight):
    extra = {x.p + "sinks": weight(x.p + "sinks", value) for x in layers if (value := stored(x)) is not None}
    if extra and len(extra) != len(layers):
        raise Refused("Give every attention layer a sink when one layer has one.")
    return extra


def shortened(open_model, cache):
    """The extra column exists only between CONCATENATION and SLICE."""
    def open_short(sizes):
        if cache in sizes:
            sizes = sizes | {cache + 1: sizes[cache] + 1}
        return open_model(sizes)

    return open_short

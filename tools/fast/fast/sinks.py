"""A learned extra logit per query head. Its value vector is zero."""
import numpy as np

from .errors import Refused
from .graph import OP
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
    vector = g.weight(call.layer_name + "sinks", [1, heads, 1, 1])
    extra = g.op(OP.ADD, [call.sink_zeros, vector], [1, heads, t, 1])
    extra = g.reshape(extra, [*shape[:-1], 1])
    shares = g.softmax(g.concat([scores, extra], 3))
    return g.slice(shares, [0] * 4, shape)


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

"""Every operator that works on the numbers of the tokens has to belong to a part of the decoder that this tool writes.

The comparison number by number (prove.py) does not show this. It keeps the hidden state small, so that the epsilon of the norms counts, and a layer
that cuts its numbers at 1,000 computes the same there as one that does not. The new graph would have no such cut. So the kinds of the operators are
looked at as well: one that no part of the decoder has is refused, however well the numbers agree.
"""
import numpy as np

from .errors import Refused
from .flow import Flow
from .roles import hidden_values

# What a decoder of this family does with the numbers of the tokens, and the operators that exporters write for it. All of them are smooth in the
# numbers, or only put them into another order, so what they do shows at small numbers too. CAST and SELECT_V2 are looked at more closely below.
PARTS = {
    "the table of the tokens": {"EMBEDDING_LOOKUP", "GATHER"},
    "a matrix": {"FULLY_CONNECTED"},
    "a norm": {"SQUARE", "MUL", "MEAN", "SUM", "ADD", "SUB", "SQRT", "RSQRT", "POW", "DIV"},
    "the rotation": {"MUL", "NEG", "ADD", "SUB"},
    "the cache": {"DYNAMIC_UPDATE_SLICE"},
    "the scores": {"BATCH_MATMUL", "MUL", "DIV", "PAD", "ADD", "SELECT_V2", "SOFTMAX"},
    "SiLU": {"LOGISTIC", "MUL"},
    "the other activation, and a gate for each head": {"GELU", "LOGISTIC", "MUL"},
    "another order": {"RESHAPE", "SQUEEZE", "EXPAND_DIMS", "TRANSPOSE", "SLICE", "STRIDED_SLICE", "SPLIT", "SPLIT_V", "CONCATENATION", "PACK", "GATHER", "BROADCAST_TO", "TILE", "CAST"},
}  # fmt: skip
KNOWN = set().union(*PARTS.values())


def check(model):
    """Raises Refused for a model with an operator on the hidden state, on q, k and v, on a cache or on the scores that belongs to no part."""
    for name in model.signature_names:
        from .experts import branches

        call = model.signature(name)
        copied = {o for part in branches(call) for o in part.operators}
        _check(name, Flow(call), copied)


def _check(graph, flow, copied=()):
    from . import mamba, recurrent

    linear = recurrent.operations(flow) | mamba.operations(flow)
    caches = [x for name, x in flow.inputs.items() if name.startswith("kv_cache_")]
    numbers = hidden_values(flow)[0] | flow.forward(caches)[2]
    products = {s.index for s in flow.steps if s.kind == "BATCH_MATMUL"}
    scores = {s.index for s in flow.backward([s.inputs[0] for s in flow.steps if s.kind == "SOFTMAX"], products)[0]}
    states = {x for x, name in flow.outputs.items() if name.startswith(("kv_cache_c_", "kv_cache_lc_", "kv_cache_mc_"))}
    gathered = {s.index for s in flow.backward(states, {s.index for s in flow.steps if s.kind == "CONCATENATION"})[0]}
    padding = {s.outputs[0] for s in flow.steps if states and s.kind == "NOT_EQUAL" and s.inputs[0] == flow.inputs.get("tokens")
               and s.inputs[1] in flow.fixed and flow.size(s.inputs[1]) == 1}
    for s in flow.steps:
        if s.outputs[0] in padding or s.index in linear or s.operator in copied:
            continue
        if linear and s.kind in ("SUB", "ABS", "RESHAPE") and set(s.inputs) <= flow.fixed | padding and s.index in gathered:
            padding.update(s.outputs)
            continue
        if linear and s.kind == "NOT_EQUAL" and s.inputs[0] in padding and flow.number(s.inputs[1]) == 0:
            # The body of a linear block turns its floating token flag back into a boolean.
            padding.update(s.outputs)
            continue
        if s.kind in ("RESHAPE", "CAST", "SUM", "ADD", "EQUAL") and s.inputs[0] in padding and set(s.inputs[1:]) <= flow.fixed:
            padding.update(s.outputs)
            continue
        if not numbers.intersection(s.inputs):
            continue
        whole = s.kind == "CAST" and any(not flow.tensors[x].type.startswith("FLOAT") for x in (*s.inputs, *s.outputs))
        if states and (s.kind == "DEPTHWISE_CONV_2D" or s.kind == "GATHER_ND" and s.index in gathered):
            continue
        if s.kind not in KNOWN or whole:
            raise Refused(f"The layers have an operator {s.kind} (graph {graph}), which is no part of a decoder that this tool writes: the new graph would leave it out.")
        if s.kind == "SELECT_V2" and s.outputs[0] in states and s.inputs[0] not in numbers and s.inputs[2] in flow.fixed:
            if np.isnan(flow.values(s.inputs[2])).all() and flow.maker[s.inputs[1]].kind == "TRANSPOSE":
                continue
        if s.kind == "SELECT_V2" and s.index not in scores:
            raise Refused(f"The layers choose between numbers (SELECT_V2, graph {graph}), and not to hide a score, so this is no part of a decoder that this tool writes.")

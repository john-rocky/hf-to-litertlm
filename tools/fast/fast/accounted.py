"""Every operator that works on the numbers of the tokens has to belong to a part of the decoder that this tool writes.

The comparison number by number (prove.py) does not show this. It keeps the hidden state small, so that the epsilon of the norms counts, and a layer
that cuts its numbers at 1,000 computes the same there as one that does not. The new graph would have no such cut. So the kinds of the operators are
looked at as well: one that no part of the decoder has is refused, however well the numbers agree.
"""
import numpy as np

from .errors import Refused
from .flow import Flow
from .roles import hidden_values
from .rotation import LOOKUPS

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


def token_indices(flow, graph, tokens, index):
    """Track token positions through changes of shape and token numbers through lookup tables."""
    from .simulate import COMPUTE

    if index == tokens:
        return set()
    steps = flow.backward([index])[0]
    casts = {s.index for s in steps if s.kind == "CAST" and all(flow.tensors[x].type in ("INT32", "INT64") for x in (*s.inputs, *s.outputs))}
    original = np.arange(flow.size(tokens))
    current, order = tokens, original
    numbers, constants = None, {}
    for s in sorted(steps, key=lambda s: s.index):
        if not s.inputs:
            return casts
        source = s.inputs[0]
        if s.kind == "GATHER" and s.inputs[1] == current and source in flow.fixed | constants.keys() and len(flow.tensors[source].shape) == 1:
            table = constants[source] if source in constants else flow.values(source)
            if table.dtype.kind != "i":
                return casts
            if numbers is None:
                numbers = table
            elif np.all((numbers >= 0) & (numbers < len(table))):
                numbers = table[numbers]
            else:
                return casts
        elif s.kind == "ADD" and current in s.inputs and not s.operator.option(0, "b"):
            zero = s.inputs[1 - s.inputs.index(current)]
            if zero not in flow.fixed or flow.size(zero) != 1 or flow.values(zero).any():
                return casts
        elif s.kind in ("RESHAPE", "SUB") and set(s.inputs) <= flow.fixed:
            try:
                constants[s.outputs[0]] = COMPUTE[s.kind](s.operator, *map(flow.values, s.inputs))
            except (IndexError, TypeError, ValueError, Refused):
                return casts
            continue
        elif source == current and s.kind in ("TRANSPOSE", "SLICE", "STRIDED_SLICE") and set(s.inputs[1:]) <= flow.fixed | constants.keys():
            try:
                x = order.reshape(flow.tensors[source].shape)
                order = COMPUTE[s.kind](s.operator, x, *(constants[i] if i in constants else flow.values(i) for i in s.inputs[1:])).ravel()
            except (IndexError, TypeError, ValueError, Refused):
                return casts
        elif source != current or s.index not in casts and s.kind not in ("RESHAPE", "SQUEEZE", "EXPAND_DIMS"):
            return casts  # The numerical proof runs the graph with its computed arguments.
        current = s.outputs[0]
    reordered = not np.array_equal(order, original)
    if current != index or numbers is None and not reordered:
        return casts
    for lookup in flow.readers[index]:
        if lookup.kind not in LOOKUPS or lookup.inputs[1 - LOOKUPS[lookup.kind]] != index:
            continue
        table = flow.tensors[lookup.inputs[LOOKUPS[lookup.kind]]]
        if len(table.shape) != 2:
            continue
        rows = min(table.shape[0], len(numbers)) if numbers is not None else 0
        if (reordered or rows and np.any(numbers[:rows] != np.arange(rows))) and flow.outputs.keys() & flow.forward(lookup.outputs)[2]:
            raise Refused(f"The graph {graph} changes token numbers before lookup. The new graph would look up other tokens. Keep the original file.")
    return casts


def check_rounding(flow, graph, step):
    if flow.tensors[step.inputs[0]].type == "FLOAT32" and flow.tensors[step.outputs[0]].type == "FLOAT16":
        if flow.outputs.keys().isdisjoint(flow.forward(step.outputs)[2]):
            return
        products = "FULLY_CONNECTED", "custom operator moe"  # products.fp16 rounds what goes into them; check_half.py looks at each of these places
        if all(s.kind in products and flow.tensors[s.outputs[0]].type == "FLOAT16" for s in flow.readers[step.outputs[0]]):
            return
        raise Refused(f"The graph {graph} rounds intermediate values to 16 bits with CAST. The new graph would skip that rounding. Keep the original file.")


def check(model, front=None, container=None):
    """Raises Refused for a model with an operator on the hidden state, on q, k and v, on a cache or on the scores that belongs to no part."""
    from .experts import branches
    from .recurrent import last_token, token_blocks

    decode = model.signature("decode")
    padding = set() if token_blocks(decode) else None
    if padding is not None and container and not any(op.kind == "custom operator moe" for op in decode.graph.operators):
        from .empty_places import written_there

        token, named = written_there(container)
        if named and token is not None:
            padding.add(token)
    calls = {name: model.signature(name) for name in model.signature_names}
    copied = {name: last_token(call, padding) | {o for part in branches(call) for o in part.operators} for name, call in calls.items()}
    for name, call in calls.items():  # an 8-bit cache is rounded inside its operators
        for o in call.graph.operators:
            if o.kind in ("odml.cache_update", "odml.sdpa_transposed", "odml.runtime_bmm") and any(t.type == "INT8" for t in o.inputs):
                copied[name].update(s for s in model.graph(o.body).operators if s.kind in ("QUANTIZE", "DEQUANTIZE"))
    for name, call in calls.items():
        flow = Flow(call)
        if padding is not None:
            _token_numbers(name, flow, call, *padding)
        _check(name, flow, copied[name], front and front.operators(call))


def _token_numbers(graph, flow, call, padding):
    """A graph may leave the padding token out of its linear blocks by its number. The new graph treats tokens by their number nowhere else,
    and the proof, which draws its tokens, would hardly meet the one that an old graph treats in another way."""
    from . import gated_delta, short_conv

    operators = call.graph.operators
    makers = {t: o for o in operators for t in o.outputs}
    flags = {o.inputs[6] for o in operators if o.kind == gated_delta.NAME and len(o.inputs) == 7}
    linear = set()  # the operators inside the blocks, and the products that put a block's own flag in front of its convolution
    for o in operators:
        if o.kind in (gated_delta.NAME, short_conv.NAME):
            linear.update(map(id, call.graph.model.graph(o.body).operators))
        row = makers.get(o.inputs[0]) if o.kind == short_conv.NAME else None
        mask = makers.get(row.inputs[1]) if row and row.kind == "MUL" else None
        if mask and mask.kind == "RESHAPE" and mask.inputs[0] in flags:
            linear.add(id(row))
    hidden = hidden_values(flow)[0] | flow.forward([x for name, x in flow.inputs.items() if name.startswith("kv_cache_")])[2]
    tokens, known, tables = {flow.inputs["tokens"]}, set(), set()  # the numbers themselves, all that tells something about them, and what they are looked up in
    for s in flow.steps:
        if tokens.intersection(s.inputs):
            table, kind = s.inputs[LOOKUPS[s.kind]] if s.kind in LOOKUPS else None, flow.tensors[s.outputs[0]].type
            whole = kind.startswith("INT")
            if table not in tokens | {None} and not whole and len(flow.tensors[table].shape) == 2 and tables <= {table}:
                tables.add(table)  # the token table. A second list with something for each token would tell tokens apart
                continue
            # A list of other token numbers has to be one that token_indices reads: a constant with one axis.
            listed = table in tokens or table in flow.fixed and len(flow.tensors[table].shape) == 1
            if whole and (listed or s.kind in ("RESHAPE", "SQUEEZE", "EXPAND_DIMS") or s.kind == "CAST" and kind in ("INT32", "INT64")):
                tokens.update(s.outputs)
                continue
            others = set(s.inputs) - tokens
            if s.kind not in ("EQUAL", "NOT_EQUAL") or not others <= flow.fixed or any(np.any(flow.values(x) != padding) for x in others):
                raise Refused(f"The graph {graph} tells other tokens apart than its padding token ({padding}) by their number ({s.kind}). The new graph would not. Keep the original file.")
            known.update(s.outputs)
        elif known.intersection(s.inputs) and id(s.operator) not in linear:
            if hidden.intersection(s.inputs) - known:
                raise Refused(f"The graph {graph} changes what it computes for the padding token ({padding}) outside its linear attention ({s.kind}). The new graph would not. Keep the original file.")
            known.update(s.outputs)


def _check(graph, flow, copied=(), front=None):
    from . import mamba, recurrent

    linear = recurrent.operations(flow) | mamba.operations(flow)
    caches = [x for name, x in flow.inputs.items() if name.startswith("kv_cache_")]
    numbers = hidden_values(flow)[0] | flow.forward(caches)[2]
    casts = set()
    if "tokens" in flow.inputs:
        for s in flow.steps:
            if s.kind not in LOOKUPS or s.outputs[0] not in numbers:
                continue
            table = LOOKUPS[s.kind]
            if s.inputs[table] in flow.fixed and len(flow.tensors[s.inputs[table]].shape) == 2:
                casts.update(token_indices(flow, graph, flow.inputs["tokens"], s.inputs[1 - table]))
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
        if not numbers.intersection(s.inputs) or s.index in casts:
            continue
        if s.kind == "CAST" and not (front and id(s.operator) in front):
            check_rounding(flow, graph, s)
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

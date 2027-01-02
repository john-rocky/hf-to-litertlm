"""Every operator that works on the numbers of the tokens has to belong to a part of the decoder that this tool writes.

The comparison number by number (prove.py) does not show this. It keeps the hidden state small, so that the epsilon of the norms counts, and a layer
that cuts its numbers at 1,000 computes the same there as one that does not. The new graph would have no such cut. So the kinds of the operators are
looked at as well: one that no part of the decoder has is refused, however well the numbers agree.
"""
import numpy as np

from .head_gate import verified
from . import places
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


def lookup_factor(flow, step):
    """Read the claim on a lifted result and check the actual edge and scalar."""
    from .table_lift import LIMIT, PREFIX

    try:
        out, = step.outputs
        name = flow.tensors[out].name
        power, gain = name.removeprefix(PREFIX).split("_")
        power, gain = int(power), float(gain)
        if (name.startswith(PREFIX) and flow.maker[out] is step and 0 < power <= LIMIT and 2.**-14 <= abs(gain * 2.**-power) <= 65504
                and flow.multiplier(out) == gain * 2.**-power):
            return power, gain
    except ValueError:
        pass
    raise Refused("The lifted token lookup needs its exact multiplication before any other use.")


def prompt_factors(flow, hidden):
    """Direct gains on the word vector, after cutting off any picture columns."""
    x = flow.inputs["embeddings"]
    if flow.tensors[x].shape[-1] != hidden:
        rows = [s.outputs[0] for s in flow.readers[x] if s.kind == "SLICE" and flow.tensors[s.outputs[0]].shape[-1] == hidden
                and s.inputs[1] in flow.fixed and not flow.values(s.inputs[1]).any()]
        if len(rows) != 1:
            return set()
        x, = rows
    return {flow.number(s.inputs[1]) for s in flow.readers[x] if s.kind == "MUL" and s.inputs[0] == x and not s.operator.option(0, "b")}


def check(model, front=None, container=None, config=None):
    """Raises Refused for a model with an operator on the hidden state, on q, k and v, on a cache or on the scores that belongs to no part."""
    from . import mamba
    from .experts import branches
    from .recurrent import last_token, token_blocks

    decode = model.signature("decode")
    calls = {name: model.signature(name) for name in model.signature_names}
    masked = {layer.padding for call in calls.values() for layer in getattr(call.graph, "counted", {}).values() if layer.padding is not None}
    padding = masked if masked or any(token_blocks(call) for call in calls.values()) else None
    if padding and len(padding) != 1:
        raise Refused("Use the same padding token in every linear layer and signature.")
    is_mamba = any(n.startswith("kv_cache_mr_") for n in decode.inputs)
    if is_mamba:
        flags = {name: mamba.padding_token(call) for name, call in calls.items()}
        padding = set(flags.values()) - {None}
        if len(padding) > 1:
            raise Refused(f"The Mamba signatures disagree on the padding token {sorted(padding)}.")
    grouped = getattr(getattr(config, "mixture", None), "groups", 1) > 1
    parts = {name: branches(call, grouped=grouped) for name, call in calls.items()}
    if config and config.mixture:
        # Stand-ins are looked up by name. Their scales could hide a wrong shape in the graph.
        for name, found in parts.items():
            for layer, part in zip(config.expert_layers, found):
                block = config.mixture.block_for(layer)
                for codes, scales in zip(part.moe.inputs[3:9:2], part.moe.inputs[4:9:2], strict=True):
                    width = codes.shape[-1]
                    if scales.shape[-1] != width // (block or width):
                        raise Refused(f"Use the configured expert scales for layer {layer + 1} in {name}.")
    copied = {name: last_token(call, padding) | {o for part in parts[name] for o in part.operators} for name, call in calls.items()}
    if padding and container and not any(op.kind == "custom operator moe" for op in decode.graph.operators):
        from .empty_places import written_there

        token, named = written_there(container)
        if named and token is not None and token not in padding:
            raise Refused(f"The file notes name pad_token {token}, but the graph masks token {next(iter(padding))}. "
                          "The runtime fills empty places with the token in the notes, so the state would differ.")
    for name, call in calls.items():  # an 8-bit cache is rounded inside its operators
        for o in call.graph.operators:
            if o.kind in ("odml.cache_update", "odml.sdpa_transposed", "odml.runtime_bmm") and any(t.type == "INT8" for t in o.inputs):
                copied[name].update(s for s in model.graph(o.body).operators if s.kind in ("QUANTIZE", "DEQUANTIZE"))
    for name, call in calls.items():
        flow = Flow(call)
        if padding is not None and "tokens" in flow.inputs:
            _token_numbers(name, flow, call, flags[name] if is_mamba else next(iter(padding)), is_mamba)
        _check(name, flow, copied[name], front and front.operators(call), config)


def _linear_steps(flow, call):
    from . import gated_delta, short_conv

    operators = call.graph.operators
    makers = {t: o for o in operators for t in o.outputs}
    flags = {o.inputs[6] for o in operators if o.kind == gated_delta.NAME and len(o.inputs) == 7}
    linear = {id(makers[call.graph.tensors[i]]) for layer in flow.counted.values() for i in layer.masked_products}
    for o in operators:
        if o.kind in (gated_delta.NAME, short_conv.NAME):
            linear.update(map(id, call.graph.model.graph(o.body).operators))
        row = makers.get(o.inputs[0]) if o.kind == short_conv.NAME else None
        mask = makers.get(row.inputs[1]) if row and row.kind == "MUL" else None
        if mask and mask.kind == "RESHAPE" and mask.inputs[0] in flags:
            linear.add(id(row))
    return linear


def _token_numbers(graph, flow, call, padding, is_mamba=False):
    """Only the recognized state updates may use flags made from token numbers."""
    from . import mamba

    allowed = set()
    if padding is not None:
        allowed = mamba.masked_steps(flow) if is_mamba else _linear_steps(flow, call)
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
            if padding is None:
                raise Refused(f"The graph {graph} uses token numbers outside the token lookup ({s.kind}).")
            if s.kind not in ("EQUAL", "NOT_EQUAL") or not others <= flow.fixed or any(np.any(flow.values(x) != padding) for x in others):
                raise Refused(f"The graph {graph} tells other tokens apart than its padding token ({padding}) by their number ({s.kind}). The new graph would not. Keep the original file.")
            known.update(s.outputs)
        elif known.intersection(s.inputs) and id(s.operator) not in allowed:
            if hidden.intersection(s.inputs) - known:
                if is_mamba:
                    raise Refused(f"The graph {graph} uses the padding token ({padding}) outside the Mamba time step and history ({s.kind}).")
                raise Refused(f"The graph {graph} changes what it computes for the padding token ({padding}) outside its linear attention ({s.kind}). The new graph would not. Keep the original file.")
            known.update(s.outputs)


def output_cap(flow, config):
    """Only the configured output projection may end in a scaled tanh."""
    if not config or not config.logit_cap:
        return None
    if "logits" not in flow.outputs.values():
        return None
    found = flow.logit_cap()
    if not found or found[1:] != (np.float32(config.logit_cap), np.float32(config.logit_scale / config.logit_cap)):
        raise Refused("Check the output multiplier and the final logit cap.")
    return found[0]


def _check(graph, flow, copied=(), front=None, config=None):
    from . import mamba, recurrent

    linear = recurrent.operations(flow) | mamba.operations(flow)
    gates = verified(flow, linear)
    cap = output_cap(flow, config)
    caches = [x for name, x in flow.inputs.items() if name.startswith("kv_cache_") and not (config and name in config.place_ports)]
    numbers = places.numbers(flow, config) if config and config.places else hidden_values(flow)[0] | flow.forward(caches)[2]
    casts = set()
    if "tokens" in flow.inputs:
        for s in flow.steps:
            if s.kind not in LOOKUPS or s.outputs[0] not in numbers:
                continue
            table = LOOKUPS[s.kind]
            if s.inputs[table] in flow.fixed and len(flow.tensors[s.inputs[table]].shape) == 2:
                casts.update(token_indices(flow, graph, flow.inputs["tokens"], s.inputs[1 - table]))
    dash = set()
    if getattr(config, "dash", False):
        from .check_ocr_dash import router_steps
        dash = router_steps(flow, config)
    products = {s.index for s in flow.steps if s.kind == "BATCH_MATMUL"}
    scores = {s.index for s in flow.backward([s.inputs[0] for s in flow.steps if s.kind == "SOFTMAX"], products)[0]}
    states = {x for x, name in flow.outputs.items() if name.startswith(("kv_cache_c_", "kv_cache_lc_", "kv_cache_mc_"))}
    gathered = {s.index for s in flow.backward(states, {s.index for s in flow.steps if s.kind == "CONCATENATION"})[0]}
    padding = {s.outputs[0] for s in flow.steps if states and s.kind == "NOT_EQUAL" and s.inputs[0] == flow.inputs.get("tokens")
               and s.inputs[1] in flow.fixed and flow.size(s.inputs[1]) == 1}
    for s in flow.steps:
        if s.index == cap or s.index in gates or s.outputs[0] in padding or s.index in linear or s.operator in copied:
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
        if s.kind == "RELU" and copied and [r.kind for r in flow.readers[s.outputs[0]]] == ["SQUARE"]:
            continue
        if s.kind in ("ABS", "RELU"):
            raise Refused(f"The layers use {s.kind} outside a recognized softplus or expert branch in graph {graph}.")
        if s.index in dash or config and config.layer_width and config.cap and s.kind == "TANH":
            continue
        if s.kind not in KNOWN or whole:
            raise Refused(f"The layers have an operator {s.kind} (graph {graph}), which is no part of a decoder that this tool writes: the new graph would leave it out.")
        if s.kind == "SELECT_V2" and s.outputs[0] in states and s.inputs[0] not in numbers and s.inputs[2] in flow.fixed:
            if np.isnan(flow.values(s.inputs[2])).all() and flow.maker[s.inputs[1]].kind == "TRANSPOSE":
                continue
        if s.kind == "SELECT_V2" and s.index not in scores:
            raise Refused(f"The layers choose between numbers (SELECT_V2, graph {graph}), and not to hide a score, so this is no part of a decoder that this tool writes.")

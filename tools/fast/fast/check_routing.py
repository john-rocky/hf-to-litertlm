"""Follow the choice of the experts in a stored graph back to its router, and count the pieces of the dense part that stand behind the chosen experts."""
import numpy as np

from .check_choice import Choice
from .check_experts import router, router_source, selection
from .check_file import TYPE, Refused
from .gate import Edges


class UnsupportedRouter(Refused):
    """The graph does more than the independent decoder can reproduce."""


def routing(graph, sub, op, made, attrs, gates, product):
    """Follow the choice and count the dense pieces appended to it."""
    choice = selection(graph, sub, op, made, attrs, product)
    edges = Edges(made, graph, sub)
    top = edges.maker(op.inputs[2], "CONCATENATION")
    if not top:
        return choice, 0, False
    join = edges.maker(op.inputs[1], "CONCATENATION")
    if (len(top.inputs) != 2 or not join or len(join.inputs) < 2
            or any(o.builtinOptions.axis not in (2, -1) or o.builtinOptions.fusedActivationFunction for o in (top, join))):
        raise Refused("Append the dense numbers and shares after the choices along the last axis.")
    chosen, pieces = top.inputs
    piece_shape, pieces = tuple(sub.tensors[pieces].shape), edges.source(pieces)
    ids = sub.tensors[pieces]
    shape = tuple(sub.tensors[chosen].shape)
    k = attrs["num_active_experts"]
    count = int(k - shape[-1]) if len(shape) == 3 else 0
    n = attrs["num_experts"] - count
    rows = n + 4 * (choice.cut is not None)
    if (choice.scores is None or not 1 <= count <= 4 or count >= k
            or product is None or tuple(sub.tensors[product.inputs[1]].shape) != (rows, attrs["model_dim"])
            or tuple(sub.tensors[join.inputs[0]].shape) != shape
            or any(tuple(sub.tensors[i].shape) != (*shape[:-1], k) for i in op.inputs[1:3])):
        raise Refused("Keep the router at its original width and append one to four dense pieces after the routed choices.")
    if (pieces in made or ids.type != TYPE.INT32 or piece_shape != (*shape[:-1], count) or graph.stored(ids) is None
            or not np.all(graph.constant(ids).reshape(-1, count) == np.arange(n, n + count))):
        raise Refused("Number the dense pieces in order after the routed experts for every token.")
    extra = list(map(edges.source, join.inputs[1:]))
    t = sub.tensors[extra[0]]
    sigmoid = made.get(extra[0])
    if choice.cut:
        valid = (len(extra) == count and all(i == extra[0] for i in extra) and tuple(t.shape) == (*shape[:-1], 1)
                 and sigmoid is not None and graph.name(sigmoid) == "LOGISTIC" and sigmoid.inputs[0] == choice.cut.outputs[0])
    elif sigmoid is None:
        valid = len(extra) == 1 and tuple(t.shape) == tuple(ids.shape) and graph.stored(t) is not None and np.all(graph.constant(t) == 1)
    else:
        valid = (len(extra) == count and all(i == extra[0] for i in extra) and tuple(t.shape) == (*shape[:-1], 1)
                 and gates.get(extra[0]) == op.inputs[0])
    if not valid or t.type != TYPE.FLOAT32:
        raise Refused("Give every dense piece the sigmoid of its layer's gate or one when there is no gate.")
    return choice, count, sigmoid is not None


def top_choice(graph, sub, chosen, made):
    chosen = router_source(graph, sub, chosen, made)
    top = made.get(chosen)
    if top and graph.name(top) == "SLICE":
        source, start, size = (sub.tensors[i] for i in top.inputs)
        shape = tuple(sub.tensors[chosen].shape)
        if (len(shape) != 3 or tuple(source.shape) != (*shape[:2], shape[2] + (-shape[2] % 4))
                or graph.stored(start) is None or not np.array_equal(graph.constant(start), [0, 0, 0])
                or graph.stored(size) is None or not np.array_equal(graph.constant(size), shape)):
            raise Refused("Keep the first routed indices of each token.")
        top = made.get(chosen := top.inputs[0])
    if top and graph.name(top) == "TOPK_V2" and chosen != top.outputs[1]:
        raise Refused("Use the indices of TOPK for expert numbers.")
    return top


def scheduled_routing(graph, sub, op, made, attrs):
    """Follow a scheduled block's TOPK or pairwise ranks, before any appended dense pieces."""
    def pick(ids, n):
        top = top_choice(graph, sub, ids, made)
        if top and graph.name(top) == "CAST":
            choice = Choice(made, ids, n, graph, sub)
            if not choice.by_rank:
                raise Refused("Check the pairwise expert ranks.")
            return choice
        return top

    top = made.get(op.inputs[2])
    if not top or graph.name(top) != "CONCATENATION":
        return pick(op.inputs[2], attrs["num_experts"]), 0, False
    join = made.get(op.inputs[1])
    if (len(top.inputs) != 2 or not join or graph.name(join) != "CONCATENATION" or len(join.inputs) < 2
            or any(o.builtinOptions.axis not in (2, -1) or o.builtinOptions.fusedActivationFunction for o in (top, join))):
        raise Refused("Append the dense numbers and shares after the choices along the last axis.")
    chosen, pieces = top.inputs
    ids = sub.tensors[pieces]
    shape = tuple(sub.tensors[chosen].shape)
    k = attrs["num_active_experts"]
    count = int(k - shape[-1]) if len(shape) == 3 else 0
    n = attrs["num_experts"] - count
    top = pick(chosen, n)
    ranked = isinstance(top, Choice)
    product = router(graph, sub, op, made)
    if (not top or not ranked and graph.name(top) != "TOPK_V2" or not 1 <= count <= 4 or count >= k
            or product is None or tuple(sub.tensors[product.inputs[1]].shape) != (n, attrs["model_dim"])
            or tuple(sub.tensors[top.scores if ranked else top.inputs[0]].shape) != (*shape[:-1], n) or tuple(sub.tensors[join.inputs[0]].shape) != shape
            or any(tuple(sub.tensors[i].shape) != (*shape[:-1], k) for i in op.inputs[1:3])):
        raise Refused("Keep the router at its original width and append one to four dense pieces after TOPK.")
    if (pieces in made or ids.type != TYPE.INT32 or tuple(ids.shape) != (*shape[:-1], count) or graph.stored(ids) is None
            or not np.all(graph.constant(ids).reshape(-1, count) == np.arange(n, n + count))):
        raise Refused("Number the dense pieces in order after the routed experts for every token.")
    extra = join.inputs[1:]
    t = sub.tensors[extra[0]]
    sigmoid = made.get(extra[0])
    if sigmoid is None:
        valid = len(extra) == 1 and tuple(t.shape) == tuple(ids.shape) and graph.stored(t) is not None and np.all(graph.constant(t) == 1)
    else:
        gate = made.get(sigmoid.inputs[0])
        valid = (len(extra) == count and all(i == extra[0] for i in extra) and tuple(t.shape) == (*shape[:-1], 1)
                 and graph.name(sigmoid) == "LOGISTIC" and gate is not None and graph.name(gate) == "FULLY_CONNECTED"
                 and gate.inputs[0] == op.inputs[0] and tuple(sub.tensors[gate.inputs[1]].shape) == (1, attrs["model_dim"])
                 and sub.tensors[gate.inputs[1]].type == TYPE.FLOAT32 and graph.stored(sub.tensors[gate.inputs[1]]) is not None
                 and not getattr(gate.builtinOptions, "fusedActivationFunction", 0) and all(i < 0 for i in gate.inputs[2:]))
    if not valid or t.type != TYPE.FLOAT32:
        raise Refused("Give every dense piece the sigmoid of its layer's gate or one when there is no gate.")
    return top, count, sigmoid is not None

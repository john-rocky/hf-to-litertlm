"""Trace every use of a shifted constant to a choice of indices."""
import numpy as np

from .check_choice import Choice
from .errors import Refused
from .gate import Edges
from .moe import MOE

UNSAFE = "The expert bias must affect only ranking. Check the mixing weights and the group mask."


def require(condition):
    if not condition:
        raise Refused(UNSAFE)


def choices(graph, reader=None):
    """Read both the writer's tensors and the independent checker's tensor numbers."""
    from flatbuffers import flexbuffers
    from .check_file import is_moe

    made = {t: op for op in graph.operators for t in op.outputs}
    sub = graph if reader else None
    edges = Edges(made, reader, sub)
    # The awake chains replay banks with one dummy index. They have no router.
    for op in getattr(graph, "layer_ops", graph.operators):
        if not (is_moe(reader, op) if reader else op.kind == MOE):
            continue
        ids = op.inputs[2]
        if joined := edges.maker(ids, "CONCATENATION"):
            ids = joined.inputs[0]
        attrs = flexbuffers.Loads(op.customOptions.tobytes()) if reader else op.attributes
        n = attrs["num_experts"] - (attrs["num_active_experts"] - edges.shape(ids)[-1])
        if cut := edges.maker(ids, "SLICE"):
            ids = cut.inputs[0]
        yield Choice(made, ids, n, reader, sub)


def prove(graph, choice, row=None):
    """The only information allowed out of a comparison is an index.

    A group gets the sum of exactly two translated scores. Its mask either
    selects corrected scores or precedes a second use of the same bias.
    """
    bias, made = choice.correction, choice.made
    edges = Edges(made, choice.graph, choice.sub)
    allowed = set(choice.steps)
    bottom = -float(np.finfo("f4").max)
    require(bias is not None and bias not in graph.inputs and bias not in made and edges.dtype(bias) == "FLOAT32")
    if row is None:
        require(edges.stored(bias))
        row = edges.values(bias)
    require(row.size == choice.n and np.isfinite(row).all())

    def source(t):
        steps = []
        result = edges.source(t, steps)
        allowed.update(map(id, steps))
        return result

    def take(t, kind):
        op = made.get(source(t))
        require(op and edges.kind(op) == kind)
        allowed.add(id(op))
        return op

    def corrected(t):
        add = take(t, "ADD")
        require(not edges.fused(add) and len(add.inputs) == 2)
        a, b = map(source, add.inputs)
        require(bias in (a, b))
        return b if a == bias else a

    def scalar(t):
        require(t not in made and edges.stored(t) and edges.values(t).size == 1)
        return edges.values(t).item()

    def masked(t):
        op = take(t, "SELECT_V2")
        condition, active, hidden = op.inputs
        require(scalar(hidden) == bottom)
        # Even adding the largest correction leaves every hidden score
        # strictly below the smallest possible visible score.
        require(bottom + float(row.max()) < float(row.min()) and np.max(np.abs(row)) < -bottom/2)
        pending, seen, tops = [condition], set(), set()
        while pending:
            x = pending.pop()
            if x in seen or x not in made:
                continue
            seen.add(x)
            parent = made[x]
            if edges.kind(parent) == "TOPK_V2":
                require(x == parent.outputs[1])
                tops.add(parent)
            else:
                pending.extend(parent.inputs)
        require(len(tops) == 1)
        top, = tops
        allowed.add(id(top))
        total = take(top.inputs[0], "SUM")
        pair, axis = total.inputs
        require(edges.shape(pair)[-1] == 2 and scalar(axis) in (-1, len(edges.shape(pair)) - 1))
        grouped = source(pair)
        require(grouped in made)
        if edges.kind(made[grouped]) == "TOPK_V2":
            two = take(grouped, "TOPK_V2")
            require(grouped == two.outputs[0] and scalar(two.inputs[1]) == 2)
            grouped = source(two.inputs[0])
        return source(active), grouped

    scores = source(choice.scores)
    require(scores in made)
    if not choice.by_rank:
        take(choice.ids, "TOPK_V2")
    if edges.kind(made[scores]) == "SELECT_V2":
        active, grouped = masked(scores)
        require(active == grouped)
        probabilities = corrected(active)
    else:
        probabilities = corrected(scores)
        if made.get(probabilities) and edges.kind(made[probabilities]) == "SELECT_V2":
            probabilities, grouped = masked(probabilities)
            require(corrected(grouped) == probabilities)
    require(probabilities in made and edges.kind(made[probabilities]) == "LOGISTIC")
    shifted = {bias}
    for op in graph.operators:
        if not shifted.intersection(op.inputs):
            continue
        require(id(op) in allowed)
        shifted.update(op.outputs[:1] if edges.kind(op) == "TOPK_V2" else op.outputs)
        shifted.discard(choice.best)
    require(not shifted.intersection(graph.outputs))


def planned(data, replacements):
    """Prove the links before binding the named weights, including in prompt graphs."""
    from .container import Source
    from .graph import WEIGHT
    from .old_graph import Model

    model = Model(Source(data))
    decoded = set()
    for name in model.signature_names:
        graph = model.signature(name).graph
        pending = {t: t.name.removeprefix(WEIGHT) for t in graph.tensors if t.name.removeprefix(WEIGHT) in replacements}
        for choice in choices(graph):
            if choice.correction in pending:
                key = pending.pop(choice.correction)
                prove(graph, choice, np.frombuffer(replacements[key].codes(0, 1), "<f4"))
                if name == "decode":
                    decoded.add(key)
        require(not pending)
    require(decoded == replacements.keys())


def checked(model, changed):
    """Check all signatures and reject other tensors overlapping the shifted bytes."""
    from .contract import with_bodies

    valid, graphs = set(), set()
    for name in model.signature_names:
        graph = model.signature(name).graph
        graphs.update(with_bodies(graph))
        for choice in choices(graph):
            t = choice.correction
            if t is not None and t.place[:2] in changed:
                prove(graph, choice)
                valid.add(t)
    require({t.place[:2] for t in valid} == set(changed))
    for graph in graphs:
        for t in graph.tensors:
            if t not in valid and t.place:
                begin, size, _ = t.place
                require(not any(at < begin + size and begin < at + count for at, count in changed))


def rows(model):
    """One position per mixture, in execution order. Prompt graphs may end early."""
    def row(graph):
        return [c.correction for c in choices(graph)]

    result = {name: row(model.signature(name).graph) for name in model.signature_names}
    for tensors in result.values():
        require(len(tensors) <= len(result["decode"]))
        for t, other in zip(tensors, result["decode"]):
            require(t is other or t is not None and other is not None and t.values().tobytes() == other.values().tobytes())
    return result


def translations(model, other=None, *, automatic=False):
    """Stored byte ranges and their replacements. Each layer has one row across signatures."""
    from .expert_bias import centred, same

    original = rows(model)
    target = rows(other) if other else None
    if target:
        require(len(original["decode"]) == len(target["decode"]))
    patches, changed = {}, set()
    for i, t in enumerate(original["decode"]):
        if t is None:
            if target:
                require(target["decode"][i] is None)
            continue
        x = t.values().ravel()
        if target:
            new = target["decode"][i]
            require(new is not None)
            y = new.values().ravel()
        else:
            y = centred(x, automatic=automatic)
        if x.tobytes() == y.tobytes():
            continue
        if not same(x, y):
            raise Refused("The expert bias must change by exactly one number per layer.")
        changed.add(i)
        for signature in original.values():
            if i < len(signature):
                key = signature[i].place[:2]
                require(patches.setdefault(key, y.tobytes()) == y.tobytes())
    if changed:
        checked(model, patches)
        if target:
            checked(other, {ts[i].place[:2] for ts in target.values() for i in changed if i < len(ts)})
    return patches


def comparison(file, indexes):
    """Prove the links in the actual graph under comparison, including private CPU views."""
    graph = file.decoder
    valid, storage = set(), {}
    for name in graph.signatures:
        sub = graph.subgraph(name)
        seen = set()
        for i, choice in enumerate(choices(sub, graph)):
            if i in indexes:
                prove(sub, choice)
                seen.add(i)
                t = sub.tensors[choice.correction]
                valid.add(id(t))
                storage[graph.place(t)] = graph.stored(t)
        if name == "decode":
            require(seen == indexes)
    for sub in graph.model.subgraphs:
        for t in sub.tensors:
            if id(t) not in valid and (data := graph.stored(t)) is not None:
                require(not any(np.shares_memory(data, row) for row in storage.values()))


def checkpoint(file, decoded, sources, own):
    """The numerical router probes cannot rule out every use of a shifted constant."""
    shifted = {layer for layer, parts in decoded.items() if layer % own in sources and parts["up"].bias is not None
               and not np.array_equal(parts["up"].bias, sources[layer % own].bias)}
    if shifted:
        comparison(file, {i for i, layer in enumerate(decoded) if layer in shifted})


def guard(model):
    """A header edit alone must not put coarse scores into half precision."""
    from .expert_bias import FORM, centred

    if MOE in model.codes:
        for name in model.signature_names:
            for choice in choices(model.signature(name).graph):
                t = choice.correction
                if t is not None and choice.kind(choice.made.get(choice.uncorrected)) == "SOFTMAX":
                    raise Refused("The corrected softmax router needs 32-bit activations because its selected probabilities can all round to zero.")
                if t is not None and t.place:
                    x = t.values()
                    if centred(x, automatic=True) is not x:
                        raise Refused(f"The expert router loses score differences in 16 bits. Keep 32-bit activations. "
                                      f"Use {FORM} to remove the large bias offset.")


def match(old, new, before, after):
    """Compare every fingerprint field. Only a proven ranking row may differ."""
    from .expert_bias import same

    if len(before) != len(after):
        return None
    changes = set()
    for i, ((a, x), (b, y)) in enumerate(zip(before, after)):
        if a != b or x[:-1] != y[:-1]:
            return None
        if x[-1] != y[-1]:
            if x[-1] is None or y[-1] is None or not same(np.frombuffer(x[-1], "<f4"), np.frombuffer(y[-1], "<f4")):
                return None
            changes.add(i)
    if changes:
        comparison(old, changes)
        comparison(new, changes)
    return len(changes)

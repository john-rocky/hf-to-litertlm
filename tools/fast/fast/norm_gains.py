"""Find the gains of the norms: the products of the hidden state with a constant row."""
from .flow import ROOTS
from .moe import MOE


def products(flow):
    """The steps that multiply by a matrix of the model, as numbers of the Flow; also in a graph that only names its matrices, as the writer proves it."""
    return {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED" and s.inputs[1] not in flow.maker and s.inputs[1] not in flow.inputs.values()}


def gains(flow, tokens, equal=False):
    """{index of the step: value} for every product of the hidden state with a constant row of different numbers. With `equal` a row of
    equal numbers counts too where it ends a norm."""
    found, a_row = {}, lambda x, least: x in flow.fixed and flow.size(x) >= least and flow.size(x) == max(flow.tensors[x].shape)
    # The expert numbers multiply a one-hot mask before a sum. They are not a norm gain.
    indices = [s.inputs[2] for s in flow.steps if s.kind == MOE]
    routing = {s.index for s in flow.backward(indices, products(flow))[0]} if indices and any(s.kind == "SIGN" for s in flow.steps) else set()
    row = lambda x: a_row(x, 16)
    # A gain on q or k can be shorter. Check both the head width and the norm.
    head = next((flow.tensors[x].shape[-1] for name, x in flow.inputs.items() if name.startswith("kv_cache_k_") and len(flow.tensors[x].shape) == 4), 16)
    for s in flow.steps:
        if s.kind != "MUL" or s.index in routing or not tokens.intersection(s.inputs):
            continue
        for x in s.inputs:
            if not a_row(x, 2 if equal else min(head, 16)):  # a group of channels may be smaller than a hidden state ever is
                continue
            numbers = flow.values(x)
            if numbers.min() == numbers.max():  # another row of equal numbers than the one behind a norm is a part of the graph
                step, gain = next(behind_groups(flow, s, row), (s, x)) if equal and ends_norm(flow, s, x) else (s, None)
                if gain is not None and (row(gain) or flow.size(gain) == head):
                    found[step.index] = gain
            elif row(x) or flow.size(x) == head and ends_norm(flow, s, x):
                found[s.index] = x
    return found


def behind_groups(flow, step, row):
    """(step, its row) for the product that follows a norm over groups of channels: the groups are laid side by side again, and one row holds the
    gain of all channels."""
    for shape in flow.readers[step.outputs[0]]:
        for after in flow.readers[shape.outputs[0]] if shape.kind == "RESHAPE" else ():
            yield from ((after, x) for x in after.inputs if after.kind == "MUL" and row(x))


def ends_norm(flow, step, gain):
    """Whether `step` multiplies a number that was divided by the root of its mean square by the row `gain`. A norm with an epsilon beyond 1e6
    only lets the numbers pass, and has no gain."""
    for x in step.inputs:
        whole = flow.maker.get(x) if x != gain else None
        for root in map(flow.maker.get, whole.inputs) if whole and whole.kind in ("MUL", "DIV") else ():
            if root and root.kind in ROOTS:
                sums = [s for s in map(flow.maker.get, root.inputs) if s]
                return all(n <= 1e6 for _, n in flow.numbers_of(sums, ("ADD", "MAXIMUM")))
    return False

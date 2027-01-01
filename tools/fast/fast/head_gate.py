"""Write the head activation and recognize the entire softplus before allowing its operators."""
from .errors import Refused
from .graph import OP


def activate(g, z, function):
    if function == "sigmoid":
        return g.each(OP.LOGISTIC, z)
    tail = g.each(OP.EXP, g.each(OP.NEG, g.each(OP.ABS, z)))
    return g.add(g.each(OP.RELU, z), g.each(OP.LOG, g.add(tail, g.number(1.))))


def expression(flow, projection, products=None):
    """Return the steps of a softplus with a single input and a per-head multiplier."""
    found = set()

    def next_step(x, kind):
        steps = [s for s in flow.readers[x] if s.kind == kind]
        if kind in ("RESHAPE", "MUL") and len(steps) > 1:
            raise Refused("Use each softplus gate only in its own attention layer.")
        if len(steps) != 1:
            raise Refused(f"The softplus head gate needs one {kind} at this step.")
        found.add(steps[0].index)
        return steps[0]

    z = projection.outputs[0]
    if sorted(s.kind for s in flow.readers[z]) != ["ABS", "RELU"]:
        raise Refused("Both branches of a softplus must use the same projection.")
    relu = next_step(z, "RELU")
    absolute = next_step(z, "ABS")
    negative = next_step(absolute.outputs[0], "NEG")
    tail = next_step(negative.outputs[0], "EXP").outputs[0]
    inside = next_step(tail, "ADD")
    if inside.inputs[0] != tail or flow.number(inside.inputs[1]) != 1:
        raise Refused("Add one inside the logarithm of the softplus head gate.")
    log = next_step(inside.outputs[0], "LOG").outputs[0]
    outside = next_step(log, "ADD")
    if outside.inputs != [relu.outputs[0], log]:
        raise Refused("Add RELU and LOG to finish the softplus head gate.")
    x = outside.outputs[0]
    reshape = next_step(x, "RESHAPE")
    factor = reshape.outputs[0]
    times = next_step(factor, "MUL")
    shape = flow.tensors[factor].shape
    if (times.inputs[1] != factor or shape[-1] != 1 or flow.tensors[times.inputs[0]].shape[:-1] != shape[:-1]
            or flow.size(z) != flow.size(factor)):
        raise Refused("Multiply every head by its gate before the output projection.")
    heads = attention(flow, times.inputs[0])
    if not heads:
        raise Refused("Multiply the attention result by the softplus gate before the output projection.")
    if products is None:
        products = {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED"}
    sources = flow.backward(heads.inputs, products)[1]
    state = projection.inputs[0]
    if not sources or any(s.inputs[0] != state for s in sources):
        if state in flow.backward([s.inputs[0] for s in sources], products)[2]:
            raise Refused("Read the softplus gate input after the attention norm.")
        raise Refused("Project the softplus gate from the input of its own attention layer.")
    y = times.outputs[0]
    while len(flow.readers[y]) == 1 and flow.readers[y][0].kind == "RESHAPE":
        y = flow.readers[y][0].outputs[0]
    next_step(y, "FULLY_CONNECTED")
    return found


def attention(flow, value):
    """Trace the heads back through changes of layout to softmax times v."""
    step = flow.maker.get(value)
    while step and step.kind in ("RESHAPE", "TRANSPOSE"):
        step = flow.maker.get(step.inputs[0])
    if step and step.kind == "BATCH_MATMUL":
        weights = flow.maker.get(step.inputs[0])
        if weights and weights.kind == "SOFTMAX":
            return step


def verified(flow, linear=()):
    steps = set()
    products = {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED"}
    for times in flow.steps:
        if times.kind != "MUL" or times.index in linear:
            continue
        heads = attention(flow, times.inputs[0])
        if not heads:
            continue
        branch, projections, _ = flow.backward(times.inputs[1:], products)
        if any(s.index in linear for s in branch) or not any(s.kind == "ABS" for s in branch):
            continue
        if len(projections) != 1 or projections[0].index in linear:
            raise Refused("Use one projection for the softplus head gate.")
        steps.update(expression(flow, projections[0], products))
    return steps

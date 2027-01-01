"""Short convolutions in a mixed decoder.

The state keeps a * c for the last L - 1 tokens, oldest first. In the open graph time is the last axis, in the composite it is
the middle one. The filter always goes from oldest to newest, even when it too has to change axes.
"""
from collections import defaultdict

import numpy as np

from .conv_state import NAME
from .errors import Refused
from .graph import BOOL, INT32, OP, WEIGHT, filled, tfl
from .old_graph import constant
from .stored import StoredFilter, StoredRow


def history(c, value):
    """Either order of the port, as [1, L - 1, hidden]. Exchanging the axes twice gives the original order."""
    return value.swapaxes(1, 2) if value.shape[1] == (c.channels if c.linear_heads or c.mamba_heads else c.hidden) else value


def ports(signature, c):
    """Every graph takes and gives the same states, and a composite takes exactly the inputs that the kernel reads."""
    parts = ("c",) if not c.linear_heads else (c.state_prefix + "c", c.state_prefix + "r")
    wanted = {f"kv_cache_{part}_{i}" for i in range(c.layers) for part in (parts if i in c.conv_layers else "kv")} | {*c.place_ports}
    for side in signature.inputs, signature.outputs:
        if {n for n in side if n.startswith("kv_cache_")} != wanted:
            raise Refused(f"The states of {signature.name} are not those of the decoder.")
    if c.linear_heads:
        from . import recurrent

        return recurrent.ports(signature, c)
    t, n, length = signature.inputs["input_pos"].shape[0], c.hidden, c.conv_length
    state = (1, length - 1, n)
    fused = [o for o in signature.graph.operators if o.kind == NAME]
    lanes = {signature.inputs[f"kv_cache_c_{i}"]: i for i in c.conv_layers}
    # Each projection follows the residual of the previous layer. Even exchanging both ports of two layers is wrong.
    order = [lanes[x] for o in signature.graph.operators if o.kind in (NAME, "CONCATENATION") for x in o.inputs if x in lanes]
    if order != list(c.conv_layers):
        raise Refused(f"The convolution states of {signature.name} are not read in layer order.")
    for layer in c.conv_layers:
        port = f"kv_cache_c_{layer}"
        old, new = signature.inputs[port], signature.outputs[port]
        if old.shape != new.shape or old.type != new.type or old.type != "FLOAT32" or old.shape != (state if fused else (1, n, length - 1)):
            raise Refused(f"The shape or type of {port} in {signature.name} does not fit its convolution.")
        if not fused:
            continue
        op = next((o for o in fused if len(o.inputs) >= 3 and o.inputs[1] is old), None)
        shapes = [(1, t, 3 * n), state, (1, length, n)] + ([(1,)] if t > 1 else [])
        if (op is None or op.attributes != {"conv_L_cache": length} or type(op.attributes["conv_L_cache"]) is not int
                or any(x is None for x in op.inputs) or [x.shape for x in op.inputs] != shapes
                or [x.shape for x in op.outputs] != [(1, t, n), state]
                or op.outputs[1] is not new or any(x.type != "FLOAT32" for x in op.inputs[:3] + op.outputs)
                or t > 1 and op.inputs[3].type != "INT32"):
            raise Refused(f"The operator for {port} in {signature.name} does not have the inputs, outputs and length of {NAME}.")
        body = old.model.graph(op.body)
        if [(x.shape, x.type) for x in body.inputs + body.outputs] != [(x.shape, x.type) for x in op.inputs + op.outputs]:
            raise Refused(f"The body of {NAME} in {signature.name} has different ports from its operator.")
        thirds(body, body.inputs[0], n)
        same_filter(body, op.inputs[2])
    if fused and len(fused) != len(c.conv_layers):
        raise Refused(f"The number of convolutions in {signature.name} differs from its number of states.")


def same_filter(body, weight):
    """Where the depthwise operator takes the constant directly, its bytes must match the composite's third input."""
    for op in body.operators:
        if op.kind != "DEPTHWISE_CONV_2D":
            continue
        kernel = op.inputs[1]
        if kernel is None or weight is None:
            raise Refused("The depthwise convolution needs a filter.")
        if kernel.place and weight.place:
            if kernel.type == "INT8" and weight.type == "FLOAT32" and StoredFilter(body, kernel).floats().tobytes() == weight.values().tobytes():
                continue
            if kernel.type == weight.type and kernel.values().tobytes() == weight.values().tobytes():
                continue
        elif kernel.name.startswith(WEIGHT) and kernel.name == weight.name:
            continue
        raise Refused("The filter of the depthwise convolution differs from the one a GPU reads.")


def thirds(graph, joined, width):
    """Check the order even for a and c: their product alone can never tell an exchange."""
    cuts = {}
    for o in graph.operators:
        if o.kind == "SLICE" and o.inputs[0] is joined:
            cuts[o.outputs[0]] = o.inputs[1].values().tolist()
    pairs = [o for o in graph.operators if o.kind == "MUL" and all(x in cuts for x in o.inputs)]
    if len(pairs) != 1 or [cuts[x] for x in pairs[0].inputs] != [[0, 0, 0], [0, 0, 2 * width]]:
        raise Refused("The convolution does not multiply the first and third parts of its input in that order.")
    return pairs[0].outputs[0]


class Filters:
    """Find each filter from the state it reads, including the seven separate rows of a prompt in LFM3."""

    def __init__(self, signature, width):
        self.graph, self.width = signature.graph, width
        self.made, self.read = {}, defaultdict(list)
        for o in self.graph.operators:
            for x in o.inputs:
                self.read[x].append(o)
            for x in o.outputs:
                self.made[x] = o

    def get(self, state, last=False):
        uses = [o for o in self.read[state] if o.kind != "SLICE"]
        if len(uses) != 1:
            raise Refused("A convolution state does not belong to one layer.")
        op = uses[0]
        if op.kind == NAME and len(op.inputs) >= 3 and op.inputs[1] is state:
            same_filter(self.graph.model.graph(op.body), op.inputs[2])
            return [op.inputs[2]]
        if op.kind != "CONCATENATION" or op.inputs[0] is not state or len(op.inputs) != 2:
            raise Refused("A layer keeps a state other than keys, values or a short convolution.")
        joined = op.outputs[0]
        move = self.made[op.inputs[1]]
        product = self.made[move.inputs[0]]
        if product.kind == "MUL" and self.made[product.inputs[0]].kind == "MUL":
            product = self.made[product.inputs[0]]  # the mask follows a * c
        row = self.made[product.inputs[0]].inputs[0]
        if thirds(self.graph, row, self.width) is not product.outputs[0]:
            raise Refused("The convolution state does not keep the product of the first and third parts.")
        weights = []
        for o in self.read[state] + self.read[joined]:
            if o.kind == "RESHAPE":
                for turn in self.read[o.outputs[0]]:
                    for conv in self.read[turn.outputs[0]]:
                        if conv.kind == "DEPTHWISE_CONV_2D":
                            weights.append(conv.inputs[1])
            if o.kind == "MUL":
                weights.append(o.inputs[1])
            if o.kind == "SLICE":
                weights.extend(m.inputs[1] for m in self.read[o.outputs[0]] if m.kind == "MUL")
        weights.extend(m.inputs[1] for m in self.read[op.inputs[1]] if m.kind == "MUL")
        if not weights and not last:
            raise Refused("The filter of a short convolution was not found.")
        return weights

    def numbers(self, tensors, length):
        n = self.width
        if not all(constant(self.graph, t) and t.type == "FLOAT32" for t in tensors):
            raise Refused("A convolution needs a constant filter of 32-bit numbers.")
        shapes = [t.shape for t in tensors]
        if shapes == [(1, n, length)]:
            return tensors[0].values()[0].T
        if shapes in ([(1, length, 1, n)], [(1, 1, length, n)], [(1, length, n)], [(1, n, 1)] * length):
            return np.concatenate([t.values().reshape(-1, n) for t in tensors])
        raise Refused("The shape of a convolution filter does not fit its state.")


def weights(model, roles, width):
    """The weights of decode in time order. Prompts have to use the very same bytes, even where they store them elsewhere."""
    result, known = {}, {}
    for name in ["decode", *(n for n in model.signature_names if n != "decode")]:
        s = model.signature(name)
        reader = Filters(s, width)
        for layer in roles.conv:
            port, key = f"kv_cache_c_{layer}", f"{layer}.filter"
            if port not in s.inputs:
                raise Refused(f"The graph {name} has no state {port}.")
            state = s.inputs[port]
            if not result:
                length = min(state.shape[1:]) + 1
                if length not in (3, 7):
                    raise Refused("This tool takes short convolutions over three or seven tokens.")
            last = layer == roles.layers - 1 and name != "decode" and "logits" not in s.outputs
            try:
                tensors = reader.get(state, last)
            except (KeyError, IndexError, AttributeError, TypeError):
                raise Refused(f"The steps of the convolution for {port} in {name} do not fit a short convolution.") from None
            if not tensors:
                continue
            numbers = reader.numbers(tensors, length)
            if name == "decode":
                runs = None
                if tensors[0].shape == (1, width, length):
                    runs = [(i * length + j, 1) for j in range(length) for i in range(width)]
                result[key] = StoredRow(s.graph, tensors[0], runs)
                known[key] = numbers.tobytes()
            elif numbers.tobytes() != known[key]:
                raise Refused(f"The filter of layer {layer} in {name} differs from that of decode.")
    return length, result


def real_tokens(g, mask, t):
    """One flag for each token, and the number of real tokens. Token zero can be a word."""
    if g.types[mask] != BOOL:
        mask = g.op(OP.GREATER, [mask, g.number(-1000)], g.shapes[mask], BOOL)
    flags = g.op(OP.REDUCE_ANY, [mask, g.integers([3])], [1, 1, t], BOOL, tfl.ReducerOptionsT())
    flags = g.cast(g.reshape(flags, [1, t, 1]))
    count = g.op(OP.SUM, [flags, g.integers([1, 2])], [1], options=tfl.ReducerOptionsT())
    return flags, g.cast(count, INT32)


def last_rows(g, joined, kept, count):
    """Keep the history behind the real rows only."""
    if count is None:
        return g.slice(joined, [0, 1, 0], [1, kept, g.shapes[joined][-1]])
    return g.gather(joined, g.add(g.integers(range(kept)), count), 1)


def depthwise(g, joined, name, length):
    """Bind the same constant in both graphs so a CPU can use its fast depthwise kernel."""
    _, rows, n = g.shapes[joined]
    t = rows - length + 1
    options = filled(tfl.DepthwiseConv2DOptionsT(), padding=tfl.Padding.VALID, strideW=1, strideH=1, depthMultiplier=1)
    kernel = g.weight(name, [1, length, 1, n])
    inputs = [g.reshape(joined, [1, rows, 1, n]), kernel, g.constant(np.zeros(n), [n])]
    y = g.op(OP.DEPTHWISE_CONV_2D, inputs, [1, t, 1, n], options=options)
    return g.reshape(y, [1, t, n])


def step(g, row, state, weight, count=None):
    """Keep the arithmetic of the open file inside the composite, including the order of addition on a CPU."""
    _, kept, n = g.shapes[state]
    t, length = g.shapes[row][1], kept + 1

    def body(b, row, state, w, count=None):
        shape = [1, t, n]
        a, gate, c = [b.slice(row, [0, 0, at], shape) for at in (0, n, 2 * n)]
        joined = b.concat([state, b.multiply(a, c)], 1)
        new = last_rows(b, joined, kept, count)
        if length == 3:
            y = depthwise(b, joined, g.sub.tensors[weight].name.removeprefix(WEIGHT), length)
        elif t == 1:
            products = b.transpose(b.multiply(joined, w), [0, 2, 1])
            y = b.op(OP.SUM, [products, b.integers([2])], [1, n], options=tfl.ReducerOptionsT())
        else:
            for j in range(length):
                part = b.multiply(b.slice(joined, [0, j, 0], shape), b.slice(w, [0, j, 0], [1, 1, n]))
                y = b.add(y, part) if j else part
        return [b.multiply(gate, y), new]

    inputs = [row, state, weight] + ([] if count is None else [count])
    return g.composite(NAME, inputs, [[1, t, n], g.shapes[state]], {"conv_L_cache": length}, body)

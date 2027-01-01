"""Keep expert tables in use during long prompts. Only the next mixture reads the extra sum.

The layer checks see the original graph after the chain has been proved.
The evaluators still execute the actual operators.
"""
from collections import Counter
from copy import copy

import numpy as np
from flatbuffers import flexbuffers

from .errors import Refused
from .graph import FLOAT32, INT32, filled, tfl
from .moe import MOE

# Shorter prompt runs finish before idle GPU memory is reclaimed.
MIN_TOKENS = 512
# Every fourth layer slowed the Scout prompt, while this spacing kept the long prompt fast.
EVERY = 8


class Fault(Refused):
    """A chain that cannot be removed without changing the model."""


class Chains:
    def __init__(self, call):
        self.layers, self.pending = [], None
        self.count = sum(i < call.c.layers - 1 or call.form.end == "logits" for i in call.c.expert_layers)

    def after(self, g):
        # The writer and the copier both finish a branch with its mixture.
        op = g.sub.operators[-1]
        if self.pending is not None:
            g.sub.operators.pop()
            op.inputs[0] = g.add(op.inputs[0], self.pending)
            g.sub.operators.append(op)
            self.pending = None
        self.layers.append(op)
        if len(self.layers) % EVERY or len(self.layers) == self.count:
            return

        # A constant row would let the runtime fold the entire chain away.
        x, w = op.inputs[:2]
        shape = [1, 1, g.shapes[x][-1]]
        zero = g.number(0., [1])
        row = g.multiply(g.slice(x, [0, 0, 0], shape), zero)
        share = g.multiply(g.slice(w, [0, 0, 0], [1, 1, 1]), zero)
        expert = g.cast(share, INT32)
        for layer in self.layers:
            attrs = flexbuffers.Loads(bytes(layer.customOptions))
            attrs["num_active_experts"] = 1
            inputs = [row, share, expert, *layer.inputs[3:]]
            row = g.tensor(shape)
            options = np.frombuffer(flexbuffers.Dumps(attrs), "u1")
            g.sub.operators.append(filled(tfl.OperatorT(), opcodeIndex=layer.opcodeIndex, inputs=inputs, outputs=[row], customOptions=options))
        self.pending = row


def layers(graph, name, sub=None):
    """Check both readers' graphs by their edges, without using tensor names.

    old_graph holds tensor objects. check_file uses their integer indices.
    Return the original operators, copying only the mixtures whose first input changes.
    """
    if sub is None:
        sub = graph
        kind = lambda o: o.kind
        attrs = lambda o: o.attributes
        shape = lambda x: tuple(x.table.numbers(0))
        dtype = lambda x: x.type
        stored = lambda x: x.place is not None
        value = lambda x: x.values()
        activation = lambda o: o.option(0, "b")
    else:
        kind = lambda o: MOE if graph.model.operatorCodes[o.opcodeIndex].customCode == b"moe" else graph.name(o)
        def attrs(o):
            try:
                return flexbuffers.Loads(bytes(o.customOptions))
            except (ValueError, IndexError, TypeError):
                raise Fault("Restore the moe options in the experts.awake graph.") from None

        shape = lambda x: tuple(sub.tensors[x].shape)
        dtype = lambda x: {FLOAT32: "FLOAT32", INT32: "INT32"}.get(sub.tensors[x].type)
        stored = lambda x: graph.stored(sub.tensors[x]) is not None
        value = lambda x: graph.constant(sub.tensors[x])
        activation = lambda o: getattr(o.builtinOptions, "fusedActivationFunction", 0)

    ops = sub.operators
    places = [i for i, o in enumerate(ops) if kind(o) == MOE]
    if not places:
        return ops
    # In decode even a real layer has one row. Consecutive mixtures still reveal the chain.
    if not any(b == a + 1 for a, b in zip(places, places[1:])) and not any(
            i >= 5 and [kind(o) for o in ops[i - 5:i]] == ["SLICE", "MUL", "SLICE", "MUL", "CAST"] for i in places):
        return ops
    if not name.startswith("prefill_") or not name[8:].isdigit() or int(name[8:]) < MIN_TOKENS:
        raise Fault("Use experts.awake only in a long prompt graph.")
    tokens = int(name[8:])
    real = [i for i in places if len(ops[i].inputs) == 10 and shape(ops[i].inputs[0])[1:2] == (tokens,)]
    makers = {x: i for i, o in enumerate(ops) for x in o.outputs}
    made = Counter(x for o in ops for x in o.outputs)
    readers = Counter(x for o in ops for x in o.inputs)
    readers.update(sub.outputs)
    removed, restored = set(), {}

    def constant(x, data, typ):
        if x in made or x in sub.inputs or dtype(x) != typ or shape(x) != (len(data),):
            return False
        return stored(x) and np.array_equal(value(x).reshape(-1), data)

    def step(at, what, count, dims, uses=1, typ="FLOAT32"):
        o = ops[at]
        if kind(o) != what or len(o.inputs) != count or len(o.outputs) != 1 or what in ("ADD", "MUL") and activation(o):
            raise Fault(f"Restore the {what} of the experts.awake chain in {name}.")
        y = o.outputs[0]
        if made[y] != 1 or y in sub.inputs or stored(y) or shape(y) != dims or dtype(y) != typ or readers[y] != uses:
            raise Fault(f"Check the output and readers of the experts.awake {what} in {name}.")
        removed.add(at)
        return y

    def zero(at, x, dims, what, uses):
        sliced = step(at, "SLICE", 3, dims)
        source, begin, size = ops[at].inputs
        if source != x or made[x] != 1 or makers[x] >= at or stored(x) or dtype(x) != "FLOAT32" or not constant(begin, [0, 0, 0], "INT32") or not constant(size, dims, "INT32"):
            raise Fault(f"Slice the first runtime {what} for experts.awake.")
        result = step(at + 1, "MUL", 2, dims, uses)
        a, b = ops[at + 1].inputs
        if a != sliced or not constant(b, [0.], "FLOAT32"):
            raise Fault(f"Multiply the experts.awake {what} by zero.")
        return result

    def routed(x, ids):
        # Even if the ADD has one reader, the router must still read the old input.
        todo, seen = [ids], set()
        while todo:
            t = todo.pop()
            if t not in makers or t in seen:
                continue
            seen.add(t)
            op = ops[makers[t]]
            if kind(op) == "FULLY_CONNECTED":
                if op.inputs[0] == x:
                    return True
            else:
                todo.extend(op.inputs)
        return False

    for n in range(EVERY, len(real), EVERY):
        at, following = real[n - 1] + 1, real[n]
        if at + 5 + n >= following:
            raise Fault("Keep one experts.awake step for every preceding expert layer.")
        x, w = ops[at - 1].inputs[:2]
        dims = (1, 1, shape(x)[-1])
        last = zero(at, x, dims, "row", 1)
        share = zero(at + 2, w, (1, 1, 1), "share", n + 1)
        expert = step(at + 4, "CAST", 1, (1, 1, 1), n, "INT32")
        if ops[at + 4].inputs[0] != share:
            raise Fault("Cast the zero share to the experts.awake index.")
        for i, layer in enumerate(real[:n], at + 5):
            out = step(i, MOE, 10, dims)
            touch, own = ops[i], ops[layer]
            if list(touch.inputs[:3]) != [last, share, expert]:
                raise Fault("Pass each experts.awake result to the next step with the zero share and index.")
            if list(touch.inputs[3:]) != list(own.inputs[3:]):
                raise Fault("Touch each preceding layer in order with its own expert tables, scales and factors.")
            options, expected = attrs(touch), attrs(own)
            if (touch.opcodeIndex != own.opcodeIndex or not isinstance(options, dict) or not isinstance(expected, dict)
                    or type(options.get("num_active_experts")) is not int or options != expected | {"num_active_experts": 1}):
                raise Fault("Keep the options of each expert layer and choose one expert for experts.awake.")
            last = out
        after = ops[following]
        joined = step(following - 1, "ADD", 2, shape(after.inputs[0]))
        original, end = ops[following - 1].inputs
        if (end != last or joined != after.inputs[0] or shape(original) != shape(joined) or dtype(original) != "FLOAT32"
                or makers.get(original, following) >= following - 1 or not routed(original, after.inputs[2])):
            raise Fault("Add the experts.awake result only to the next mixture input.")
        restored[following] = copy(after)
        restored[following].inputs = list(after.inputs)
        restored[following].inputs[0] = original
    if not restored or set(places) - removed != set(real):
        raise Fault("Use experts.awake only at the required expert layers before the last one.")
    return [restored.get(i, o) for i, o in enumerate(ops) if i not in removed]


def compare(before, after):
    """Prove the edit against a second writing without it, before packing the weights.

    Number tensors at first use. Buffer and operator code numbers can also
    move when a chain introduces the first constant or CAST of its kind.
    """
    from itertools import zip_longest

    from .container import Source
    from .fields import Graph, content
    from .graph import WEIGHT

    def steps(data, required=False):
        tables = Graph(Source(data), 0, len(data))
        model = tables.model
        codes = [content(model.OperatorCodes(i)) for i in range(model.OperatorCodesLength())]
        signatures = {s.SubgraphIndex(): s for s in tables.signatures.values()}
        for index in range(model.SubgraphsLength()):
            sub = model.Subgraphs(index)
            numbers = {-1: -1}

            def number(i):
                return numbers.setdefault(i, len(numbers))

            def link(kind, field, value):
                if kind == "Tensor" and field == "name" and not (value or b"").startswith(WEIGHT.encode()):
                    return None
                if kind == "Tensor" and field == "buffer":
                    return content(model.Buffers(value))
                if kind == "BlockwiseQuantization" and field in ("scales", "zeroPoints"):
                    return number(value)
                return value

            def ports(get, size):
                return tuple((p.Name(), number(p.TensorIndex())) for p in map(get, range(size)))

            removed, restored = set(), {}
            if index in signatures:
                sig = signatures[index]
                name = sig.SignatureKey().decode()
                yield name, ports(sig.Inputs, sig.InputsLength()), ports(sig.Outputs, sig.OutputsLength())
                graph = tables.places.graph(index)
                ops = layers(graph, name)
                count = sum(o.kind == MOE for o in ops)
                if name.startswith("prefill_") and int(name[8:]) >= MIN_TOKENS and count > EVERY and required and ops is graph.operators:
                    raise Fault(f"Restore the missing experts.awake chains of {name}.")
                if ops is not graph.operators:
                    removed = {o.at for o in graph.operators} - {o.at for o in ops}
                    restored = {o.at: o.inputs[0].index for o in ops if o.kind == MOE}
            yield sub.Name(), tuple(map(number, sub.InputsAsNumpy())), tuple(map(number, sub.OutputsAsNumpy()))
            # Compare the raw instructions too, including conversions hidden by the layer reader.
            for at in range(sub.OperatorsLength()):
                if at in removed:
                    continue
                op = sub.Operators(at)
                inputs = list(op.InputsAsNumpy())
                if at in restored:
                    inputs[0] = restored[at]
                edges = tuple(map(number, inputs)), tuple(map(number, op.OutputsAsNumpy()))
                yield codes[op.OpcodeIndex()], edges, content(op, omit=("opcodeIndex", "inputs", "outputs"))
            for i in list(numbers)[1:]:
                yield content(sub.Tensors(i), link)

    for i, (a, b) in enumerate(zip_longest(steps(before), steps(after, required=True))):
        if a != b:
            raise Fault(f"Check experts.awake because removing its chains changes the graph at comparison {i}.")

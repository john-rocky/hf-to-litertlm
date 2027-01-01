"""The edit of linear.py for a third way to spell a layer with linear attention out: that of Ternary-Bonsai-2 and MiniCPM-V-4.7.

The layer is the same, and so are the composite and its kernel (see linear.py). What differs is what stands in the old graph:

    the convolution has the SiLU in it already, and nothing is multiplied by a mask
    softplus(a) is max(a, 0) + log(exp(-|a|) + 1). In Bonsai each of the two a comes from a product of its own, the first with a RELU behind it. One product
    stays, and the RELU of its result stands in the body of the composite
    in Bonsai z is made of a turned vector and lies there as [tokens, numbers]: a RESHAPE puts it beside b and a
    in a prompt the update gets the number of its tokens, and the kernel gets the mask that they are counted from. That is the same where all tokens stand
    in front of the empty places. The runtime fills a chunk so, and the mask says it: an empty place is one whose position is not larger than that before it

    find(skim, ends)           the layers that are spelled out in this way, as claims for inplace.py; nothing if one of them is not understood
    change(model, claims)      writes them
"""
import copy
from typing import NamedTuple

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import linear, linear_rows
from .check_inplace import Claim
from .folded import Lay
from .graph import encoded
from .linear import KEY, NAME, UPDATE
from .linear_rows import moved
from .old_graph import constant


def norm(x, gain):
    return "odml.rms_norm", x, gain


def part(at):
    return moved(("SLICE", "conv", at, "_"))


def spelled_out(above, *count):
    softplus = "ADD", above, ("LOG", ("ADD", ("EXP", ("MUL", ("ABS", "a"), "minus")), "one"))
    inputs = moved(norm(part("q_at"), "q_gain")), moved(norm(part("k_at"), "k_gain")), part("v_at"), moved(("LOGISTIC", "b")), moved(("MUL", softplus, "rate")), "state"
    z = moved("z")
    return moved(("MUL", norm(moved((UPDATE, *inputs, *count)), "weight"), ("MUL", z, ("LOGISTIC", z))))


FORMS = [spelled_out(above, *count) for above in (("RELU", "a"), "above") for count in ((), ("count",))]
COUNT = ("RESHAPE", ("CAST", ("SUM", "real", "_")), "_")  # the number of tokens
REAL = ("CAST", ("RESHAPE", ("LOGICAL_OR", ("GREATER", "now", ("SLICE", ("CONCATENATION", ("SLICE", "now", "_", "_"), "now"), "zero", "_")), "first"), "_"))
FLOATS = ("conv", "z", "b", "a", "state", "weight", "rate", "one", "minus", "q_gain", "k_gain")


class Layer(NamedTuple):
    """Tensors and numbers of one layer in the old graph."""

    conv: int
    state: int
    weight: int
    real: int  # 1 for a token and 0 for an empty place, [tokens]; -1 where every place holds a token
    parts: tuple  # z, b, a: the results of three products
    results: tuple  # what goes on, and the new state
    above: int  # the operator that gives a with a RELU behind it, -1 where the RELU stands by itself
    rate: tuple  # -exp(a_log)
    bias: tuple  # dt_bias
    eps: float
    norm_eps: float
    head_norms: tuple
    padding: int | None = None
    masked_products: tuple = ()


class Block(NamedTuple):
    """The proof for the composite: a folded.Fold that knows the layer."""

    new: int
    old: tuple
    layer: Layer
    again: tuple  # operators that work for all layers of the graph; each body has them once more


# Finding the layers


def find(skim, ends={}):
    """`ends` as in linear.py: a last layer whose result goes away with the scores of the prompt stays as it is."""
    claims = {}
    for name, call in skim.signatures.items():
        if any(op.name == UPDATE for op in call.graph.operators):
            signature = skim.model.signature(name)
            reader = _Reader(signature.graph, call.graph)
            reader.positions = signature.inputs.get("input_pos")
            if (claim := reader.claim(ends[name].gone if name in ends else frozenset())) is None:
                return {}
            if claim.gone:
                claims[name] = claim
    return claims


class _Reader(linear._Reader):
    def claim(self, cut):
        """What becomes of this graph, or None where a layer is written in a way that is not known here. The operators in `cut` go away anyhow."""
        gone, layers, shared, count, laid = set(), {}, set(), 0, {-1}
        for i, op in enumerate(self.operators):
            if op.kind == UPDATE and not self.readers[op.outputs[0].index] <= cut:
                if (block := self.layer(op) if self.plain_update(i) else None) is None:
                    return None
                joined, proofs = self.proofs([self.maker[t] for t in block.layer.parts], block)
                if block.layer.real not in laid:  # one mask for all layers
                    laid.add(block.layer.real)
                    proofs = [Lay(0, block.layer.real), *proofs]
                gone |= {*block.old, *joined}
                count += len(block.old) + len(joined)
                shared |= set(block.again)
                if len(self.graph.tensors[block.layer.parts[0]].shape) == 2:
                    proofs = [Lay(0, block.layer.parts[0]), *proofs]
                layers[max(block.old)] = proofs  # where the last old operator stood, everything that the new ones need is there
        if len(gone) != count:
            return None  # two layers share an operator
        if all(self.readers[t.index] <= gone | shared for i in shared for t in self.operators[i].outputs):
            gone |= shared
        proofs, number = [], 0
        for i in range(len(self.operators)):
            for p in layers.get(i, ()):
                proofs.append(p._replace(new=number))
                number += 1
            number += i not in gone
        return Claim(frozenset(gone), frozenset(p.new for p in proofs), proofs=tuple(proofs))

    def layer(self, update):
        """The Block of a layer, or None."""
        result = update.outputs[0]
        for _ in range(4):  # turned back, the norm, the gate, the old shape
            if len(self.readers[result.index]) != 1:
                return None
            result = self.operators[min(self.readers[result.index])].outputs[0]
        match = next((m for m in (linear_rows._Match(self, result, form) for form in FORMS) if m.found), None)
        if match is None:
            return None
        t, run = match.names, match.run
        products = [self.operators[self.maker[t[x].index]] if t[x].index in self.maker else None for x in ("z", "b", "a", "above") if x in t]
        if any(p is None or p.kind != "FULLY_CONNECTED" or not self.readers[p.outputs[0].index] <= run for p in products):
            return None
        above = -1
        if "above" in t:
            if not self.same_but_relu(*products[2:]):
                return None  # softplus of two different numbers
            above = self.maker[t["above"].index]
            run = run | {above}
        inner = {x.index for i in run for x in self.operators[i].outputs} - {result.index, update.outputs[1].index}
        if inner & {x.index for x in self.graph.outputs} or any(not self.readers[x] <= run for x in inner):
            return None  # somebody else reads what will only exist inside the composite
        real, again = -1, ()
        if "count" in t:
            counted = linear_rows._Match(self, t["count"], COUNT)
            told = linear_rows._Match(self, counted.names["real"], REAL) if counted.found else counted
            if not told.found or not self.tokens_first(told):
                return None
            real, again = counted.names["real"].index, tuple(sorted(counted.run))
        bias = products[2].inputs[2] if len(products[2].inputs) == 3 else None
        if not constant(self.graph, bias) or bias.type != "FLOAT32" or any(len(p.inputs) == 3 and p.inputs[2] is not None for p in products[:2]):
            return None
        if not self.sizes(t, result) or not self.numbers(t):
            return None
        norms = {id(op.inputs[1]): op for op in (self.operators[i] for i in run) if op.kind == "odml.rms_norm"}
        eps = {i: op.attributes.get("epsilon") for i, op in norms.items()}
        eps = [eps[id(t[x])] for x in ("q_gain", "k_gain", "weight")]
        if eps[0] != eps[1] or not all(eps):
            return None
        index = lambda x: t[x].index
        return Block(0, tuple(sorted(run)), Layer(
            index("conv"), index("state"), index("weight"), real, tuple(index(x) for x in "zba"), (result.index, update.outputs[1].index), above,
            tuple(t["rate"].values().reshape(-1).tolist()), tuple(bias.values().tolist()), KEY * eps[0], eps[2],
            tuple(norms[id(t[x])].outputs[0].index for x in ("q_gain", "k_gain")),
        ), again)  # fmt: skip

    def same_but_relu(self, plain, above):
        """Whether two products are the same but for a RELU behind the second one. The proof compares them in full."""
        options = [[op.option(n, "b") for n in range(5)] for op in (plain, above)]
        (x, w, *bias), (y, v, *other) = plain.inputs, above.inputs
        same = lambda s, t: s is t or constant(self.graph, s) and constant(self.graph, t) and s.shape == t.shape and np.array_equal(s.values(), t.values())
        return options == [[0, *options[1][1:]], [tfl.ActivationFunctionType.RELU, *options[0][1:]]] and x is y and self.numbers_at(w) == self.numbers_at(v) and len(bias) == len(other) == 1 and same(*bias, *other)

    @staticmethod
    def numbers_at(x):
        """Where the numbers of a matrix lie, without reading them. Two tensors may have two numbers for one place outside."""
        outside = x.table.number(10, "I")
        return x.type, x.shape, x.model.outside_at(outside) if outside else x.table.number(2, "I")

    def tokens_first(self, match):
        """Whether a place counts as a token when its position is larger than that before it, and the first one always."""
        t = match.names
        i, first, zero = self.maker.get(t["now"].index), t["first"], t["zero"]
        source = self.operators[i].inputs[0] if i is not None and self.operators[i].kind == "RESHAPE" else t["now"]
        if self.positions is None or source.index != self.positions.index or not constant(self.graph, first) or not constant(self.graph, zero):
            return False
        by_kind = {op.kind: op for op in (self.operators[i] for i in match.run)}
        concat, previous = by_kind["CONCATENATION"], by_kind["GREATER"].inputs[1]
        shape = t["now"].shape
        axis = concat.option(0)
        if not -len(shape) <= axis < len(shape) or concat.option(1, "b") or previous.shape != shape:
            return False
        axis %= len(shape)
        prefix = (*shape[:axis], 1, *shape[axis + 1 :])
        if concat.inputs[0].shape != prefix or np.prod(shape) != shape[axis]:
            return False  # the concatenation must put exactly one position before the current ones
        return first.values().reshape(-1).tolist() == [True] + [False] * (first.values().size - 1) and not zero.values().any()

    def sizes(self, t, result):
        """Whether the kernel takes the sizes and types of this layer (gated_delta_update_parser.cc, IsSupported)."""
        if any(t[x].type != "FLOAT32" for x in FLOATS) or len(t["conv"].shape) != 3 or len(t["state"].shape) != 4:
            return False
        (one, tokens, width), (first, heads, key, value) = t["conv"].shape, t["state"].shape
        keys, at = (width - heads * value) // 2, [t[x].values().tolist() if constant(self.graph, t[x]) else None for x in ("q_at", "k_at", "v_at")]
        return (
            one == first == 1 and key == KEY and value % 16 == 0 and 16 <= value <= 128
            and keys > 0 and width == 2 * keys + heads * value and keys % KEY == 0 and heads % (keys // KEY) == 0
            and t["z"].shape in ((tokens, heads * value), result.shape) and t["b"].shape == t["a"].shape == (1, tokens, heads) and result.shape == (1, tokens, heads * value)
            and np.prod(t["rate"].shape) == heads and t["weight"].shape == (value,)
            and at == [[0, 0, 0], [0, 0, keys], [0, 0, 2 * keys]]
        )  # fmt: skip

    def numbers(self, t):
        near = lambda name, value: constant(self.graph, t[name]) and np.allclose(t[name].values(), value, rtol=1e-6, atol=0)
        return super().numbers(t) and near("minus", -1)


# Writing them


def change(model, claims):
    """Returns the matrices that were put together: {number of a new outside weight: (numbers of the old ones in it)}."""
    writer = _Writer(model)
    for s in model.signatureDefs:
        if claim := claims.get(s.signatureKey.decode()):
            writer.graph(model.subgraphs[s.subgraphIndex], claim)
    return writer.made


class _Writer(linear_rows._Writer):
    def graph(self, g, claim):
        """Puts the new operators in their places between those that stay."""
        self.g, self.count, self.laid, new, waiting = g, 0, {}, {}, []
        for p in claim.proofs:
            waiting.append(p)
            if isinstance(p, Block):
                self.layer(waiting, new)
                self.count, waiting = self.count + 1, []
        stay = iter([op for i, op in enumerate(g.operators) if i not in claim.gone])
        g.operators = [new[n] if n in new else next(stay) for n in range(len(g.operators) - len(claim.gone) + len(new))]

    def layer(self, proofs, new):
        *before, block = proofs
        joined, names = {}, [self.kind(self.g.operators[i]) for i in block.old]
        self.shape, self.cut = (self.g.operators[block.old[names.index(name)]] for name in ("RESHAPE", "SLICE"))  # patterns for new ones
        for p in before:
            if isinstance(p, Lay):
                new[p.new] = self.lay(p, block.layer)
            elif isinstance(p, linear.Join):
                new[p.new] = self.join(p, block.layer, joined)
            else:
                new[p.new] = self.row(p._replace(of=tuple(self.laid.get(t, t) for t in p.of)), joined)
        new[block.new] = self.block(block, joined[tuple(self.laid.get(t, t) for t in block.layer.parts)])

    def kind(self, op):
        code = self.model.operatorCodes[op.opcodeIndex]
        return OPERATOR_NAMES.get(max(code.builtinCode, code.deprecatedBuiltinCode))

    def lay(self, p, layer):
        """An old result once more, as [1, tokens, numbers]."""
        old = self.g.tensors[p.of]
        tokens = int(old.shape[0])
        size = np.array([1, tokens, int(np.prod(old.shape)) // tokens], "<i4")
        name = "tokens" if p.of == layer.real else "z"
        self.laid[p.of] = self.tensor(self.g, old, name=self.called(name), shape=size, shapeSignature=None)
        return self.reshape(self.g, p.of, size, self.laid[p.of])

    def reshape(self, graph, source, size, out):
        op, size = copy.copy(self.shape), np.asarray(size, "<i4")
        like = self.g.tensors[self.shape.inputs[1]]
        shape = self.tensor(graph, like, name=b"shape", shape=np.array([len(size)], "<i4"), shapeSignature=None, buffer=self.buffer(size), externalBuffer=0)
        if op.builtinOptions is not None and op.builtinOptions.newShape is not None:
            op.builtinOptions = copy.copy(op.builtinOptions)
            op.builtinOptions.newShape = size
        op.inputs, op.outputs = np.array([source, shape], "<i4"), np.array([out], "<i4")
        return op

    def block(self, p, joined):
        g, layer, weight = self.g, p.layer, self.g.tensors[p.layer.weight]
        constants = [self.floats(weight, self.called(name), x) for name, x in (("a_log", np.log(-np.array(layer.rate))), ("dt_bias", np.zeros(len(layer.rate))))]
        outer = [layer.conv, joined, *constants, layer.weight, layer.state, *([self.laid[layer.real]] if layer.real >= 0 else [])]
        body, at = linear_rows._Body(self, f"{NAME}.impl_{len(self.model.subgraphs)}", outer), 0
        for t in layer.parts:
            size = np.array(g.tensors[self.laid.get(t, t)].shape, "<i4")
            begin = np.array([0] * (len(size) - 1) + [at], "<i4")
            places = [self.tensor(body.graph, g.tensors[x], name=b"part", shape=np.array([len(n)], "<i4"), buffer=self.buffer(n)) for x, n in zip(self.cut.inputs[1:], (begin, size))]
            out = self.tensor(body.graph, g.tensors[self.laid[t]]) if t in self.laid else body.inside(t)
            body.add(self.cut, [body.inside(joined), *places], [out])
            if t in self.laid:
                body.graph.operators.append(self.reshape(body.graph, out, g.tensors[t].shape, body.inside(t)))
            at += int(size[-1])
        if layer.real >= 0:
            body.graph.operators.append(self.reshape(body.graph, body.inside(self.laid[layer.real]), g.tensors[layer.real].shape, body.inside(layer.real)))
        for i in (*p.again, *p.old):
            if i == layer.above:
                relu = tfl.OperatorT()
                relu.opcodeIndex = self.code("RELU")
                body.add(relu, [body.inside(layer.parts[2])], [body.inside(int(g.operators[i].outputs[0]))])
            else:
                body.again(g.operators[i])
        like = next(op for op in (g.operators[i] for i in p.old) if op.builtinOptions2 is not None)  # another composite
        op, options = copy.copy(like), copy.copy(like.builtinOptions2)
        options.name, options.version = NAME.encode(), 0
        options.compositeAttributes = np.frombuffer(encoded({"eps": layer.eps, "mode": 0, "norm_eps": layer.norm_eps}), "u1")
        options.decompositionSubgraphIndex = body.done([body.inside(t) for t in layer.results])
        op.builtinOptions2, op.inputs, op.outputs = options, np.array(outer, "<i4"), np.array(layer.results, "<i4")
        return op


OPERATOR_NAMES = {v: k for k, v in vars(tfl.BuiltinOperator).items() if isinstance(v, int)}


def masked(signature, reader, update):
    """The convolution counts real tokens. The six-input update masks q, k, v and both gates instead."""
    if not (match := reader.layer(update)):
        return None
    run, layer = match
    g = signature.graph
    mask = g.tensors[layer.mask]
    flag = linear._Match(reader, mask, ("CAST", ("RESHAPE", "real", "_")))
    if not flag.found:
        return None
    real = flag.names["real"]
    token = linear._Match(reader, real, ("NOT_EQUAL", "tokens", "pad"))
    if not token.found or token.names["tokens"] is not signature.inputs.get("tokens"):
        return None
    pad = token.names["pad"]
    if not constant(g, pad) or pad.type != "INT32" or pad.values().size != 1:
        return None

    def maker(index):
        return g.operators[reader.maker[index]] if index in reader.maker else None

    step = maker(layer.conv)
    if not step or step.kind != "odml.short_conv_step" or not step.inputs:
        return None
    row = maker(step.inputs[0].index)
    if not row or row.kind != "MUL" or row.option(0, "b") or mask not in row.inputs:
        return None
    if mask.shape[1] > 1:
        if len(step.inputs) != 4:
            return None
        count = linear._Match(reader, step.inputs[3], ("CAST", ("SUM", ("CAST", "real"), "axis")))
        if not count.found or count.names["real"] is not real:
            return None
        axis = count.names["axis"]
        if not constant(g, axis) or axis.values().tolist() != [1] or real.shape != mask.shape[:2]:
            return None
    elif len(step.inputs) != 3:
        return None
    ops = [g.operators[i] for i in sorted(run)]
    norms = tuple(o.outputs[0].index for o in ops if o.kind == "odml.rms_norm" and o.inputs[1].index != layer.weight)
    products = tuple(o.outputs[0].index for o in [row, *ops] if o.kind == "MUL" and (mask in o.inputs or g.tensors[layer.wide_mask] in o.inputs))
    return Layer(layer.conv, layer.state, layer.weight, real.index, layer.parts, layer.results, -1, layer.rate, layer.bias,
                 layer.eps, layer.norm_eps, norms, int(pad.values().item()), products)


def layers(signature):
    """The same matches for the whole decoder, indexed by the port of the running state."""
    from .embedder import same_numbers
    from .errors import Refused
    from .gated_delta import PLAIN
    from .stored import StoredMatrix

    graph = signature.graph
    updates = [o for o in graph.operators if o.kind == UPDATE]
    mixing = [o for o in graph.operators if o.kind == "odml.short_conv_step"]
    if not updates or all("channels_last" in o.attributes for o in mixing):  # no convolution, or only those of Mamba layers
        return {}
    reader = _Reader(graph, None)
    reader.positions = signature.inputs.get("input_pos")
    other = linear._Reader(graph, None)
    ports = {t: name for name, t in signature.inputs.items()}
    found = {}
    for update in updates:
        if len(update.inputs) not in (6, 7) or len(update.outputs) != 2 or not update.attributes.items() <= PLAIN.items():
            raise Refused("Linear attention needs a token-by-token update with a 32-bit state.")
        block = reader.layer(update)
        layer = block.layer if block else masked(signature, other, update)
        port = ports.get(update.inputs[5])
        if not layer or not port or port in found or signature.outputs.get(port) is not update.outputs[1]:
            raise Refused(f"The gate projections or the state of linear attention in {signature.name} do not match the update.")
        if layer.above >= 0:
            plain = graph.operators[reader.maker[layer.parts[2]]]
            above = graph.operators[layer.above]
            if not same_numbers(*(StoredMatrix(graph, op.inputs[1]) for op in (plain, above))):
                raise Refused("The two products of the time gate have different weights or scales.")
            if plain.inputs[2].values().tobytes() != above.inputs[2].values().tobytes():
                raise Refused("The two products of the time gate have different biases.")
        found[port] = layer
    return found


def original_counts(graph, counts):
    """Count the gate products as stored, before share_products replaced the repeated ones."""
    repeated = sum(layer.above >= 0 for layer in getattr(graph, "counted", {}).values())
    if repeated:
        counts["FULLY_CONNECTED"] += repeated
        counts["RELU"] -= repeated
    return counts


def share_products(graph, found):
    """Once proved identical, read the two products as one followed by RELU.
    Keep the earlier place for the product so that even an early reader gets its input."""
    ops = graph.operators
    made = {t.index: i for i, op in enumerate(ops) for t in op.outputs}
    for layer in found.values():
        if layer.above < 0:
            continue
        i, j = made[layer.parts[2]], layer.above
        plain, above = ops[i], copy.copy(ops[j])
        above.kind, above.inputs, above.options = "RELU", plain.outputs, None
        ops[min(i, j)], ops[max(i, j)] = plain, above
        if j < i:
            ops.insert(j + 1, ops.pop(i))

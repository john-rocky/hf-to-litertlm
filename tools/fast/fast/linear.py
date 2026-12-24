"""An edit in place: a layer with linear attention becomes one operator.

In Qwen 3.5 and its relatives three layers of four do not look back at all earlier tokens. They keep one matrix for each head, and every
token lets it fade a little and adds something to it (a gated delta network). Some public files write such a layer with the composite
`odml.gated_delta_block`, for which a GPU has one kernel, or three for a prompt. Others spell it out in some 35 operators around
`gated_delta_update`, and a GPU runs most of them one by one.

    find(skim, ends)           the layers that are spelled out, as claims for inplace.py; nothing if one of them is not understood
    change(model, claims)      makes the old operators of a layer the body of the composite, and their three small products one
    only_layers(old, claims)   refuses claims that say more than that

A CPU computes the body, which holds the old operators in their order, so it gets the numbers of the old file to the last bit. A GPU goes
by the name, the attributes and these inputs (LiteRT, ml_drift_delegate/delegate/composite/gated_delta_update_parser.h):

    conv [1, T, q | k | v]      z | b | a [1, T, heads * D + 2 * heads]      a_log [heads]      dt_bias [heads]
    weight of the last norm [D]      state [1, heads, 128, D]      mask [1, T, 1]: 1 for a token, 0 for what only fills the graph

    q = mask * q / |q| / sqrt(128)      k = k / |k|      b = mask * sigmoid(b)      a = exp(-exp(a_log) * softplus(a + dt_bias) * mask)
    state = a * state      state += b * k (v - k state)      y = q state      result = y / rms(y) * weight * z * sigmoid(z)

The kernel exists since LiteRT-LM 0.20.0. An older one refuses such a file on a GPU, by the name of the operator, and takes it on a CPU (tried with 0.19.2).
"""
import copy
from collections import defaultdict
from typing import NamedTuple

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_inplace import Claim
from .errors import Refused
from .folded import Join, Row
from .gated_delta import ROOM
from .graph import encoded
from .old_graph import constant

NAME, UPDATE = "odml.gated_delta_block", "custom operator gated_delta_update"
KEY = 128  # the length of q and k in a head; the kernel takes no other


# How the layer is spelled out. A tuple is an operator with its inputs, and a text a tensor from outside: the same one for the same name.
# "_" is a shape or an order of axes, which the sizes of the results tell as well.


def turn(x):
    """Heads in front of the tokens, or behind them again. With a single token nothing moves, and a new shape is enough."""
    return "TRANSPOSE|RESHAPE", x, "_"


def shape(x):
    return "RESHAPE", x, "_"


def norm(x, gain):
    return "odml.rms_norm", x, gain


def times(x, y):
    return "MUL", x, y


def limited(a):
    """softplus(a), and a no further than to a limit, so that exp(a) stays small. The kernel has no limit, as the model itself has none: so the
    limit has to lie where a does not come, ROOM above dt_bias, which is a part of a."""
    return "LOG", ("ADD", ("EXP", ("MINIMUM", a, "limit")), "one")


def unlimited(a):
    return "ADD", ("RELU", a), ("LOG", ("ADD", ("EXP", ("NEG", ("ABS", a))), "one"))


def spelled_out(softplus):
    q = turn(norm(times(shape(("SLICE", "conv", "q_at", "_")), "wide_mask"), "q_gain"))
    k = turn(norm(times(shape(("SLICE", "conv", "k_at", "_")), "wide_mask"), "k_gain"))
    v = turn(times(shape(("SLICE", "conv", "v_at", "_")), "wide_mask"))
    b = turn(times(("LOGISTIC", "b"), "mask"))
    a = turn(times(times(softplus("a"), "rate"), "mask"))
    y = turn((UPDATE, q, k, v, b, a, "state"))
    return shape(times(norm(y, "weight"), times(shape("z"), ("LOGISTIC", shape("z")))))


FORMS = [spelled_out(limited), spelled_out(unlimited)]
FLOATS = ("conv", "z", "b", "a", "state", "mask", "wide_mask", "q_gain", "k_gain", "weight", "rate", "one")


class Layer(NamedTuple):
    """Tensors, operators and numbers of one layer in the old graph."""

    conv: int
    state: int
    weight: int
    mask: int
    parts: tuple  # z, b, a: the results of three products
    results: tuple  # what goes on to the next product, and the new state
    wide_mask: int  # the mask once more, in the shape [1, T, 1, 1]
    widen: int  # the operator that gave the mask that shape
    rate: tuple  # -exp(a_log)
    bias: tuple  # dt_bias
    eps: float
    norm_eps: float


class Block(NamedTuple):
    """The proof for the composite: a folded.Fold that knows the layer."""

    new: int
    old: tuple
    layer: Layer


# Finding the layers


def find(skim, ends={}):
    """`ends` are the claims of the edit that cuts the end of the prompt. Of the last layer there only the state is needed, and what makes its
    result goes away with the scores: such a layer stays as it is."""
    claims = {}
    for name, call in skim.signatures.items():
        if not any(op.name == UPDATE for op in call.graph.operators):
            continue
        reader = _Reader(skim.model.signature(name).graph, call.graph)
        if (claim := reader.claim(ends[name].gone if name in ends else frozenset())) is None:
            return {}
        if claim.gone:
            claims[name] = claim
    return claims


class _Reader:
    """Reads the layers of one graph."""

    def __init__(self, graph, tables):
        self.graph, self.operators, self.tables = graph, graph.operators, tables
        self.maker = {t.index: i for i, op in enumerate(self.operators) for t in op.outputs}
        self.readers = defaultdict(set)
        for i, op in enumerate(self.operators):
            for t in op.inputs:
                if t is not None:
                    self.readers[t.index].add(i)

    def claim(self, cut):
        """What becomes of this graph, or None where a layer is written in a way that is not known here. The operators in `cut` go away anyhow."""
        gone, layers, widened, count = set(), {}, set(), 0
        for i, op in enumerate(self.operators):
            if op.kind == UPDATE and not self.readers[op.outputs[0].index] <= cut:
                if (found := self.layer(op) if self.plain_update(i) else None) is None:
                    return None
                run, layer = found
                joined, proofs = self.proofs([self.maker[t] for t in layer.parts], Block(0, tuple(sorted(run)), layer))
                gone |= {*run, *joined}
                count += len(run) + len(joined)
                widened |= {layer.widen, self.maker[layer.wide_mask]}
                layers[max(run)] = proofs  # where the last old operator stood, everything that the new ones need is there
        if len(gone) != count:
            return None  # two layers share an operator
        if all(self.readers[t.index] <= gone | widened for i in widened for t in self.operators[i].outputs):
            gone |= widened
        proofs, number = [], 0
        for i in range(len(self.operators)):
            for p in layers.get(i, ()):
                proofs.append(p._replace(new=number))
                number += 1
            number += i not in gone
        return Claim(frozenset(gone), frozenset(p.new for p in proofs), proofs=tuple(proofs))

    def proofs(self, products, block):
        """(the products that go, the new operators of a layer). z, b and a come from one product if their matrices allow it. If not, b and a
        come from one, or all three stay, and one operator puts their results behind each other."""
        z, b, a = products
        if self.one_matrix(products):
            return products, [Join(0, (z, b, a)), block]
        row = Row(0, block.layer.parts)
        return ([b, a], [Join(0, (b, a)), row, block]) if self.one_matrix([b, a]) else ([], [row, block])

    def one_matrix(self, products):
        """Whether the matrices of several products of a vector can stand behind each other as one, with all their numbers as they are."""
        kinds = set()
        for op in (self.operators[i] for i in products):
            matrix, q = op.inputs[1], op.inputs[1].quantization
            scales = 0 if q is None else q.vector(2)[1]
            one_each = scales == matrix.shape[0] and not q.number(6, "i") if scales else matrix.type == "FLOAT32"
            if not one_each or q is not None and q.number(4, "b") or not matrix.table.number(10, "I"):
                return False
            kinds.add((op.inputs[0].index, matrix.type, matrix.shape[1], bool(scales), *(op.option(n, "b") for n in range(5))))
        return len(kinds) == 1

    def plain_update(self, i):
        """Whether the operator goes from token to token and keeps its state in 32 bits, as the kernel for the layer does."""
        raw = bytes(self.tables.operators[i].table.numbers(5, "u1"))
        options = flexbuffers.Loads(raw) if raw else {}
        return options.get("mode", 0) == 0 and options.get("state_dtype", "float32") == "float32"

    def layer(self, update):
        """(numbers of its operators, Layer), or None."""
        result = update.outputs[0]
        for _ in range(4):  # turned back, the norm, the gate, the old shape
            if len(self.readers[result.index]) != 1:
                return None
            result = self.operators[min(self.readers[result.index])].outputs[0]
        for form in FORMS:
            match = _Match(self, result, form)
            if match.found:
                break
        else:
            return None
        t, run = match.names, match.run
        inner = {x.index for i in run for x in self.operators[i].outputs} - {result.index, update.outputs[1].index}
        if inner & {x.index for x in self.graph.outputs} or any(not self.readers[x] <= run for x in inner):
            return None  # somebody else reads what will only exist inside the composite
        masks = [_Match(self, t[name], ("CAST", ("RESHAPE", "real", "_"))) for name in ("mask", "wide_mask")]
        if not all(m.found for m in masks) or masks[0].names["real"] is not masks[1].names["real"] or not self.sizes(t) or not self.numbers(t):
            return None
        if masks[0].names["real"].type != "BOOL":  # the operators multiply v by the mask too, and the kernel does not: the same for 0 and 1 only
            return None
        products = [self.operators[self.maker[t[x].index]] if t[x].index in self.maker else None for x in "zba"]
        if any(p is None or p.kind != "FULLY_CONNECTED" or not self.readers[p.outputs[0].index] <= run for p in products):
            return None
        bias = products[2].inputs[2] if len(products[2].inputs) == 3 else None
        if not constant(self.graph, bias) or bias.type != "FLOAT32" or any(len(p.inputs) == 3 and p.inputs[2] is not None for p in products[:2]):
            return None
        if "limit" in t and (not constant(self.graph, t["limit"]) or t["limit"].values().min() - bias.values().max() < ROOM):
            return None
        eps = {id(op.inputs[1]): op.attributes.get("epsilon") for op in (self.operators[i] for i in run) if op.kind == "odml.rms_norm"}
        eps = [eps[id(t[x])] for x in ("q_gain", "k_gain", "weight")]
        if eps[0] != eps[1] or not all(eps):
            return None
        index = lambda *names: tuple(t[x].index for x in names)
        return run, Layer(
            *index("conv", "state", "weight", "mask"), index("z", "b", "a"), (result.index, update.outputs[1].index),
            t["wide_mask"].index, self.maker[self.operators[self.maker[t["wide_mask"].index]].inputs[0].index],
            tuple(t["rate"].values().reshape(-1).tolist()), tuple(bias.values().tolist()), KEY * eps[0], eps[2],
        )  # fmt: skip

    def sizes(self, t):
        """Whether the kernel takes the sizes and types of this layer (ml_drift_delegate/delegate/composite/gated_delta_update_parser.cc, IsSupported)."""
        if any(t[x].type != "FLOAT32" for x in FLOATS) or len(t["conv"].shape) != 3 or len(t["state"].shape) != 4:
            return False
        (one, tokens, width), (first, heads, key, value) = t["conv"].shape, t["state"].shape
        keys, at = (width - heads * value) // 2, [t[x].values().tolist() if constant(self.graph, t[x]) else None for x in ("q_at", "k_at", "v_at")]
        return (
            one == first == 1 and key == KEY and value % 16 == 0 and 16 <= value <= 128
            and keys > 0 and width == 2 * keys + heads * value and keys % KEY == 0 and heads % (keys // KEY) == 0
            and t["z"].shape == (1, tokens, heads * value) and t["b"].shape == t["a"].shape == (1, tokens, heads)
            and t["mask"].shape == (1, tokens, 1) and t["wide_mask"].shape == (1, tokens, 1, 1)
            and np.prod(t["rate"].shape) == heads and t["weight"].shape == (value,)
            and at == [[0, 0, 0], [0, 0, keys], [0, 0, 2 * keys]]
        )  # fmt: skip

    def numbers(self, t):
        """Whether the constants of the layer are those that the kernel has inside."""
        near = lambda name, value: constant(self.graph, t[name]) and np.allclose(t[name].values(), value, rtol=1e-6, atol=0)
        return near("one", 1) and near("q_gain", 1 / KEY) and near("k_gain", KEY**-0.5) and constant(self.graph, t["rate"]) and t["rate"].values().max() < 0


class _Match:
    """Follows a form from its result to its inputs. `names` are the tensors that it names, `run` the operators."""

    def __init__(self, reader, tensor, form):
        self.reader, self.names, self.run = reader, {}, set()
        self.found = self.fits(tensor, form)

    def fits(self, tensor, form):
        if isinstance(form, str):
            return form == "_" or self.names.setdefault(form, tensor) is tensor
        i = None if tensor is None else self.reader.maker.get(tensor.index)
        if i is None:
            return False
        (kind, *parts), op = form, self.reader.operators[i]
        if op.kind not in kind.split("|") or op.outputs[0] is not tensor or len(op.inputs) != len(parts):
            return False
        both = kind in ("MUL", "ADD")
        if both and op.option(0, "b"):  # with something behind it, such as a RELU
            return False
        for order in (parts, parts[::-1])[: 1 + both]:
            names, run = dict(self.names), set(self.run)
            if all(self.fits(x, p) for x, p in zip(op.inputs, order)):
                self.run.add(i)
                return True
            self.names, self.run = names, run
        return False


def only_layers(old, claims):
    """This edit closes nothing, and every operator that it adds comes with its proof."""
    for name, claim in claims.items():
        if claim.closed or not claim.proofs:
            raise Refused(f"The layers of {name} can not be edited in this way.")


# Writing them


def change(model, claims):
    """Returns the matrices that were put together: {number of a new outside weight: (numbers of the old ones in it)}."""
    writer = _Writer(model)
    for s in model.signatureDefs:
        if claim := claims.get(s.signatureKey.decode()):
            writer.graph(model.subgraphs[s.subgraphIndex], claim)
    return writer.made


class Tables:
    """Puts new parts into the tables of a model."""

    def __init__(self, model):
        self.model, self.buffers = model, {}

    def tensor(self, graph, like, **values):
        t = copy.copy(like)
        for name, value in values.items():
            setattr(t, name, value)
        graph.tensors.append(t)
        return len(graph.tensors) - 1

    def buffer(self, numbers):
        """The number of a buffer with these numbers; equal ones are stored once."""
        data = numbers.tobytes()
        if data not in self.buffers:
            self.buffers[data] = len(self.model.buffers)
            b = tfl.BufferT()
            b.data = np.frombuffer(data, "u1")
            self.model.buffers.append(b)
        return self.buffers[data]

    def code(self, name):
        kind = getattr(tfl.BuiltinOperator, name)
        for i, c in enumerate(self.model.operatorCodes):
            if max(c.builtinCode, c.deprecatedBuiltinCode) == kind:
                return i
        c = tfl.OperatorCodeT()
        c.builtinCode = c.deprecatedBuiltinCode = kind
        c.version = 1
        self.model.operatorCodes.append(c)
        return len(self.model.operatorCodes) - 1


class _Writer(Tables):
    def __init__(self, model):
        super().__init__(model)
        self.made = {}

    def graph(self, g, claim):
        """Puts the new operators in their places between those that stay."""
        self.g, self.count, new, waiting = g, 0, {}, []
        for p in claim.proofs:
            waiting.append(p)
            if isinstance(p, Block):
                result = {}  # {(tensors): the one that holds them behind each other}
                for q in waiting[:-1]:
                    new[q.new] = self.join(q, p.layer, result) if isinstance(q, Join) else self.row(q, result)
                new[p.new] = self.block(p, result[p.layer.parts])
                self.count, waiting = self.count + 1, []
        stay = iter([op for i, op in enumerate(g.operators) if i not in claim.gone])
        g.operators = [new[n] if n in new else next(stay) for n in range(len(g.operators) - len(claim.gone) + len(new))]

    def called(self, part):
        """The name of a new tensor. The layers of a graph are counted."""
        return f"linear_{self.count}.{part}".encode()

    # Constants and results

    def floats(self, like, name, numbers):
        """A constant of 32-bit floats in the graph."""
        numbers = np.asarray(numbers, "<f4")
        return self.tensor(self.g, like, name=name, shape=np.array([len(numbers)], "<i4"), shapeSignature=None, buffer=self.buffer(numbers))

    def last(self, like, name, tensors):
        """A tensor for several others of the graph behind each other, along their last axis."""
        size = [*like.shape[:-1], sum(int(t.shape[-1]) for t in tensors)]
        return self.tensor(self.g, like, name=name, shape=np.array(size, "<i4"), shapeSignature=None)

    # The three products

    def join(self, p, layer, result):
        """One product for several of the same vector. What is added to `a` stays in the product, and so its rounding does."""
        g, products = self.g, [self.g.operators[i] for i in p.old]
        matrices, outs = [g.tensors[o.inputs[1]] for o in products], [int(o.outputs[0]) for o in products]
        rows, q = [int(m.shape[0]) for m in matrices], copy.copy(matrices[0].quantization)
        if q is not None and q.scale is not None:
            q.scale = np.concatenate([m.quantization.scale for m in matrices])
            q.zeroPoint = np.concatenate([m.quantization.zeroPoint for m in matrices])
        size = np.array([sum(rows), matrices[0].shape[1]], "<i4")
        outside = self.outside(tuple(m.externalBuffer for m in matrices))
        matrix = self.tensor(g, matrices[0], name=self.called("matrix"), shape=size, shapeSignature=None, quantization=q, externalBuffer=outside)
        added = products[-1].inputs[2]
        bias = self.floats(g.tensors[added], self.called("bias"), [0.0] * sum(rows[:-1]) + [*layer.bias]) if added >= 0 else -1
        op = copy.copy(products[0])
        op.inputs = np.array([products[0].inputs[0], matrix, bias], "<i4")
        op.outputs = np.array([self.last(g.tensors[outs[0]], self.called("products"), [g.tensors[t] for t in outs])], "<i4")
        result[tuple(outs)] = int(op.outputs[0])
        return op

    def outside(self, old):
        """The number of an outside weight that holds these behind each other. All graphs share it."""
        for new, olds in self.made.items():
            if olds == old:
                return new
        stored = {b.id: b for b in self.model.externalBuffers}
        b = copy.copy(stored[old[0]])
        b.id, b.length = max(stored) + 1, sum(stored[i].length for i in old)
        self.model.externalBuffers.append(b)
        self.made[b.id] = old
        return b.id

    def row(self, p, result):
        """The results of the products behind each other, where their matrices can not be one."""
        parts, inputs, left = p.of, [], list(p.of)
        while left:
            done = next((ts for ts in result if ts == tuple(left[: len(ts)])), (left[0],))
            inputs.append(result.get(done, done[0]))
            left = left[len(done) :]
        op = tfl.OperatorT()
        op.opcodeIndex = self.code("CONCATENATION")
        op.builtinOptionsType, op.builtinOptions = tfl.BuiltinOptions.ConcatenationOptions, tfl.ConcatenationOptionsT()
        op.builtinOptions.axis = len(self.g.tensors[parts[0]].shape) - 1
        op.inputs = np.array(inputs, "<i4")
        op.outputs = np.array([self.last(self.g.tensors[parts[0]], self.called("z_b_a"), [self.g.tensors[t] for t in parts])], "<i4")
        result[tuple(parts)] = int(op.outputs[0])
        return op

    # The composite

    def block(self, p, joined):
        g, layer = self.g, p.layer
        weight, zeros = g.tensors[layer.weight], np.zeros(len(layer.rate))
        a_log = self.floats(weight, self.called("a_log"), np.log(-np.array(layer.rate)))
        nothing = self.floats(weight, self.called("dt_bias"), zeros)  # it is in the product already
        outer = [layer.conv, joined, a_log, nothing, layer.weight, layer.state, layer.mask]
        like = next(op for op in (g.operators[i] for i in p.old) if op.builtinOptions2 is not None)  # another composite
        op, options = copy.copy(like), copy.copy(like.builtinOptions2)
        options.name, options.version = NAME.encode(), 0
        options.compositeAttributes = np.frombuffer(encoded({"eps": layer.eps, "mode": 0, "norm_eps": layer.norm_eps}), "u1")
        options.decompositionSubgraphIndex = self.body(p, outer, joined)
        op.builtinOptions2, op.inputs, op.outputs = options, np.array(outer, "<i4"), np.array(layer.results, "<i4")
        return op

    def body(self, p, outer, joined):
        """The old operators, behind those that cut z, b and a apart again and give the mask its second shape."""
        g, layer, body = self.g, p.layer, tfl.SubGraphT()
        body.name, body.tensors, body.operators = f"{NAME}.impl_{len(self.model.subgraphs)}".encode(), [], []
        inner = {t: self.tensor(body, g.tensors[t], buffer=0, externalBuffer=0) for t in outer}
        body.inputs = np.array([inner[t] for t in outer], "<i4")

        def inside(t):
            if t >= 0 and t not in inner:
                inner[t] = self.tensor(body, g.tensors[t])
            return inner.get(t, -1)

        def add(old, inputs, outputs):
            op = copy.copy(old)
            op.inputs, op.outputs = np.array(inputs, "<i4"), np.array(outputs, "<i4")
            body.operators.append(op)

        first = g.operators[next(i for i in p.old if len(g.operators[i].inputs) == 3)]  # a SLICE
        at = 0
        for t in layer.parts:
            size = np.array(g.tensors[t].shape, "<i4")
            numbers = [np.array([0] * (len(size) - 1) + [at], "<i4"), size]
            places = [self.tensor(body, g.tensors[x], name=b"part", buffer=self.buffer(n)) for x, n in zip(first.inputs[1:], numbers)]
            add(first, [inner[joined], *places], [inside(t)])
            at += int(size[-1])
        widen = g.operators[layer.widen]
        add(widen, [inner[layer.mask], inside(int(widen.inputs[1]))], [inside(layer.wide_mask)])
        for op in (g.operators[i] for i in p.old):
            add(op, [inside(int(t)) for t in op.inputs], [inside(int(t)) for t in op.outputs])
        body.outputs = np.array([inner[t] for t in layer.results], "<i4")
        self.model.subgraphs.append(body)
        return len(self.model.subgraphs) - 1

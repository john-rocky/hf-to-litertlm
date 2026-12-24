"""The edit of linear.py for another way to spell a layer with linear attention out: that of OvisOCR3.

The layer is the same, and so are the composite and its kernel (see linear.py). What differs is what stands in the old graph:

    the SiLU stands behind the convolution, for q, k and v by itself: the convolution takes it in, use_silu of `odml.short_conv_step`
    all norms are written with single operators
    softplus(a) is log(exp(a) + 1), and a itself above 20
    the heads of all tokens lie as rows of one matrix behind the update: a RESHAPE gives the result of the block that shape again
    in a prompt, dt_bias is added behind the product and not in it, and a place without a token gets a = -30 in place of a mask

    find(skim, ends)           the layers that are spelled out in this way, as claims for inplace.py; nothing if one of them is not understood
    change(model, claims)      writes them
"""
import copy
from typing import NamedTuple

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import linear, short_conv
from .check_inplace import Claim
from .errors import Refused
from .folded import Shape
from .graph import encoded
from .linear import KEY, NAME, UPDATE
from .old_graph import constant


def moved(x):
    """x in another shape, or with its axes in another order: once, several times, or not at all. Whether the heads end up in the right places, the
    comparison with the kernel sees (gated_delta.py)."""
    return "RESHAPE|TRANSPOSE*", x


def divided(x, kind, eps):
    """x divided by the root of the sum, or of the mean, of its squares."""
    return "MUL", x, ("RSQRT", moved(("ADD", (kind, ("MUL", x, x), "_"), eps)))


def inputs(masked):
    """What the update gets."""
    real = (lambda x: ("MUL", x, "mask")) if masked else (lambda x: x)
    q = moved(("MUL", moved(divided(moved(real("q")), "SUM", "q_eps")), "q_gain"))
    k = moved(divided(moved(real("k")), "SUM", "k_eps"))
    a = ("ADD", ("ADD", ("MUL", "a", "mask"), "far_below"), "dt_bias") if masked else "a"
    a = moved(("MUL", ("SELECT", ("GREATER", a, "limit"), a, ("LOG", ("ADD", ("EXP", a), "one"))), "rate"))
    return q, k, moved(real("v")), moved(("LOGISTIC", "b")), a, "state"


def spelled_out(y):
    """What is made of its result."""
    z = moved("z")
    return moved(("MUL", ("MUL", divided(moved(y), "MEAN", "norm_eps"), "weight"), ("MUL", z, ("LOGISTIC", z))))


FORMS = [spelled_out((UPDATE, *inputs(masked))) for masked in (True, False)]
PART = ("SLICE", "conv", "at", "_")
SILU = ("MUL", PART, ("LOGISTIC", PART))  # q, k and v
FAR_BELOW = ("MUL", ("SUB", "one", "mask"), "value")  # what a place without a token gets for a
MASK = ("RESHAPE", ("CONCATENATION", "first", ("CAST", "grows")), "_")  # 1 for the first place, and for every one whose position is larger than that before it
FLOATS = ("q", "k", "v", "z", "b", "a", "state", "weight", "rate", "one", "limit", "q_eps", "k_eps", "q_gain", "norm_eps")


class Layer(NamedTuple):
    """Tensors and numbers of one layer in the old graph."""

    state: int
    mask: int  # -1 where every place holds a token
    parts: tuple  # z, b, a: the results of three products
    results: tuple  # what goes on to the next product, and the new state
    size: tuple  # of the block's result, [1, tokens, numbers]
    weight: tuple  # the gains behind the last norm
    rate: tuple  # -exp(a_log)
    bias: tuple  # dt_bias where the product adds it, else zeros
    dt_bias: tuple  # dt_bias where the layer adds it, else zeros
    like: int  # some constant of 32-bit numbers
    eps: float
    norm_eps: float


class Silu(NamedTuple):
    """The proof for a convolution that takes the SiLU in: a folded.Fold."""

    new: int
    old: tuple  # the convolution, and a SLICE, a LOGISTIC and a MUL for each of q, k and v
    heads: tuple  # q, k and v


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
            if (claim := _Reader(skim.model.signature(name).graph, call.graph).claim(ends[name].gone if name in ends else frozenset())) is None:
                return {}
            if claim.gone:
                claims[name] = claim
    return claims


class _Match(linear._Match):
    """A kind with a star stands for any number of such operators, one behind the other."""

    def fits(self, tensor, form):
        if isinstance(form, str) or not form[0].endswith("*"):
            return super().fits(tensor, form)
        i = None if tensor is None else self.reader.maker.get(tensor.index)
        if i is not None and (op := self.reader.operators[i]).kind in form[0][:-1].split("|"):
            names, run = dict(self.names), set(self.run)
            if self.fits(op.inputs[0], form):
                self.run.add(i)
                return True
            self.names, self.run = names, run
        return self.fits(tensor, form[1])


class _Reader(linear._Reader):
    def claim(self, cut):
        """What becomes of this graph, or None where a layer is written in a way that is not known here. The operators in `cut` go away anyhow."""
        gone, layers, shared, count = set(), {}, set(), 0
        for i, op in enumerate(self.operators):
            if op.kind == UPDATE and not self.readers[op.outputs[0].index] <= cut:
                if (found := self.layer(op) if self.plain_update(i) else None) is None:
                    return None
                silu, block = found
                joined, proofs = self.proofs([self.maker[t] for t in block.layer.parts], block)
                old = [*silu.old, *block.old, *joined]
                gone |= set(old)
                count += len(old)
                shared |= set(block.again)
                layers[max(block.old)] = [silu, *proofs, Shape(0)]  # where the last old operator stood, everything that the new ones need is there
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
        """(Silu, Block), or None."""
        result = update.outputs[0]
        while (readers := self.readers[result.index]) and self.operators[max(readers)].kind != "FULLY_CONNECTED":
            result = self.operators[max(readers)].outputs[0]
        match = next((m for m in (_Match(self, result, form) for form in FORMS) if m.found), None) if readers else None
        if match is None or not self.alone(match.run, (result, update.outputs[1])):
            return None
        t, last = match.names, [i for i in match.run if self.operators[i].outputs[0] is result]
        if self.operators[last[0]].kind != "RESHAPE":
            return None
        silu = self.silu([t[x] for x in "qkv"], match.run)
        if silu is None:
            return None
        products = [self.operators[self.maker[t[x].index]] if t[x].index in self.maker else None for x in "zba"]
        if any(p is None or p.kind != "FULLY_CONNECTED" or not self.readers[p.outputs[0].index] <= match.run for p in products):
            return None
        added = [p.inputs[2] if len(p.inputs) == 3 else None for p in products]
        bias = added[2] if "dt_bias" not in t else t["dt_bias"]  # in the product, or behind it, and never in both
        if added[0] is not None or added[1] is not None or "dt_bias" in t and added[2] is not None:
            return None
        again = ()
        if "mask" in t:
            low, mask = _Match(self, t["far_below"], FAR_BELOW), _Match(self, t["mask"], MASK)
            if not low.found or low.names["mask"] is not t["mask"] or not self.near(low.names["one"], 1) or not self.near(low.names["value"], -30):
                return None
            if not mask.found or not self.near(mask.names["first"], 1) or mask.names["grows"].type != "BOOL":
                return None
            again = tuple(sorted(low.run))
        if not self.sizes_fit(t, result, bias) or not self.numbers_fit(t):
            return None
        numbers = lambda x: tuple(x.values().reshape(-1).astype("f8").tolist())
        nothing = (0.0,) * t["state"].shape[1]
        (_, tokens, width) = t["z"].shape
        return silu, Block(0, tuple(sorted(match.run)), Layer(
            t["state"].index, t["mask"].index if "mask" in t else -1, tuple(t[x].index for x in "zba"), (result.index, update.outputs[1].index), (1, tokens, width),
            numbers(t["weight"]), numbers(t["rate"]), nothing if "dt_bias" in t else numbers(bias), numbers(bias) if "dt_bias" in t else nothing,
            t["weight"].index, numbers(t["q_eps"])[0], numbers(t["norm_eps"])[0],
        ), again)  # fmt: skip

    def alone(self, run, results):
        """Whether nobody else reads what will only exist inside a composite."""
        inner = {x.index for i in run for x in self.operators[i].outputs} - {x.index for x in results}
        return not inner & {x.index for x in self.graph.outputs} and all(self.readers[x] <= run for x in inner)

    def silu(self, heads, run):
        """The convolution in front of q, k and v with the three SiLUs, or None. `run` are the operators that read those."""
        found = [_Match(self, x, SILU) for x in heads]
        if not all(m.found for m in found) or any(m.names["conv"] is not found[0].names["conv"] for m in found):
            return None
        conv, at = found[0].names["conv"], [m.names["at"] for m in found]
        i, parts = self.maker.get(conv.index), {k for m in found for k in m.run}
        if i is None or self.operators[i].kind != short_conv.NAME or not self.readers[conv.index] <= parts or not self.alone(parts, heads):
            return None
        starts = [sum(x.shape[-1] for x in heads[:n]) for n in range(3)]
        if [x.values().tolist() if constant(self.graph, x) else None for x in at] != [[0, 0, n] for n in starts] or not all(self.readers[x.index] <= run for x in heads):
            return None
        try:
            a = short_conv.attributes(self.operators[i].attributes)
        except Refused:
            return None
        return None if a["use_silu"] or a["is_gated"] else Silu(0, (i, *sorted(parts)), tuple(x.index for x in heads))

    def near(self, x, value):
        return constant(self.graph, x) and np.allclose(x.values(), value, rtol=1e-6, atol=0)

    def sizes_fit(self, t, result, bias):
        """Whether the kernel takes the sizes and types of this layer (gated_delta_update_parser.cc, IsSupported)."""
        if any(t[x].type != "FLOAT32" for x in FLOATS) or bias is None or bias.type != "FLOAT32" or len(t["state"].shape) != 4 or len(t["z"].shape) != 3:
            return False
        (first, heads, key, value), (one, tokens, width), keys = t["state"].shape, t["z"].shape, t["q"].shape[-1]
        return (
            one == first == 1 and key == KEY and value % 16 == 0 and 16 <= value <= 128 and width == heads * value
            and keys > 0 and keys % KEY == 0 and heads % (keys // KEY) == 0
            and t["q"].shape == t["k"].shape == (1, tokens, keys) and t["v"].shape == (1, tokens, width)
            and t["b"].shape == t["a"].shape == (1, tokens, heads) and result.shape == (tokens, width)
            and ("mask" not in t or t["mask"].type == "FLOAT32" and t["mask"].shape == (1, tokens, 1))
            and all(constant(self.graph, x) and np.prod(x.shape) == n for x, n in ((t["rate"], heads), (bias, heads), (t["weight"], value)))
        )  # fmt: skip

    def numbers_fit(self, t):
        """Whether the constants of the layer are those that the kernel has inside."""
        eps = [t[x].values() if constant(self.graph, t[x]) else None for x in ("q_eps", "k_eps", "norm_eps")]
        return (
            self.near(t["one"], 1) and self.near(t["q_gain"], KEY**-0.5) and constant(self.graph, t["limit"]) and t["limit"].values().min() >= 16
            and all(x is not None and x.size == 1 and x > 0 for x in eps) and eps[0] == eps[1] and t["rate"].values().max() < 0
        )  # fmt: skip


# Writing them


def change(model, claims):
    """Returns the matrices that were put together: {number of a new outside weight: (numbers of the old ones in it)}."""
    writer = _Writer(model)
    for s in model.signatureDefs:
        if claim := claims.get(s.signatureKey.decode()):
            writer.graph(model.subgraphs[s.subgraphIndex], claim)
    return writer.made


class _Writer(linear._Writer):
    def floats(self, like, name, numbers):
        t = super().floats(like, name, numbers)
        self.g.tensors[t].externalBuffer = 0
        return t

    def graph(self, g, claim):
        """Puts the new operators in their places between those that stay."""
        self.g, self.count, new, waiting = g, 0, {}, []
        for p in claim.proofs:
            waiting.append(p)
            if isinstance(p, Shape):  # the last one of a layer
                self.layer(waiting, new)
                self.count, waiting = self.count + 1, []
        stay = iter([op for i, op in enumerate(g.operators) if i not in claim.gone])
        g.operators = [new[n] if n in new else next(stay) for n in range(len(g.operators) - len(claim.gone) + len(new))]

    def layer(self, proofs, new):
        silu, *products, block, shape = proofs
        joined, result = {}, block.layer.results[0]  # {(tensors): the one that holds them behind each other}
        new[silu.new], heads = self.silu(silu)
        for p in products:
            new[p.new] = self.join(p, block.layer, joined) if isinstance(p, linear.Join) else self.row(p, joined)
        new[block.new], whole = self.block(block, heads, joined[block.layer.parts], silu)
        last = copy.copy(next(self.g.operators[i] for i in block.old if result in self.g.operators[i].outputs))
        last.inputs = np.array([whole, last.inputs[1]], "<i4")
        new[shape.new] = last

    def silu(self, p):
        """(the convolution with the SiLU in it, its result: q, k and v behind each other)"""
        g, olds = self.g, [self.g.operators[i] for i in p.old]
        parts = [g.tensors[t] for t in p.heads]
        whole = self.last(parts[0], self.called("q_k_v"), parts)
        op, options = copy.copy(olds[0]), copy.copy(olds[0].builtinOptions2)
        body = _Body(self, f"{short_conv.NAME}.silu_{len(self.model.subgraphs)}", olds[0].inputs)
        for old in olds:
            body.again(old)
        join = tfl.OperatorT()
        join.opcodeIndex = self.code("CONCATENATION")
        join.builtinOptionsType, join.builtinOptions = tfl.BuiltinOptions.ConcatenationOptions, tfl.ConcatenationOptionsT()
        join.builtinOptions.axis = len(parts[0].shape) - 1
        out = self.tensor(body.graph, g.tensors[whole])
        body.add(join, [body.inside(t) for t in p.heads], [out])
        options.decompositionSubgraphIndex = body.done([out, body.inside(int(olds[0].outputs[1]))])
        options.compositeAttributes = np.frombuffer(encoded(flexbuffers.Loads(bytes(options.compositeAttributes)) | {"use_silu": True}), "u1")
        op.builtinOptions2, op.outputs = options, np.array([whole, olds[0].outputs[1]], "<i4")
        return op, whole

    def block(self, p, heads, joined, silu):
        """(the composite, its result in the shape that the kernel gives it)"""
        g, layer, like = self.g, p.layer, self.g.tensors[p.layer.like]
        constants = [self.floats(like, self.called(name), x) for name, x in (("a_log", np.log(-np.array(layer.rate))), ("dt_bias", layer.dt_bias), ("gain", layer.weight))]
        outer = [heads, joined, *constants, layer.state, *([layer.mask] if layer.mask >= 0 else [])]
        size = np.array(layer.size, "<i4")
        whole = self.tensor(g, g.tensors[layer.results[0]], name=self.called("result"), shape=size, shapeSignature=None)
        body = _Body(self, f"{NAME}.impl_{len(self.model.subgraphs)}", outer)
        cut = next(op for op in (g.operators[i] for i in silu.old) if len(op.inputs) == 3 and op.builtinOptions2 is None)  # a SLICE
        for source, parts in ((heads, silu.heads), (joined, layer.parts)):
            at = 0
            for t in parts:
                part = np.array(g.tensors[t].shape, "<i4")
                begin = np.array([0] * (len(part) - 1) + [at], "<i4")
                places = [self.tensor(body.graph, g.tensors[x], name=b"part", shape=np.array([len(n)], "<i4"), buffer=self.buffer(n)) for x, n in zip(cut.inputs[1:], (begin, part))]
                body.add(cut, [body.inside(source), *places], [body.inside(t)])
                at += int(part[-1])
        for i in (*p.again, *p.old):
            body.again(g.operators[i])
        last = next(g.operators[i] for i in p.old if layer.results[0] in g.operators[i].outputs)
        shape = self.tensor(body.graph, g.tensors[last.inputs[1]], name=b"shape", shape=np.array([len(size)], "<i4"), shapeSignature=None, buffer=self.buffer(size), externalBuffer=0)
        turn = copy.copy(last)
        if turn.builtinOptions is not None and turn.builtinOptions.newShape is not None:
            turn.builtinOptions = copy.copy(turn.builtinOptions)
            turn.builtinOptions.newShape = size
        out = self.tensor(body.graph, g.tensors[whole])
        body.add(turn, [body.inside(layer.results[0]), shape], [out])
        op = copy.copy(g.operators[silu.old[0]])  # another composite
        options = copy.copy(op.builtinOptions2)
        options.name, options.version = NAME.encode(), 0
        options.compositeAttributes = np.frombuffer(encoded({"eps": layer.eps, "mode": 0, "norm_eps": layer.norm_eps}), "u1")
        options.decompositionSubgraphIndex = body.done([out, body.inside(layer.results[1])])
        op.builtinOptions2, op.inputs, op.outputs = options, np.array(outer, "<i4"), np.array([whole, layer.results[1]], "<i4")
        return op, whole


class _Body:
    """The body of a composite. `outer` are the tensors of the graph that go into it."""

    def __init__(self, writer, name, outer):
        self.writer, self.outside, self.graph = writer, writer.g, tfl.SubGraphT()
        self.graph.name, self.graph.tensors, self.graph.operators = name.encode(), [], []
        self.of = {int(t): writer.tensor(self.graph, writer.g.tensors[t], buffer=0, externalBuffer=0) for t in outer}
        self.graph.inputs = np.array(list(self.of.values()), "<i4")

    def inside(self, t):
        """The tensor in here that stands for one of the graph; a constant comes with its numbers."""
        if t >= 0 and t not in self.of:
            self.of[t] = self.writer.tensor(self.graph, self.outside.tensors[t])
        return self.of.get(t, -1)

    def add(self, like, inputs, outputs):
        op = copy.copy(like)
        op.inputs, op.outputs = np.array(inputs, "<i4"), np.array(outputs, "<i4")
        self.graph.operators.append(op)

    def again(self, op):
        """An operator of the graph, as it is."""
        self.add(op, [self.inside(int(t)) for t in op.inputs], [self.inside(int(t)) for t in op.outputs])

    def done(self, outputs):
        """Puts the body into the model. Returns its number there."""
        self.graph.outputs = np.array(outputs, "<i4")
        self.writer.model.subgraphs.append(self.graph)
        return len(self.writer.model.subgraphs) - 1

"""An edit in place: a norm that is spelled out becomes one operator.

Most public files have a norm as the composite `odml.rms_norm`, for which a GPU has one kernel. Some spell it out in six operators, or in
seven where MEAN drops the last axis:

    x * RSQRT(MEAN(x * x) + epsilon) * gain        x * RSQRT(RESHAPE(MEAN(x * x) + epsilon)) * gain

Counted on a software GPU (LiteRT-LM 0.21.0), such a norm takes three kernels for one token and five for a prompt. With 16-bit numbers it
keeps the squares and their mean in 16 bits, where the kernel of the composite adds them up in 32.

    find(skim)                the norms that are spelled out so, as claims for inplace.py; what is written in another way stays as it is
    change(model, claims)     makes the old operators of a norm the body of the composite
    only_norms(old, claims)   refuses claims that say more than that

Whether the kernels compute what the body does is checked in rms_norm.py.
"""
import copy
from collections import defaultdict
from typing import NamedTuple

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_inplace import Claim
from .errors import Refused
from .graph import encoded
from .old_graph import constant
from .rms_norm import NAME, fits_gain

FORMS = [("MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL"), ("MUL", "MEAN", "ADD", "RESHAPE", "RSQRT", "MUL", "MUL")]


class Norm(NamedTuple):
    """Indices and epsilon for replacing one matched RMS-normalization sequence with a composite."""

    new: int
    old: tuple
    x: int
    gain: int
    epsilon: float


# Finding the norms


def find(skim, covered=None):
    from .inplace import prompt_ends  # not above, because inplace.py has this edit in its list

    claims, cut = {}, {name: claim.gone for name, claim in prompt_ends(skim).items()}  # these operators go, their norms too
    for name, call in skim.signatures.items():
        if any(op.name == "RSQRT" for op in call.graph.operators):
            skip = cut.get(name, frozenset()) | (covered or {}).get(name, frozenset())
            norms = _Reader(skim.model.graph(call.graph.index), set(call.graph.outputs)).norms(skip)
            if norms:
                claims[name] = _claim(norms, call.graph.count)
    return claims


def _claim(norms, count):
    """A composite stands where the last operator of its norm stood: everything that it needs is there, and nobody has read its result."""
    at, gone = {p.old[-1]: p for p in norms}, frozenset(i for p in norms for i in p.old)
    proofs, number = [], 0
    for i in range(count):
        if i in at:
            proofs.append(at[i]._replace(new=number))
        number += i in at or i not in gone
    return Claim(gone, frozenset(p.new for p in proofs), proofs=tuple(proofs))


class _Reader:
    """Reads the norms of one graph."""

    def __init__(self, graph, outputs):
        self.graph, self.outputs, self.readers = graph, outputs, defaultdict(list)
        # The reader can insert transposes or leave out a dequantization. Claims use the numbers in the file.
        self.operators = {o.at: o for o in graph.operators if not o.added}
        for i, op in self.operators.items():
            for t in op.inputs:
                if t is not None:
                    self.readers[t.index].append(i)

    def norms(self, cut):
        found = (
            self.norm(i) for i, op in self.operators.items()
            if op.kind == "MUL" and len(op.inputs) == 2 and op.inputs[0] is not None and op.inputs[0] is op.inputs[1]
        )
        return [p for p in found if p and cut.isdisjoint(p.old)]

    def norm(self, i):
        """The norm that begins with the squares of operator i, or None where they are the beginning of something else."""
        run = self.chain(i)
        ops = [self.operators[k] for k in run]
        form = next((f for f in FORMS if tuple(op.kind for op in ops[: len(f)]) == f), None)
        if form is None:
            return None
        run, ops = run[: len(form)], ops[: len(form)]
        square, mean, add, root, scaled, last = *ops[:3], *ops[-3:]
        x, made = square.inputs[0], [op.outputs[0] for op in ops]
        axes, epsilon, again, gain = self.other(mean, made[0]), self.other(add, made[1]), self.other(scaled, root.outputs[0]), self.other(last, made[-2])
        if any(op.option(0, "b") for op in (square, add, scaled, last)):  # with something behind it, such as a RELU
            return None
        if again is not x or constant(self.graph, x) or self.outputs & {t.index for t in made[:-1]}:
            return None
        if not all(constant(self.graph, t) for t in (axes, epsilon, gain)) or gain.table.number(10, "I"):  # numbers in another section
            return None
        width, count = x.shape[-1] if x.shape else 0, lambda t: int(np.prod(t.shape))
        if any(t.type != "FLOAT32" for t in (x, epsilon, gain, made[-1])) or count(epsilon) != 1 or gain.shape[-1:] != (width,) or count(gain) != width:
            return None
        if len(x.shape) not in (3, 4) or x.shape[0] != 1 or made[-1].shape != x.shape or root.outputs[0].shape != (*x.shape[:-1], 1):
            return None
        if axes.values().reshape(-1).tolist() not in ([-1], [len(x.shape) - 1]) or not 0 < epsilon.values().reshape(-1)[0] < 1:
            return None
        if not fits_gain(gain.values()):
            return None
        return Norm(0, tuple(sorted(run)), x.index, gain.index, float(epsilon.values().reshape(-1)[0]))

    def chain(self, i):
        """The operators from i on, as long as each is the only reader of what the one before it makes."""
        run = [i]
        while len(run) < len(FORMS[-1]):
            outputs = self.operators[run[-1]].outputs
            if len(outputs) != 1 or len(behind := self.readers[outputs[0].index]) != 1:
                break
            run.extend(behind)
        return run

    @staticmethod
    def other(op, tensor):
        """The second input of an operator that reads `tensor`, in whatever order they stand; None if there is no such one."""
        others = [t for t in op.inputs if t is not tensor]
        return others[0] if len(op.inputs) == 2 and len(others) == 1 else None


def only_norms(old, claims):
    """This edit closes nothing, and every operator that it adds comes with its proof."""
    for name, claim in claims.items():
        if claim.closed or not claim.proofs:
            raise Refused(f"The norms of {name} can not be edited in this way.")


# Writing them


def change(model, claims):
    for s in model.signatureDefs:
        if claim := claims.get(s.signatureKey.decode()):
            g = model.subgraphs[s.subgraphIndex]
            new = {p.new: composite(model, g, p, f"norm_{n}") for n, p in enumerate(claim.proofs)}
            stay = iter([op for i, op in enumerate(g.operators) if i not in claim.gone])
            g.operators = [new[n] if n in new else next(stay) for n in range(len(g.operators) - len(claim.gone) + len(new))]


def composite(model, g, p, name):
    gain = p.gain
    if len(g.tensors[gain].shape) > 1:  # the kernels want a plain list; it is the same constant once more, in another shape
        gain = tensor(g, g.tensors[gain], name=f"{name}.gain".encode(), shape=np.array(g.tensors[gain].shape[-1:], "<i4"), shapeSignature=None)
    op, options = tfl.OperatorT(), tfl.StableHLOCompositeOptionsT()
    options.name, options.decompositionSubgraphIndex = NAME.encode(), body(model, g, p, [p.x, gain])
    options.compositeAttributes = np.frombuffer(encoded({"epsilon": p.epsilon}), "u1")
    op.opcodeIndex, op.inputs, op.outputs = code(model), np.array([p.x, gain], "<i4"), np.array(g.operators[p.old[-1]].outputs, "<i4")
    op.builtinOptions2Type, op.builtinOptions2 = tfl.BuiltinOptions2.StableHLOCompositeOptions, options
    return op


def body(model, g, p, outer):
    """The old operators, in a graph of their own. Those that read the gain in its old shape keep that constant."""
    inside = tfl.SubGraphT()
    inside.name, inside.tensors, inside.operators = f"{NAME}.impl_{len(model.subgraphs)}".encode(), [], []
    inner = {t: tensor(inside, g.tensors[t], buffer=0, externalBuffer=0) for t in outer}
    inside.inputs = np.array([inner[t] for t in outer], "<i4")
    for old in (g.operators[i] for i in p.old):
        op = copy.copy(old)
        for t in (int(t) for t in (*old.inputs, *old.outputs)):
            if t not in inner:
                inner[t] = tensor(inside, g.tensors[t])
        op.inputs, op.outputs = (np.array([inner[int(t)] for t in ts], "<i4") for ts in (old.inputs, old.outputs))
        inside.operators.append(op)
    inside.outputs = np.array(inside.operators[-1].outputs, "<i4")
    model.subgraphs.append(inside)
    return len(model.subgraphs) - 1


def tensor(graph, like, **values):
    """Adds a tensor like another one, and returns its number."""
    t = copy.copy(like)
    for field, value in values.items():
        setattr(t, field, value)
    graph.tensors.append(t)
    return len(graph.tensors) - 1


def code(model):
    """The number of the composite in the list of the kinds of operators. Old readers find a 127 there, for all that came after it."""
    kind = tfl.BuiltinOperator.STABLEHLO_COMPOSITE
    for i, c in enumerate(model.operatorCodes):
        if c.builtinCode == kind:
            return i
    c = tfl.OperatorCodeT()
    c.builtinCode, c.deprecatedBuiltinCode, c.version = kind, 127, 1
    model.operatorCodes.append(c)
    return len(model.operatorCodes) - 1

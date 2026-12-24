"""An edit in place: the state of a short convolution is laid the way a GPU takes it.

Some layers mix every token with the few before it and keep those from call to call: LFM2, and the linear attention of Qwen 3.5. Public files
write that as the composite `odml.short_conv_step`, for which a GPU has a kernel. Older files keep the state as [1, H, L - 1] and have the
weights as [H, 1, L], for H numbers of a token and a convolution over L of them. Since LiteRT-LM 0.20.0 the kernel takes [1, L - 1, H] and
[1, L, H] alone, and the runtime does not open a file on a GPU that has the older kind.

    find(skim)                 the operators whose state lies the older way, as claims for inplace.py; nothing if one of them is not understood
    change(model, claims)      turns the state where it enters and leaves a graph, and the weights with it
    only_states(old, claims)   refuses claims that say more than that

The new operator has the old one in its body, as it is, between two TRANSPOSEs. So a CPU, which computes the body, gets the numbers of the old
file to the last bit. short_conv.py compares the body with what the kernel computes. A conversation begins with a state of zeros, and zeros
look the same from both sides. A GPU with an older runtime would read the new state the old way, so the new file asks for that release.
"""
import copy

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_inplace import Claim
from .errors import Refused
from .folded import TURN, WEIGHT, Turned
from .linear import Tables
from .old_graph import constant
from .short_conv import NAME, attributes


LENGTH = "conv_L_cache", 3


def fact(skim):
    """One sentence about the old layout, including layouts that this tool cannot turn."""
    for call in skim.signatures.values():
        for op in call.graph.operators:
            if op.name == NAME and is_older(call.graph, op):
                one, width, kept = call.graph.shape(op.inputs[1])
                return (
                    f"LiteRT-LM 0.20.0 and later do not open the old layout on a GPU: its convolutions keep their last "
                    f"tokens as [{one}, {width}, {kept}], and since then a GPU takes [{one}, {kept}, {width}] alone. A CPU takes both."
                )
    return None


def find(skim):
    claims = {}
    for name, call in skim.signatures.items():
        older = [i for i, op in enumerate(call.graph.operators) if op.name == NAME and is_older(call.graph, op)]
        if older:
            graph, operators = skim.model.graph(call.graph.index), call.graph.operators
            try:
                for i in older:
                    attributes(read_attributes(operators[i]))
            except Refused:
                return {}
            weights, states = [graph.tensors[operators[i].inputs[2]] for i in older], [state_of(call, operators[i]) for i in older]
            if None in states or any(w.type != "FLOAT32" or not constant(graph, w) for w in weights):
                return {}
            here = frozenset(older)
            claims[name] = Claim(here, here, proofs=tuple(Turned(i, (i,), w) for i, w in zip(older, weights)), turned=tuple(states))
    turned = {state for claim in claims.values() for state in claim.turned}
    for name, call in skim.signatures.items():  # a state goes through all graphs, so it has to be turned in all of them
        if turned & {port for port, _ in (*call.inputs, *call.outputs)} != set(claims[name].turned if name in claims else ()):
            return {}
    return claims


def is_older(graph, op):
    """Whether state and weights of an operator lie the older way."""
    if len(op.inputs) < 3 or len(op.outputs) != 2:
        return False
    length = read_attributes(op).get(*LENGTH)
    size = graph.shape(op.outputs[0])
    if not size or type(length) is not int:
        return False
    width = size[-1]
    state, new, weight = (graph.shape(t) for t in (op.inputs[1], op.outputs[1], op.inputs[2]))
    return state == new == [1, width, length - 1] and weight == [width, 1, length]


def read_attributes(op):
    raw = bytes(op.table.table(12).numbers(2, "u1"))
    return flexbuffers.Loads(raw) if raw else {}


def state_of(call, op):
    """The name under which the state of an operator enters and leaves the graph. None if it is no port, or somebody else reads or makes it."""
    came, goes = ([port for port, t in ports if t == x] for ports, x in ((call.inputs, op.inputs[1]), (call.outputs, op.outputs[1])))
    uses = sum(t in (op.inputs[1], op.outputs[1]) for o in call.graph.operators for t in (*o.inputs, *o.outputs))
    return came[0] if came == goes and len(came) == 1 and uses == 2 else None


def only_states(old, claims):
    """This edit takes nothing out of a graph, and closes nothing."""
    for name, claim in claims.items():
        if claim.closed or claim.gone != claim.added or not len(claim.gone) == len(claim.proofs) == len(claim.turned) or any(type(p) is not Turned for p in claim.proofs):
            raise Refused(f"The states of {name} can not be turned in this way.")


def change(model, claims):
    writer = _Writer(model)
    for s in model.signatureDefs:
        if claim := claims.get(s.signatureKey.decode()):
            writer.graph(model.subgraphs[s.subgraphIndex], claim)


class _Writer(Tables):
    def graph(self, g, claim):
        self.g, g.operators = g, list(g.operators)
        for count, p in enumerate(claim.proofs):
            g.operators[p.new] = self.operator(g.operators[p.old[0]], p.weight, f"conv_{count}")

    def operator(self, old, weight, name):
        g, op, options, states = self.g, copy.copy(old), copy.copy(old.builtinOptions2), (int(old.inputs[1]), int(old.outputs[1]))
        before = [g.tensors[t] for t in states]
        for t in states:
            g.tensors[t] = copy.copy(g.tensors[t])
            for field in ("shape", "shapeSignature"):
                if (size := getattr(g.tensors[t], field)) is not None:
                    setattr(g.tensors[t], field, size[TURN])
        numbers = np.ascontiguousarray(weight.values().transpose(WEIGHT), "<f4")
        like = g.tensors[old.inputs[2]]
        turned = self.tensor(g, like, name=f"{name}.weight".encode(), shape=np.array(numbers.shape, "<i4"), shapeSignature=None, buffer=self.buffer(numbers), externalBuffer=0)
        op.inputs = np.array([*old.inputs[:2], turned, *old.inputs[3:]], "<i4")
        options.decompositionSubgraphIndex = self.body(old, op, before)
        op.builtinOptions2 = options
        return op

    def body(self, old, new, states):
        """The old operator with its weights, between a TRANSPOSE of the state that comes and one of the state that goes."""
        g, body = self.g, tfl.SubGraphT()
        body.name, body.tensors = f"{NAME}.turned_{len(self.model.subgraphs)}".encode(), []
        empty = dict(buffer=0, externalBuffer=0)
        ports, results = ([self.tensor(body, g.tensors[t], **empty) for t in some] for some in (new.inputs, new.outputs))
        came, goes = (self.tensor(body, t, **empty) for t in states)
        weight = self.tensor(body, g.tensors[old.inputs[2]])
        order = self.tensor(body, states[0], name=b"order", type=tfl.TensorType.INT32, shape=np.array([len(TURN)], "<i4"), shapeSignature=None, buffer=self.buffer(np.array(TURN, "<i4")), externalBuffer=0)
        inside = copy.copy(old)
        inside.inputs, inside.outputs = np.array([ports[0], came, weight, *ports[3:]], "<i4"), np.array([results[0], goes], "<i4")
        body.operators = [self.turn(ports[1], order, came), inside, self.turn(goes, order, results[1])]
        body.inputs, body.outputs = np.array(ports, "<i4"), np.array(results, "<i4")
        self.model.subgraphs.append(body)
        return len(self.model.subgraphs) - 1

    def turn(self, x, order, y):
        op = tfl.OperatorT()
        op.opcodeIndex = self.code("TRANSPOSE")
        op.builtinOptionsType, op.builtinOptions = tfl.BuiltinOptions.TransposeOptions, tfl.TransposeOptionsT()
        op.inputs, op.outputs = np.array([x, order], "<i4"), np.array([y], "<i4")
        return op

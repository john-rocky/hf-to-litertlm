"""What stands in front of the layers of a decoder, and between them, and is a part of no layer.

A model that reads pictures has such operators. A piece of a picture has three places, its time, its row and its column, and the graph works
them out from the position and from a flag that lies behind the vector of the token; and further vectors of a picture, which lie there too, are added
to the hidden state behind some layers. So the layers get from outside the hidden state, the cosine and sine that they turn by, and the
vectors that are added. The operators are not understood here, and need not be: they are copied one by one, with their numbers, and only the
layers are written anew.

Where the position alone decides on cosine and sine, the operators that make them are not copied: they are run for every position, and the new graph
looks up what they give. A GPU that computes in 16 bits keeps the digits of a cosine, but not those of a large angle.

    front = Front(model, tables, config)
    front.values(rows, places)     what the layers get for some tokens, by the operators of the old graph `decode`, as reference.decoder takes it
    front.prove()                  every other graph of the file gives them the same, at every position
    front.copy(name, g, ports)     the same operators in a new graph
    front.table                    cosine and sine for every position, where a new graph can look them up
    front.of_new(model)            what the layers of a new model get
    front.compare(model, tables)   finds every operator in the finished graph, number by number, and that the layers there take what these make
"""
import hashlib
from functools import cached_property

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import progress
from .errors import Refused
from .fields import chosen, content, numbers
from .flow import Flow
from .graph import NUMPY
from .old_graph import constant
from .roles import PORT, first_state, hidden_values, products
from .rotation import LOOKUPS, both_of, factors_of
from .simulate import Part, random

LARGE = 1 << 20  # bytes of a constant from which on it is a weight of the model, and no number of an operator in front of the layers
CLOSE = 1e-12  # how far two graphs may lie apart that compute the same steps in 64 bits
LAYS_OUT = {"SLICE", "CONCATENATION", "GATHER"}  # how cosine and sine are laid out for a row of all heads
FEW, SOME = 16, 64  # a graph of fewer tokens than FEW is run SOME times with a flag of 0 and of 1


def vectors_between(flow):
    """{layer: value}: what is added to the hidden state behind a layer and comes from the input `embeddings`, but not through the hidden state."""
    port = flow.inputs.get("embeddings")
    if port is None:
        return {}
    state, _ = hidden_values(flow)
    outside, found = flow.forward([port])[2] - state, {}
    if not outside:
        return {}
    matrices = products(flow)
    keys = [x for x, name in flow.outputs.items() if (m := PORT.match(name)) and m[1] == "k"]
    made_by = [{s.index for s in flow.backward([x], matrices)[1]} for x in keys]  # the matrices of the keys, layer by layer
    for s in flow.steps:
        given, own = outside.intersection(s.inputs), state.intersection(s.inputs)
        if s.kind == "ADD" and given and own:
            behind = {t.index for t in flow.backward(own)[0]}
            layer = sum(bool(m & behind) for m in made_by) - 1
            if layer in found:
                raise Refused(f"The graph adds two vectors of its input to the hidden state behind layer {layer}, which this tool does not write.")
            found[layer] = min(given)
    return found


def heads_turned_by(flow, factors, head_dim):
    """The values behind `factors` that have one number for each of a head: before they got other sizes, or were laid out for a row of all heads. The way
    back leads through operators that only move numbers, and through the change of a sign. What any other one makes is taken as it is."""
    found, line = set(), list(factors)
    while line:
        x = line.pop()
        made = flow.maker.get(x)
        if made is None:
            continue
        moves = made.kind in LAYS_OUT or made.kind == "MUL" and -1.0 in map(flow.number, made.inputs)
        if made.kind in ("RESHAPE", "EXPAND_DIMS", "SQUEEZE") or moves and flow.tensors[x].shape[-1] != head_dim:
            line += [y for y in made.inputs if y is not None and y not in flow.fixed]
        else:
            found.add(x)
    return found


class Handed:
    """What one graph hands to its layers: tensors of this graph."""

    def __init__(self, signature, config):
        self.signature, self.tokens, self.width = signature, signature.inputs["input_pos"].shape[0], config.input_width or config.hidden
        flow = Flow(signature)
        tensors = lambda values: [flow.tensors[x] for x in values]
        start = first_state(flow) if config.input_width else None
        if config.input_width and start is None:
            raise Refused(f"It is not known where the hidden state begins in the graph {signature.name}.")
        self.hidden = tensors([start]) if config.input_width else []
        turn = heads_turned_by(flow, factors_of(flow, hidden_values(flow)[1]), config.head_dim) if config.given_rotation else ()
        self.turn = tensors(sorted(turn))
        self.in_one_row = len(turn) == 1 and flow.maker[min(turn)].kind in LOOKUPS  # as the writer looks up cosine and sine for q and k in one
        between = {layer: flow.tensors[x] for layer, x in sorted(vectors_between(flow).items())}
        last = config.layers - 1  # nobody reads the hidden state behind the last layer of a prompt
        if {*between, last} != {*config.vectors_between, last}:
            raise Refused(f"The graph {signature.name} adds vectors to the hidden state behind other layers than decode.")
        self.between = between
        if self.turn:
            self._cosine_first(config.head_dim)

    def _cosine_first(self, head_dim):
        """At position 0, and for a vector of zeros, the cosine is 1 and the sine 0."""
        widths = [head_dim // 2 * 3 + 4] if self.in_one_row else [head_dim] * 2
        if [t.shape[-1] for t in self.turn] != widths or any(np.prod(t.shape) != self.tokens * t.shape[-1] for t in self.turn):
            raise Refused(f"The layers of {self.signature.name} do not all turn their heads by the same cosine and sine, one row for every token.")
        a, b = self.pair(Part(self.signature, self.turn).values(embeddings=np.zeros((self.tokens, self.width)), input_pos=np.zeros(self.tokens, np.int64)))
        if np.all(a == 0) and np.all(b == 1):
            self.turn.reverse()
        elif not (np.all(a == 1) and np.all(b == 0)):
            raise Refused("The heads are turned by numbers that are not 1 and 0 at position 0, so they are not the cosine and sine of an angle.")

    def pair(self, turn):
        """Cosine and sine [T, D] from the values of `self.turn`."""
        rows = [x.reshape(self.tokens, -1) for x in turn]
        return both_of(rows[0]) if self.in_one_row else rows

    @cached_property
    def part(self):
        part = Part(self.signature, [*self.hidden, *self.turn, *self.between.values()])
        if other := set(part.ports) - {"embeddings", "input_pos"}:
            raise Refused(f"The part in front of the layers reads the input {min(other)}, which this tool does not know there.")
        return part

    def starts(self, cache):
        """Where its tokens have to begin, one time after the other, to see every position."""
        return sorted({min(at, cache - self.tokens) for at in range(0, cache, self.tokens)})

    def everything(self, rows, places, at):
        """What it makes for its tokens from position `at` on, as one list."""
        some, first, end = slice(at, at + self.tokens), len(self.hidden), len(self.hidden) + len(self.turn)
        found = self.part.values(embeddings=rows[some], input_pos=places[some])
        found[first:end] = self.pair(found[first:end])
        return [x.reshape(self.tokens, -1) for x in found]

    def values(self, rows, places):
        """(hidden state [T, N] or None, (cosine, sine) [T, D] or None, {layer: [T, N]}) for as many tokens as the graph takes."""
        found = self.everything(rows, places, 0)
        first = found.pop(0) if self.hidden else None
        turn = (found.pop(0), found.pop(0)) if self.turn else None
        return first, turn, dict(zip(self.between, found, strict=True))


class Front:
    """The same for all graphs of a file. tables() opens the fields.Graph of the model, which only a copy needs."""

    def __init__(self, model, tables, config):
        self.config, self._open = config, tables
        self.handed = {name: Handed(model.signature(name), config) for name in model.signature_names}
        self.computed = False  # `--form rotation.computed`: the operators that make cosine and sine are copied even where a table could hold what they give
        self.asked = None, ()  # the last graph that operators() was asked about: the proof asks for each several times, one after the other

    @cached_property
    def tables(self):
        return self._open()

    @cached_property
    def table(self):
        """Cosine and sine [positions, D / 2] as numbers of 32 bits, where the position alone decides on them, so that a new graph can look them up; else None."""
        c, decode = self.config, self.handed["decode"]
        part = Part(decode.signature, decode.turn)
        if set(part.ports) != {"input_pos"} or c.cache % 2:  # an odd length only holds the place of another one, and a table needs one of its own
            return None
        rows = [decode.pair(part.values(input_pos=np.array([at]))) for at in range(c.cache)]
        return tuple(np.concatenate(x)[:, : c.head_dim // 2].astype("f4").astype("f8") for x in zip(*rows))

    @property
    def looks_up(self):
        """Whether the new graphs look them up."""
        return self.table is not None and not self.computed

    def of_new(self, model):
        """What the layers of a new model get: the same, or cosine and sine of `table`. It is shown here that every graph looks up these, at every position; the
        comparison with the plain decoder runs it at a few of them only."""
        if not self.looks_up:
            return self
        self.prove(model)
        return LookedUp(self)

    def _kept(self, handed):
        """The hidden state, and cosine and sine if a new graph does not look them up."""
        return [*handed.hidden, *(() if self.looks_up else handed.turn)]

    def _copied(self, handed):
        """The operators that go into a new graph as they are."""
        return Part(handed.signature, [*self._kept(handed), *handed.between.values()]).operators

    @property
    def kinds(self):
        """The operators of `decode` that it holds."""
        return [o.kind for o in self.handed["decode"].part.operators]

    @property
    def reads_vectors(self):
        """Whether it needs the input `embeddings`: a graph with it can not take the numbers of the tokens and look the vectors up by itself."""
        return any("embeddings" in handed.part.ports for handed in self.handed.values())

    def operators(self, signature):
        """id() of its operators in any graph of this model, also in one that was opened again for a shorter cache, or written anew. Every other operator there
        is a part of the layers."""
        if signature.graph is not self.asked[0]:
            self.asked = signature.graph, {id(o) for o in Handed(signature, self.config).part.operators}
        return self.asked[1]

    def in_words(self):
        """What a reader of the report should know of it: one sentence for each field of Config that speaks of it, and what this tool does."""
        c, text = self.config, []
        if c.input_width:
            text.append(f"The input `embeddings` has {c.input_width:,} numbers for a token: its vector of {c.hidden:,}, and behind it more, as in models that read pictures.")
        if self.looks_up:
            text.append("The heads are turned by angles that are no position times a frequency, as for a picture that always stands at the same place. The new graph looks up their cosine and sine.")
        elif c.given_rotation:
            text.append("The heads are turned by a cosine and sine that operators in front of the layers make, and not by the position times a frequency.")
        if c.vectors_between:
            text.append(f"Further vectors of the input are added behind the layers {', '.join(map(str, c.vectors_between))}.")
        if copied := self._copied(self.handed["decode"]):
            text.append(f"This tool does not know these {len(copied)} operators: it copies them one by one and writes only the layers anew.")
        return " ".join([*text, "Ask both files about a picture before you use the new one."])

    def values(self, rows, places):
        """(hidden state in front of layer 0, {`given`, `between`: see reference.decoder}) for these tokens, by the operators of `decode`, one after the other."""
        progress.part("the operators in front of the layers, token by token")
        found = [self.handed["decode"].values(row[None], place[None]) for row, place in zip(rows, places, strict=True)]
        first, turns, between = zip(*found)
        beside = lambda parts: None if parts[0] is None else np.concatenate(parts)
        turn = None if turns[0] is None else tuple(map(beside, zip(*turns)))
        return rows if first[0] is None else beside(first), {"given": turn, "between": {layer: beside([b[layer] for b in between]) for layer in between[0]}}

    def _halves(self, cosine, sine):
        """A pair of numbers of a head, one in each half of it, is turned by one angle; the new graph reads only the numbers of the first half."""
        half = self.config.head_dim // 2
        if any(np.abs(x[:, :half] - x[:, half:]).max() > CLOSE for x in (cosine, sine)):
            raise Refused("The graph turns the two halves of a head by different numbers, so they are not the cosine and sine of an angle.")

    def prove(self, new=None):
        """Shows that every graph makes the same for a token, at every position of the context: these operators may tell positions apart by comparisons,
        so no position speaks for another. A flag may be one of the numbers behind the vector, so these are random numbers first, and then all
        of them 0 or 1. Graphs of a few tokens have to be run very often; with 0 and 1 they only see some of the positions.
        `new` is a model that was written anew: its graphs are held against the old ones, and what they look up against `table`.
        Returns the largest difference."""
        progress.part("the operators in front of the layers, at every position")
        c, worst = self.config, 0.0
        places, rows = np.arange(c.cache), random("rows in front", (c.cache, c.input_width or c.hidden))
        longest = max(self.handed.values(), key=lambda handed: handed.tokens)
        graphs = {name: Handed(new.signature(name), c) for name in new.signature_names} if new else self.handed
        turn = slice(len(longest.hidden), len(longest.hidden) + 2)
        for fill in (None, 0.0, 1.0) if c.input_width else (None,):
            if fill is not None:
                rows[:, c.hidden :] = fill
            right = [np.empty((c.cache, x.shape[1])) for x in longest.everything(rows, places, 0)]
            for at in longest.starts(c.cache):
                for all_of_it, x in zip(right, longest.everything(rows, places, at)):
                    all_of_it[at : at + len(x)] = x
            if longest.turn:
                self._halves(*right[turn])
            if new and self.looks_up:
                right[turn] = [np.tile(t, 2) for t in self.table]
            for name, handed in graphs.items():
                often = 1 if fill is None or handed.tokens >= FEW else max(1, c.cache // handed.tokens // SOME)
                for at in handed.starts(c.cache)[::often]:
                    found = handed.everything(rows, places, at)
                    worst = max([worst, *(float(np.abs(x - y[at : at + len(x)]).max()) for x, y in zip(found, right, strict=True))])
                    if not worst <= CLOSE:
                        raise Refused(f"In front of its layers the graph {name} makes something else than {longest.signature.name} (positions from {at} on).")
        return worst

    def copy(self, name, g, ports):
        """`ports`: {name of an input of the new graph `g`: number of its tensor}"""
        return Copy(self.handed[name], self.tables, g, ports)

    def compare(self, model, tables, names=None):
        """Finds every operator of these in the new graph, read anew from its bytes (`model` and `tables` are its two readers): of the same kind, version and
        options, with outputs of the same size and type, and on inputs of which the same is true, back to the ports and the constants. What the
        layers get has to be made by them, too: the proof runs the new graph at a few positions, and a change at another one would not show.
        Returns {name of a graph: number of operators}."""
        found = {}
        for name in names or self.handed:
            handed = self.handed[name]
            old, new = (Fingerprints(t, name) for t in (self.tables, tables))
            own, there = {id(o) for o in self._copied(handed)}, set(new.of_operators.values())
            wanted = [o.at for o in handed.signature.graph.operators if id(o) in own]
            for i in wanted:
                if old.of_operators.get(i) not in there:
                    raise Refused(f"Operator {i} of {name}, {self.tables.codes[old.graph.Operators(i).OpcodeIndex()]}, is not in the new graph as it was.")
            taken = Handed(model.signature(name), self.config)
            pairs = zip(self._kept(handed), self._kept(taken), strict=True)
            pairs = [*pairs, *((t, taken.between[layer]) for layer, t in handed.between.items() if layer in taken.between)]
            if any(old.values[a.index] != new.values.get(b.index) for a, b in pairs):
                raise Refused(f"The layers of {name} do not get what the operators in front of them make.")
            found[name] = len(wanted)
        if self.looks_up:  # no operator to find again: the numbers themselves, at every position
            self.prove(model)
        return found


class LookedUp:
    """The front of a graph that looks up cosine and sine: rounded to 32 bits."""

    def __init__(self, front):
        self.front, self.operators = front, front.operators

    def values(self, rows, places):
        first, handed = self.front.values(rows, places)
        return first, handed | {"given": tuple(t[places] for t in self.front.table)}


class Copy:
    """Puts operators of an old graph into the new graph `g`: each of them once, and only when somebody asks for a value behind it."""

    def __init__(self, handed, tables, g, ports):
        self.handed, self.tables, self.g = handed, tables, g
        self.known = {id(t): ports[name] for name, t in handed.part.ports.items()}
        graph = tables.model.Subgraphs(tables.signatures[handed.signature.name].SubgraphIndex())
        self.stored = {id(o): graph.Operators(o.at) for o in handed.signature.graph.operators if not o.added}

    @property
    def hidden(self):
        return self._take(self.handed.hidden[0])

    @property
    def turn(self):
        """Cosine and sine."""
        return tuple(self._take(t) for t in self.handed.turn)

    def between(self, layer):
        return self._take(self.handed.between[layer])

    def _take(self, tensor):
        for o in Part(self.handed.signature, [tensor]).operators:
            if id(o.outputs[0]) not in self.known:
                self._operator(o)
        return self.known[id(tensor)]

    def _operator(self, o):
        if o.body is not None or id(o) not in self.stored:
            raise Refused(f"In front of the layers stands the operator {o.kind}, which has a body of its own; this tool does not copy such.")
        stored, g = self.stored[id(o)], self.g
        op, code = tfl.OperatorT.InitFromObj(stored), self.tables.model.OperatorCodes(stored.OpcodeIndex())
        if op.intermediates is not None and len(op.intermediates):
            raise Refused(f"In front of the layers stands the operator {o.kind} with tensors of its own beside its outputs; this tool does not copy such.")
        op.debugMetadataIndex = -1  # none: it is a place in a table of the old file
        op.opcodeIndex = g.model.code(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), code.Version())
        op.inputs = [-1 if t is None else self._input(t) for t in o.inputs]
        op.outputs = [self._output(t) for t in o.outputs]
        g.sub.operators.append(op)

    def _type(self, tensor):
        if (number := getattr(tfl.TensorType, tensor.type, None)) not in NUMPY:
            raise Refused(f"In front of the layers stand numbers of the type {tensor.type}, which this tool does not copy.")
        return number

    def _input(self, tensor):
        if id(tensor) not in self.known:
            if not constant(self.handed.signature.graph, tensor) or tensor.place[1] > LARGE:
                raise Refused(f"The part in front of the layers reads {tensor.name}, which is a weight of the model.")
            self.known[id(tensor)] = self.g.constant(tensor.values(), tensor.shape, self._type(tensor))
        return self.known[id(tensor)]

    def _output(self, tensor):
        self.known[id(tensor)] = self.g.tensor(tensor.shape, self._type(tensor))
        return self.known[id(tensor)]


class Fingerprints:
    """What every operator of a graph computes, as a hash over its kind, version and options, the sizes and types of its outputs, and the same of all
    that it reads, back to the ports and the constants. Composites, and what lies behind them or behind a weight, have none. Nothing of the
    copy above is used here.

    of_operators, values    {number of an operator: hash}, {number of a tensor: hash}"""

    def __init__(self, tables, name):
        self.tables, signature = tables, tables.signatures[name]
        self.graph = graph = tables.model.Subgraphs(signature.SubgraphIndex())
        self.of_operators, self.values = {}, {-1: "nothing"}
        known = self.values
        for port in map(signature.Inputs, range(signature.InputsLength())):
            known[port.TensorIndex()] = _hash("port", port.Name(), self._size(port.TensorIndex()))
        operators = [graph.Operators(i) for i in range(graph.OperatorsLength())]
        made = {t for op in operators for t in numbers(op, "Outputs")}
        for i, op in enumerate(operators):
            inputs, outputs = numbers(op, "Inputs"), numbers(op, "Outputs")
            known.update({t: x for t in set(inputs) - made - known.keys() if (x := self._constant(t))})
            if op.BuiltinOptions2Type() or not known.keys() >= set(inputs):
                continue
            code = tables.model.OperatorCodes(op.OpcodeIndex())
            kind = max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), code.Version(), code.CustomCode()
            more = [numbers(op, field) for field in ("CustomOptions", "MutatingVariableInputs", "Intermediates")]
            options = content(chosen(op, "builtinOptions", "BuiltinOptions"))
            own = self.of_operators[i] = _hash(kind, options, more, [known[t] for t in inputs], [self._size(t) for t in outputs])
            known.update({t: _hash(own, k) for k, t in enumerate(outputs)})

    def _size(self, index):
        """Its size and type, whether it has scales, and whether it keeps its numbers from call to call."""
        t = self.graph.Tensors(index)
        scales = t.Quantization()
        return numbers(t, "Shape"), t.Type(), scales is not None and scales.ScaleLength() + scales.DetailsType() > 0, t.IsVariable()

    def _constant(self, index):
        """None for a weight."""
        t = self.graph.Tensors(index)
        place = None if t.ExternalBuffer() else self.tables.inside[t.Buffer()]
        if t.ExternalBuffer() or place and place.count > LARGE:
            return None
        return _hash("constant", b"".join(map(bytes, place.pieces())) if place else b"", self._size(index))


def _hash(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()

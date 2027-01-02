"""The proof for operators that an edit adds: they are old ones in another form.

    Join(new, old)     one matrix product in place of several of the same vector; their rows stand behind each other
    Row(new, of)      results behind each other, as one
    Fold(new, old)     a composite whose body holds old operators, in their order; behind them it may lay a result in another way
    Shape(new)         a RESHAPE that gives such a result of a composite the shape back that it had in the old graph
    Lay(new, of)       a RESHAPE that gives a tensor of the old graph another shape for a composite, whose body gives it the old one back
    Enter(new, of)     a CAST that gives a tensor of the old graph in 16-bit floats, for products only
    Half(new, old)     an old matrix product between such a CAST and one back
    Leave(new, of)     the CAST back to the 32-bit floats of the old graph
    Turned(new, old)   an old composite with a state that lies the other way: its body is the old operator between two TRANSPOSEs

A product with a RELU behind it may stand in a body as a RELU of its own, where another product is the same but for that and its result is there.

Everything is compared as in check_inplace.py: kind, version and options of every operator, name, type, shape and scales of every tensor,
every number. A CPU without a kernel for the composite computes its body, and so the very same.

A kernel goes by the name, the attributes and the inputs of a composite and never looks into the body. What it makes of them is not shown
here. So a composite passes only when MEANINGS has a check for its name: check(attributes, constants, body) raises Refused where a kernel
would compute something else than the body.
"""
from collections import Counter
from typing import Callable, NamedTuple

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import gated_delta, rms_norm, short_conv
from .errors import Refused
from .fields import blank, chosen, content, nameless, numbers, without

MEANINGS = {gated_delta.NAME: gated_delta.check, rms_norm.NAME: rms_norm.check, short_conv.NAME: short_conv.check}
AGAIN = {"ADD", "SUB", "MUL", "SUM", "RESHAPE", "CAST"}  # what a body may compute once more, for operators that work for several layers
SIZES = "shape", "shapeSignature"
FLOAT, FLOAT16, HALF_BYTES = tfl.TensorType.FLOAT32, tfl.TensorType.FLOAT16, tfl.TensorType.INT4
TURN, WEIGHT = [0, 2, 1], [1, 2, 0]  # the axes of a state that lies the other way, and those of the weights that go with it


class Join(NamedTuple):
    new: int  # the number of the product in the new graph
    old: tuple  # the numbers of the products in the old graph, in the order of their rows


class Fold(NamedTuple):
    new: int  # the number of the composite in the new graph
    old: tuple  # the numbers of the operators in the old graph, in the order of the body


class Shape(NamedTuple):
    new: int  # the number of a RESHAPE in the new graph
    old = ()  # it stands for no operator


class Lay(NamedTuple):
    new: int  # the number of a RESHAPE in the new graph
    of: int  # the tensor of the old graph that it lays in another shape
    old = ()  # it stands for no operator


class Turned(NamedTuple):
    new: int  # the number of a composite in the new graph
    old: tuple  # the number of the same one in the old graph, alone. A state goes in and comes out, [1, a, b] there and [1, b, a] here
    weight: object = None  # its weights, for the edit that turns them; the proof reads its own


class Enter(NamedTuple):
    new: int  # the number of a CAST in the new graph
    of: int  # the tensor of the old graph that it turns into 16-bit floats
    old = ()  # it stands for no operator


class Half(NamedTuple):
    new: int  # the number of the product in the new graph
    old: tuple  # the number of the same one in the old graph, alone


class Leave(NamedTuple):
    new: int  # the number of a CAST in the new graph
    of: int  # the tensor of the old graph that it makes, which was the result of the product
    old = ()  # it stands for no operator


class Row(NamedTuple):
    new: int  # the number of a CONCATENATION in the new graph
    of: tuple  # the tensors of the old graph that stand behind each other in its result; some may come from a Join
    old = ()  # it stands for no operator


class Folded(NamedTuple):
    """What a check of the meaning gets to see."""

    name: str
    attributes: dict
    constants: list  # for every input its numbers, 32-bit floats, or None if it is computed
    added: Callable  # added(k): the numbers that the matrix product in front of input k adds to each row of its result, or None
    truth: Callable  # truth(k): whether input k is made of truth values, and so holds nothing but 0 and 1
    unread: list  # the inputs, by their place, that no operator of the body reads
    body: object  # the Graph of old_graph.py
    options: list  # of the custom operators in the body, as bytes


class Parts:
    """The proofs of one graph. `values` gives for tensors of the new graph the tensor of the old one that has the same value."""

    def __init__(self, comparison, old, new, pair, back, where, states=frozenset()):
        self.c, self.pair, self.back, self.where, self.states = comparison, pair, back, where, states
        (_, self.old_tensors, self.before), (_, self.new_tensors, self.after) = old, new
        self.makes = {t: op for op in self.before for t in numbers(op, "Outputs")}
        self.makes_new = {t: op for op in self.after for t in numbers(op, "Outputs")}
        self.values = {}
        self.joined = {}  # {a tensor that holds results behind each other: {(first number, count): old tensor}}
        self.shaped = {}  # {a result of a composite: the old tensor with the same numbers in another shape}
        self.laid = {}  # {an input of a composite, or of a Row: the same}
        self.results = set()  # all tensors of both kinds
        self.entered, self.halved = {}, {}  # {a tensor of 16-bit floats in the new graph: the old one of 32-bit floats}, in front of products and behind them

    def prove(self, proofs):
        for p in proofs:
            {Join: self.join, Row: self.row, Shape: self.old_shape, Lay: self.lay, Turned: self.turned,
             Enter: self.enter, Half: self.half, Leave: self.leave}.get(type(p), self.fold)(p)
        ends = Counter(t for op in self.before for get in ("Inputs", "Outputs") for t in numbers(op, get) if t in self.states)
        own = [t for p in proofs if isinstance(p, Turned) for get in ("Inputs", "Outputs") for t in numbers(self.before[p.old[0]], get) if t in self.states]
        if sorted(own) != sorted(self.states) or ends != Counter(own):
            self.differ("somebody else reads or makes a state that lies the other way")
        for t, parts in self.joined.items():
            if parts:
                self.differ(f"nothing cuts {tensor_name(self.new_tensors, t)} into its old parts")
        if self.halved:
            self.differ("nothing turns the result of a product back into 32-bit floats")
        return self.values

    def differ(self, what):
        self.c.differ(f"{what}, in {self.where}")

    def origin(self, t):
        """(tensor, types on the way) behind all RESHAPE and CAST of the old graph. Where that is the same for two tensors, so are their
        numbers, in the same order: a RESHAPE moves none, and a CAST looks at one at a time."""
        types = [self.old_tensors[t].Type()]
        while t in self.makes and (kind := self.c.old.codes[self.makes[t].OpcodeIndex()]) in ("RESHAPE", "CAST"):
            t = numbers(self.makes[t], "Inputs")[0]
            types += [self.old_tensors[t].Type()] if kind == "CAST" else []
        return t, types

    def truth(self, t):
        """Whether a tensor of the new graph holds nothing but 0 and 1: it is made of truth values, and of constants that are 0 or 1, and nothing has
        changed them on the way."""
        old = self.laid.get(t, self.back.get(t, -1))
        return old >= 0 and self._only_truth(old)

    def _only_truth(self, t):
        op, tensor = self.makes.get(t), self.old_tensors[t]
        if tensor.Type() == tfl.TensorType.BOOL:
            return True
        if op is None:
            have = self.floats(self.c.old, tensor)
            return have is not None and set(have.tolist()) in ({0.0}, {1.0}, {0.0, 1.0})
        kind, ins = self.c.old.codes[op.OpcodeIndex()], numbers(op, "Inputs")
        if kind == "CONCATENATION":
            return not chosen(op, "builtinOptions", "BuiltinOptions").FusedActivationFunction() and all(map(self._only_truth, ins))
        return kind in ("RESHAPE", "CAST") and self._only_truth(ins[0])

    def added(self, t):
        """What the matrix product that makes a tensor of the new graph adds to each row, or None; for a Row the numbers of all its parts."""
        kind = self.c.new.codes[self.makes_new[t].OpcodeIndex()] if t in self.makes_new else None
        ins = numbers(self.makes_new[t], "Inputs") if kind else []
        if kind == "CONCATENATION" and t in self.results:
            parts = [(self.added(i), shape(self.new_tensors[i])[-1]) for i in ins]
            return np.concatenate([np.zeros(n, "<f4") if have is None else have for have, n in parts])
        if kind != "FULLY_CONNECTED" or len(ins) < 3 or ins[2] < 0:
            return None
        if (have := self.floats(self.c.new, self.new_tensors[ins[2]])) is None:
            raise Refused(f"This tool can not read what the matrix product in front of a layer adds, in {self.where}.")
        return have

    # Several products become one

    def same_but_relu(self, plain, other):
        """Whether two products of the old graph have the same options and inputs, but for a RELU behind the second one."""
        c, relu = self.c, tfl.ActivationFunctionType.RELU
        one, two = (chosen(op, "builtinOptions", "BuiltinOptions") for op in (plain, other))
        if c.old.codes[plain.OpcodeIndex()] != "FULLY_CONNECTED" or one is None or two is None or (one.FusedActivationFunction(), two.FusedActivationFunction()) != (0, relu):
            return False
        but = lambda kind, field, value: None if field == "fusedActivationFunction" or kind == "Operator" and field in ("inputs", "outputs", "intermediates") else value
        a, b = numbers(plain, "Inputs"), numbers(other, "Inputs")
        if content(plain, but) != content(other, but) or len(a) != len(b) or a[0] != b[0]:
            return False
        return all(x == y or x >= 0 and y >= 0 and self._same_constant(self.old_tensors[x], self.old_tensors[y]) for x, y in zip(a[1:], b[1:]))

    def _same_constant(self, x, y):
        c = self.c
        if nameless(x) != nameless(y) or c.tensor(x)[1] or c.tensor(y)[1] or bool(x.ExternalBuffer()) != bool(y.ExternalBuffer()):
            return False
        a, b = self._weight(c.old, x), self._weight(c.old, y)
        return a is not None and b is not None and (a == b or a.count == b.count and all(bytes(p) == bytes(q) for p, q in zip(a.pieces(), b.pieces())))

    def join(self, p):
        c, new = self.c, self.after[p.new]
        olds, what = [self.before[i] for i in p.old], f"the product {p.new} is not the products {', '.join(map(str, p.old))}"
        if len(olds) < 2 or {c.old.codes[o.OpcodeIndex()] for o in olds} | {c.new.codes[new.OpcodeIndex()]} != {"FULLY_CONNECTED"}:
            self.differ(f"{what}: not all of them are matrix products")
        if any(c.operator(c.old, o) != c.operator(c.new, new) for o in olds):
            self.differ(f"{what}: their options")
        ins, (x, matrix, bias), (out,) = [numbers(o, "Inputs") for o in olds], numbers(new, "Inputs"), numbers(new, "Outputs")
        if any(len(i) != 3 or not self.pair(i[0], x) for i in ins):
            self.differ(f"{what}: they do not take the same vector")
        rows = self._rows([self.old_tensors[i[1]] for i in ins], self.new_tensors[matrix], what)
        self._bias([i[2] for i in ins], rows, bias, what)
        outs = [numbers(o, "Outputs")[0] for o in olds]
        a, b = [self.old_tensors[t] for t in outs], self.new_tensors[out]
        if any(shape(t)[:-1] != shape(b)[:-1] or shape(t)[-1] != n for t, n in zip(a, rows)) or shape(b)[-1] != sum(rows):
            self.differ(f"{what}: the sizes of their results")
        if any(blank(t) != blank(b) for t in a):
            self.differ(f"{what}: the type of their results")
        self.joined[out] = {(sum(rows[:k]), rows[k]): t for k, t in enumerate(outs)}
        self.results.add(out)

    def _rows(self, olds, new, what):
        """The matrices: the same type and columns, and rows, scales, zero points and numbers behind each other. Returns the rows of each."""
        c, sizes = self.c, [shape(t) for t in olds]
        if any(len(s) != 2 or s[1] != sizes[0][1] for s in sizes) or shape(new) != [sum(s[0] for s in sizes), sizes[0][1]]:
            self.differ(f"{what}: the sizes of the matrices")
        if any(blank(t) != blank(new) for t in olds):
            self.differ(f"{what}: the type of the matrices")
        quantized = [t.Quantization() for t in (*olds, new)]
        if any(q is not None and q.DetailsType() for q in quantized):
            self.differ(f"{what}: a matrix with scales for blocks")
        if any(q is not None and q.ScaleLength() for q in quantized):
            if any(q is None or q.QuantizedDimension() != 0 or q.ScaleLength() != shape(t)[0] for q, t in zip(quantized, (*olds, new))):
                self.differ(f"{what}: a matrix without a scale for each row")
            for get in ("ScaleAsNumpy", "ZeroPointAsNumpy"):
                a = [np.atleast_1d(getattr(q, get)()) for q in quantized]
                if not np.array_equal(bits(np.concatenate(a[:-1])), bits(a[-1])):
                    self.differ(f"{what}: the scales of the matrices")
        elif len({q and content(q) for q in quantized}) != 1:  # such a table may be there and hold nothing
            self.differ(f"{what}: the tables of the matrices")
        if new.Type() == HALF_BYTES and any(r * n % 2 for r, n in sizes):
            self.differ(f"{what}: a matrix of 4 bits ends in the middle of a byte")
        places = [self._weight(c.old, t) for t in olds]
        if None in places or not same_rows(places, self._weight(c.new, new)):
            self.differ(f"{what}: the numbers of the matrices")
        stored = [c.old.stored.get(t.ExternalBuffer()) for t in olds] + [c.new.stored.get(new.ExternalBuffer())]
        if len({b and content(b, without("ExternalBuffer", "id", "offset", "length")) for b in stored}) != 1:
            self.differ(f"{what}: the way in which the matrices are stored")
        return [s[0] for s in sizes]

    @staticmethod
    def _weight(graph, tensor):
        return graph.outside.get(tensor.ExternalBuffer()) if tensor.ExternalBuffer() else graph.inside[tensor.Buffer()]

    def _bias(self, olds, rows, new, what):
        """The numbers that are added: behind each other too, and zeros for a product that had none."""
        if all(t < 0 for t in olds):
            if new >= 0:
                self.differ(f"{what}: the new one adds something")
            return
        parts = [np.zeros(n, "<f4") if t < 0 else self.floats(self.c.old, self.old_tensors[t]) for t, n in zip(olds, rows)]
        have = None if new < 0 else self.floats(self.c.new, self.new_tensors[new])
        if have is None or any(p is None for p in parts) or shape(self.new_tensors[new]) != [sum(rows)] or [len(p) for p in parts] != rows:
            self.differ(f"{what}: what they add is no list of 32-bit numbers, one for each row")
        if not np.array_equal(bits(np.concatenate(parts)), bits(have)):
            self.differ(f"{what}: the numbers that they add")

    def same_constant(self, index, new):
        """Whether a constant in a body is this one of the old graph."""
        c, old = self.c, self.old_tensors[index]
        if not any(p for p in (c.old.inside[old.Buffer()], old.ExternalBuffer())):
            return False
        x, y = c.tensor(old), c.tensor(new)
        if x != y or x[1]:  # scales that are tensors themselves are not followed into a body
            return False
        name = tensor_name(self.old_tensors, index)
        c.constant(old.Buffer(), new.Buffer(), name)
        c.weight(old.ExternalBuffer(), new.ExternalBuffer(), name)
        return True

    def whole_numbers(self, tensor):
        """The numbers of a constant of the new graph, or None if it holds none of this type."""
        place = self.c.new.inside[tensor.Buffer()]
        return None if tensor.Type() != tfl.TensorType.INT32 or place is None else np.frombuffer(b"".join(bytes(p) for p in place.pieces()), "<i4").tolist()

    @staticmethod
    def floats(graph, tensor):
        """The numbers of a constant of 32-bit floats, else None."""
        place = graph.inside[tensor.Buffer()]
        if tensor.Type() != FLOAT or place is None or tensor.ExternalBuffer():
            return None
        return np.frombuffer(b"".join(bytes(p) for p in place.pieces()), "<f4")

    # Results stand behind each other

    def row(self, p):
        op, what = self.after[p.new], f"the row {p.new}"
        options, (out,), left, at, parts = chosen(op, "builtinOptions", "BuiltinOptions"), numbers(op, "Outputs"), list(p.of), 0, {}
        whole = shape(self.new_tensors[out])
        last = isinstance(options, tfl.ConcatenationOptions) and options.Axis() in (-1, len(whole) - 1) and not options.FusedActivationFunction()
        if self.c.new.codes[op.OpcodeIndex()] != "CONCATENATION" or not last:
            self.differ(f"{what} does not put its inputs behind each other")
        for t in numbers(op, "Inputs"):
            size = shape(self.new_tensors[t])[-1]
            inside = {(0, size): self.laid[t]} if t in self.laid else self.joined.pop(t, None) if t in self.results else {(0, size): left[0] if left else -1}
            if not inside:
                self.differ(f"{what} holds a joined result that is used already")
            for (start, size), old in sorted(inside.items()):
                if not left or left.pop(0) != old or t not in self.results and t not in self.laid and not self.pair(old, t):
                    self.differ(f"{what} holds something else")
                parts[at + start, size] = old
            at += shape(self.new_tensors[t])[-1]
            if shape(self.new_tensors[t])[:-1] != whole[:-1] or nameless(self.new_tensors[t], "shape") != nameless(self.new_tensors[out], "shape"):
                self.differ(f"{what}: the sizes or types of its inputs")
        if left or at != whole[-1]:
            self.differ(f"{what} is not complete")
        self.joined[out] = parts
        self.results.add(out)

    # A product computes in 16 bits

    def enter(self, p):
        source, target = self._cast(p, FLOAT, FLOAT16)
        if not self.pair(p.of, source) or not self._halves(p.of, target):
            self.differ(f"the CAST {p.new} does not give {tensor_name(self.old_tensors, p.of)} in 16 bits")
        self.entered[target] = p.of

    def half(self, p):
        old, new, what = self.before[p.old[0]], self.after[p.new], f"the product {p.new}"
        ins, outs = ((numbers(old, get), numbers(new, get)) for get in ("Inputs", "Outputs"))
        if self.c.old.codes[old.OpcodeIndex()] != "FULLY_CONNECTED" or self.c.operator(self.c.old, old) != self.c.operator(self.c.new, new):
            self.differ(f"{what} is another operator")
        if len(ins[0]) != len(ins[1]) or self.entered.get(ins[1][0]) != ins[0][0] or not all(self.pair(a, b) for a, b in zip(ins[0][1:], ins[1][1:])):
            self.differ(f"{what} reads something else")
        if [len(ts) for ts in outs] != [1, 1] or not self._halves(outs[0][0], outs[1][0]):
            self.differ(f"{what} has another result")
        self.halved[outs[1][0]] = outs[0][0]

    def leave(self, p):
        source, target = self._cast(p, FLOAT16, FLOAT)
        if self.halved.pop(source, None) != p.of or not self.pair(p.of, target):
            self.differ(f"the CAST {p.new} does not give {tensor_name(self.old_tensors, p.of)} back")
        self.values[target] = p.of

    def _cast(self, p, before, after):
        op = self.after[p.new]
        ins, outs, options = numbers(op, "Inputs"), numbers(op, "Outputs"), chosen(op, "builtinOptions", "BuiltinOptions")
        if self.c.new.codes[op.OpcodeIndex()] != "CAST" or len(ins) != 1 or len(outs) != 1 or options is None:
            self.differ(f"operator {p.new} is no CAST")
        kinds = self.new_tensors[ins[0]].Type(), self.new_tensors[outs[0]].Type()
        if kinds != (before, after) or (options.InDataType(), options.OutDataType()) != kinds:
            self.differ(f"the CAST {p.new} is between other types")
        if (code := op.OpcodeIndex()) >= self.c.old.model.OperatorCodesLength() and self.c.new.model.OperatorCodes(code).Version() != 1:
            self.differ(f"the CAST {p.new} has a version that no runtime may know")
        return ins[0], outs[0]

    def _halves(self, old, new):
        """Whether a computed tensor of the new graph is an old one but for its type."""
        a, b = self.old_tensors[old], self.new_tensors[new]
        return (a.Type(), b.Type()) == (FLOAT, FLOAT16) and nameless(a, "type") == nameless(b, "type") and new not in self.back and not b.Buffer() and not b.ExternalBuffer() and not b.IsVariable()

    # A result gets its old shape back

    def old_shape(self, p):
        op, what = self.after[p.new], f"the RESHAPE {p.new}"
        ins, outs = numbers(op, "Inputs"), numbers(op, "Outputs")
        old = self.shaped.get(ins[0]) if len(ins) == 2 else None
        if self.c.new.codes[op.OpcodeIndex()] != "RESHAPE" or len(outs) != 1 or old is None or not self.pair(old, outs[0]):
            self.differ(f"{what} does not give an old result back")
        self._says_its_shape(ins[1], outs[0], what)
        self.values[outs[0]] = old

    def lay(self, p):
        """For a composite or a row; not the old shape again, so that nobody can take the one for the other."""
        op, what = self.after[p.new], f"the RESHAPE {p.new}"
        ins, outs = numbers(op, "Inputs"), numbers(op, "Outputs")
        if self.c.new.codes[op.OpcodeIndex()] != "RESHAPE" or len(ins) != 2 or len(outs) != 1 or not self.pair(p.of, ins[0]):
            self.differ(f"{what} does not take {tensor_name(self.old_tensors, p.of)} from the old graph")
        a, b = self.old_tensors[p.of], self.new_tensors[outs[0]]
        if nameless(a, *SIZES) != nameless(b, *SIZES) or np.prod(shape(a)) != np.prod(shape(b)) or shape(a) == shape(b):
            self.differ(f"{what}: the type or the size of its result")
        self._says_its_shape(ins[1], outs[0], what)
        self.laid[outs[0]] = p.of

    def _says_its_shape(self, t, out, what):
        """The shape that a RESHAPE is told is that of its result."""
        size, place = self.new_tensors[t], self.c.new.inside[self.new_tensors[t].Buffer()]
        if size.Type() != tfl.TensorType.INT32 or place is None or t in self.makes_new:
            self.differ(f"{what} has no constant for its shape")
        if np.frombuffer(b"".join(bytes(x) for x in place.pieces()), "<i4").tolist() != shape(self.new_tensors[out]):
            self.differ(f"{what} gives another shape than it says")

    # Operators become the body of a composite

    def fold(self, p):
        c, op, what = self.c, self.after[p.new], f"operator {p.new}"
        options = chosen(op, "builtinOptions2", "BuiltinOptions2")
        if not isinstance(options, tfl.StableHLOCompositeOptions):
            self.differ(f"{what} is no composite")
        name = options.Name().decode()
        what, (body, tensors, operators) = f"the composite {name} ({what})", c.read(1, options.DecompositionSubgraphIndex())
        ins, inner = numbers(op, "Inputs"), numbers(body, "Inputs")
        if len(ins) != len(inner) or min(ins) < 0 or len(set(inner)) != len(inner) or any(numbers(op, "MutatingVariableInputs")) or numbers(op, "Intermediates"):
            self.differ(f"{what} does not fit its body")
        for n, b in zip(ins, inner):
            if nameless(self.new_tensors[n]) != nameless(tensors[b]):
                self.differ(f"{what} and its body do not have the same input {b}")
        left = [*getattr(p, "again", ()), *p.old]
        if any(c.old.codes[self.before[i].OpcodeIndex()] not in AGAIN for i in getattr(p, "again", ())):
            self.differ(f"{what} computes something once more that may be there only once")
        reader, last = _Body(self, dict(zip(inner, ins)), tensors, left, what), set(numbers(body, "Outputs"))
        for number, inside in enumerate(operators):
            kind = c.new.codes[inside.OpcodeIndex()]
            if reader.cuts(inside, kind) or reader.again(inside, kind) or not left and reader.lays(inside, kind, last):
                continue
            if not left:
                self.differ(f"{what} has in its body the operator {number}, which the old graph does not have there")
            old = self.before[left.pop(0)]
            if not reader.apart(old, inside, kind):
                reader.same(old, inside)
        if left:
            self.differ(f"{what} leaves out the operators {', '.join(map(str, left))}")
        reader.finish(numbers(body, "Outputs"), numbers(op, "Outputs"))
        self._meaning(name, options, ins, [k for k, b in enumerate(inner) if b not in reader.read])

    # A state lies the other way

    def turned(self, p):
        """The same composite with the same attributes. In its body stands the old operator, which reads and makes the state in the old order.
        Its weights are a constant there; outside they lie in the order that goes with the state."""
        c, old, op, what = self.c, self.before[p.old[0]], self.after[p.new], f"operator {p.new}"
        options = chosen(op, "builtinOptions2", "BuiltinOptions2")
        if len(p.old) != 1 or not isinstance(options, tfl.StableHLOCompositeOptions) or c.operator(c.old, old) != c.operator(c.new, op):
            self.differ(f"{what} is not the composite in whose place it stands")
        name = options.Name().decode()
        what, (body, tensors, operators) = f"the composite {name} ({what})", c.read(1, options.DecompositionSubgraphIndex())
        kinds = [c.new.codes[o.OpcodeIndex()] for o in operators]
        if kinds != ["TRANSPOSE", "STABLEHLO_COMPOSITE", "TRANSPOSE"] or c.operator(c.new, operators[1]) != c.operator(c.old, old):
            self.differ(f"the body of {what} is not the old operator between two TRANSPOSEs")
        for x, y in zip(c.bodies_of(old), c.bodies_of(operators[1]), strict=True):
            c.body(x, y, what)
        ends = [[numbers(o, get) for o in (old, op, body, operators[1])] for get in ("Inputs", "Outputs")]
        places = [[k for k, t in enumerate(some[0]) if t in self.states] for some in ends]
        if any(len({*map(len, some)}) != 1 or len(at) != 1 or min(map(min, some)) < 0 for some, at in zip(ends, places)):
            self.differ(f"{what} does not fit its body")
        (before, after, ports, middle), (made, makes, results, inner), ((i,), (o,)) = *ends, places
        (x, came), (goes, y) = ([numbers(operators[n], get) for get in ("Inputs", "Outputs")] for n in (0, 2))
        turns = (x[0], came) == (ports[i], [middle[i]]) and (goes[0], y) == (inner[o], [results[o]])
        if not turns or any(len(t) != 2 or self.whole_numbers(tensors[t[1]]) != TURN for t in (x, goes)):
            self.differ(f"{what} does not exchange the axes of its state on the way in and out")
        alike = [(self.new_tensors[t], tensors[b]) for t, b in zip(after + makes, ports + results)]
        alike += [(self.old_tensors[before[i]], tensors[middle[i]]), (self.old_tensors[made[o]], tensors[inner[o]])]
        if any(nameless(a) != nameless(b) for a, b in alike) or any(a != b for n, (a, b) in enumerate(zip(inner, results)) if n != o):
            self.differ(f"{what} and its body do not have the same inputs and results")
        weights = [n for n, (a, b) in enumerate(zip(middle, ports)) if n != i and a != b]
        for n, (a, b) in enumerate(zip(before + made, after + makes)):
            if n in weights:
                if not self.same_constant(a, tensors[middle[n]]) or not self._same_weights(self.old_tensors[a], self.new_tensors[b]):
                    self.differ(f"{what}: its weights {tensor_name(self.old_tensors, a)}")
            elif not self.pair(a, b):
                self.differ(f"{what} reads or makes something else than {tensor_name(self.old_tensors, a)}")
        self.values |= dict(zip(makes, made))
        once = [*ports, *came, *inner, *y]  # what comes in and what an operator makes
        if len(set(once)) != len(once) or len({*once, *middle, x[1], goes[1]}) != len(tensors):
            self.differ(f"{what} has a tensor in its body that nothing uses, or one that is made twice")
        self._meaning(name, options, after, weights)

    def _same_weights(self, old, new):
        """Whether a constant holds the numbers of the old one, with its axes in the order WEIGHT."""
        place, have, sizes = self._weight(self.c.old, old), self.floats(self.c.new, new), ("shape", "shapeSignature")
        if old.Type() != FLOAT or place is None or have is None or nameless(old, *sizes) != nameless(new, *sizes):
            return False
        want = np.frombuffer(b"".join(bytes(p) for p in place.pieces()), "<f4").reshape(shape(old)).transpose(WEIGHT)
        return shape(new) == list(want.shape) and want.tobytes() == have.tobytes()

    def _meaning(self, name, options, ins, unread):
        if name not in MEANINGS:
            raise Refused(f"This tool can not tell whether a kernel for {name} computes what the operators in its place did.")
        raw = bytes(options.CompositeAttributesAsNumpy()) if options.CompositeAttributesLength() else b""
        attributes = flexbuffers.Loads(raw) if raw else {}
        have = [self.floats(self.c.new, self.new_tensors[n]) for n in ins]
        index = options.DecompositionSubgraphIndex()
        custom = [op for op in self.c.read(1, index)[2] if self.c.new.codes[op.OpcodeIndex()].startswith("custom")]
        custom = [op.CustomOptionsAsNumpy().tobytes() if op.CustomOptionsLength() else b"" for op in custom]
        added, truth = (lambda k: self.added(ins[k])), (lambda k: self.truth(ins[k]))
        MEANINGS[name](Folded(name, attributes, have, added, truth, unread, self.c.new.places.graph(index), custom))


class _Body:
    """Reads the body of one composite and keeps which of its tensors has the value of which tensor of the old graph."""

    def __init__(self, parts, outer, tensors, old, what):
        self.p, self.c, self.outer, self.tensors, self.what = parts, parts.c, outer, tensors, what
        self.value, self.read, self.used = {}, set(), set(outer)
        self.rows, self.shaped = {}, {}  # results of the body that are laid in another way than in the old graph, see `lays`
        self.laid = {}  # {a part that was cut out of a row: the old tensor with the same numbers in another shape}
        made = {t for i in old for t in numbers(parts.before[i], "Outputs")}
        self.wanted = {t for i in old for t in numbers(parts.before[i], "Inputs")} - made - {-1}  # what the old operators read from outside

    def cuts(self, op, kind):
        """Whether this is one of the operators that cut a joined result into the old ones."""
        ins, outs = numbers(op, "Inputs"), numbers(op, "Outputs")
        source = self.outer.get(ins[0]) if ins else None
        if source not in self.p.joined:
            return False
        parts, total = self.p.joined[source], shape(self.p.new_tensors[source])
        if kind != "SLICE" or (len(ins), len(outs)) != (3, 1):
            self.p.differ(f"{self.what} reads a joined result with {kind}")
        start, size = (self._whole_numbers(t) for t in ins[1:])
        old = parts.pop((start[-1], size[-1]), None) if start and size and start[:-1] == [0] * (len(total) - 1) and size[:-1] == total[:-1] else None
        if old is None:
            self.p.differ(f"{self.what} cuts a joined result at another place")
        self.read.add(ins[0])
        self.used |= {*ins, *outs}
        laid = next((t for t, of in self.p.laid.items() if of == old), None)
        if laid is None:
            self._made(old, outs[0])
        elif nameless(self.tensors[outs[0]]) == nameless(self.p.new_tensors[laid]):
            self.laid[outs[0]] = old  # it has the shape of the row, and a RESHAPE has to follow
        else:
            self.p.differ(f"{self.what} cuts a part in another shape than it has")
        return True

    def again(self, op, kind):
        """Whether this is a RESHAPE that gives an input the shape of another old tensor with the same numbers, as one mask in two shapes, or gives a laid one its shape back."""
        ins, outs = numbers(op, "Inputs"), numbers(op, "Outputs")
        laid = self.laid.get(ins[0], self.p.laid.get(self.outer.get(ins[0]))) if ins else None
        if kind == "RESHAPE" and (len(ins), len(outs)) == (2, 1) and laid is not None:
            if self._whole_numbers(ins[1]) != shape(self.tensors[outs[0]]):
                self.p.differ(f"{self.what} gives an input another shape than it says")
            self.read.add(ins[0])
            self.used |= {*ins, *outs}
            self._made(laid, outs[0])
            return True
        same = self.p.back.get(self.outer.get(ins[0]) if ins else None)  # the old tensor of this input
        if kind != "RESHAPE" or (len(ins), len(outs)) != (2, 1) or same is None or same < 0:
            return False
        out = self.tensors[outs[0]]
        sizes = "shape", "shapeSignature"
        for old in self.wanted if nameless(out, *sizes) == nameless(self.tensors[ins[0]], *sizes) else ():
            if self.c.tensor(self.p.old_tensors[old]) == self.c.tensor(out) and self.p.origin(old) == self.p.origin(same):
                if self._whole_numbers(ins[1]) != shape(out):
                    self.p.differ(f"{self.what} gives an input another shape than it says")
                self.read.add(ins[0])
                self.used |= {*ins, *outs}
                self.wanted.remove(old)
                self._made(old, outs[0])
                return True
        return False

    def lays(self, op, kind, results):
        """Whether this is an operator behind all old ones that only lays their results in another way: behind each other, or in another shape."""
        ins, outs = numbers(op, "Inputs"), numbers(op, "Outputs")
        if kind not in ("CONCATENATION", "RESHAPE") or len(outs) != 1 or outs[0] not in results or outs[0] in self.value:
            return False
        parts, out = ins if kind == "CONCATENATION" else ins[:1], self.tensors[outs[0]]
        size, sizes = shape(out), [shape(self.tensors[t]) for t in parts]
        if any(t not in self.value or t in self.outer or nameless(self.tensors[t], *SIZES) != nameless(out, *SIZES) for t in parts):
            self.p.differ(f"{self.what} gives back something that the old operators did not make")
        if kind == "RESHAPE":
            if len(ins) != 2 or self._whole_numbers(ins[1]) != size or np.prod(size) != np.prod(sizes[0]):
                self.p.differ(f"{self.what} gives a result another shape than it says")
            self.shaped[outs[0]] = self.value[ins[0]]
        else:
            options = chosen(op, "builtinOptions", "BuiltinOptions")
            last = isinstance(options, tfl.ConcatenationOptions) and options.Axis() in (-1, len(size) - 1) and not options.FusedActivationFunction()
            ends = np.cumsum([0] + [s[-1] for s in sizes]).tolist()
            if not last or any(s[:-1] != size[:-1] for s in sizes) or ends[-1] != size[-1]:
                self.p.differ(f"{self.what} does not put its results behind each other")
            self.rows[outs[0]] = {(at, s[-1]): self.value[t] for at, s, t in zip(ends, sizes, parts)}
        self.used |= {*ins, *outs}
        return True

    def apart(self, old, op, kind):
        """Whether this is the RELU behind an old product as an operator of its own. It takes the result of another product, which is the same but for the RELU."""
        ins, outs = numbers(op, "Inputs"), numbers(op, "Outputs")
        if kind != "RELU" or self.c.old.codes[old.OpcodeIndex()] != "FULLY_CONNECTED" or (len(ins), len(outs)) != (1, 1):
            return False
        plain = self.p.makes.get(self.value.get(ins[0]))
        if plain is None or not self.p.same_but_relu(plain, old):
            self.p.differ(f"{self.what}: the RELU in its body does not stand behind the product of the old graph")
        self.used |= {*ins, *outs}
        self._made(numbers(old, "Outputs")[0], outs[0])
        return True

    def _whole_numbers(self, t):
        return None if t in self.outer else self.p.whole_numbers(self.tensors[t])

    def same(self, old, new):
        c, what = self.c, f"{self.what}: {self.c.old.codes[old.OpcodeIndex()]} in its body"
        if c.operator(c.old, old) != c.operator(c.new, new):
            self.p.differ(what)
        for x, y in zip(c.bodies_of(old), c.bodies_of(new), strict=True):
            c.body(x, y, what)
        a, b = numbers(old, "Inputs"), numbers(new, "Inputs")
        if len(a) != len(b) or not all(self._reads(x, y) for x, y in zip(a, b)):
            self.p.differ(f"{what} reads something else")
        for get in ("Outputs", "Intermediates"):
            a, b = numbers(old, get), numbers(new, get)
            if len(a) != len(b):
                self.p.differ(what)
            for x, y in zip(a, b):
                self._made(x, y)
            self.used |= set(b)

    def _reads(self, old, new):
        if old < 0 or new < 0:
            return old == new
        self.read.add(new)
        self.used.add(new)
        if new not in self.value:
            if (n := self.outer.get(new)) is None:  # a constant of the body
                if not self.p.same_constant(old, self.tensors[new]):
                    return False
            elif n in self.p.results or self.p.values.get(n, old) != old or not self.p.pair(old, n):
                return False
            self.value[new] = old
        return self.value[new] == old

    def _made(self, old, new):
        if new in self.value or new in self.outer or self.c.tensor(self.p.old_tensors[old]) != self.c.tensor(self.tensors[new]):
            self.p.differ(f"{self.what}: {tensor_name(self.tensors, new)} in its body")
        self.value[new] = old

    def finish(self, inner, outer):
        laid = self.rows | self.shaped
        if len(inner) != len(outer) or not outer or len(set(inner)) != len(inner) or any(b not in self.value and b not in laid or b in self.outer for b in inner):
            self.p.differ(f"{self.what} does not fit the results of its body")
        for b, n in zip(inner, outer):
            if b in laid:
                if nameless(self.p.new_tensors[n]) != nameless(self.tensors[b]):
                    self.p.differ(f"{self.what}: its result {tensor_name(self.p.new_tensors, n)}")
                (self.p.joined if b in self.rows else self.p.shaped)[n] = laid[b]
                self.p.results.add(n)
                continue
            if not self.p.pair(self.value[b], n):
                self.p.differ(f"{self.what}: its result {tensor_name(self.p.new_tensors, n)}")
            self.p.values[n] = self.value[b]
        if len(self.used - {-1}) != len(self.tensors):
            self.p.differ(f"{self.what} has a tensor in its body that nothing uses")


def tensor_name(tensors, index):
    return (tensors[index].Name() or b"").decode("utf-8", "replace") or f"tensor {index}"


def shape(tensor):
    return [int(n) for n in np.atleast_1d(tensor.ShapeAsNumpy())] if tensor.ShapeLength() else []


def bits(values):
    return np.asarray(values).view("u1")


def same_rows(olds, new):
    """Whether the bytes of `new` are those of the old places behind each other."""
    if new is None or new.count != sum(p.count for p in olds):
        return False
    at = new.at
    for p in olds:
        for piece in p.pieces():
            if not np.array_equal(np.frombuffer(piece, "u1"), np.frombuffer(new.source.read(at, len(piece)), "u1")):
                return False
            at += len(piece)
    return True

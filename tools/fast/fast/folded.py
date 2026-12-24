"""The proof for operators that an edit adds: they are old ones in another form.

    Join(new, old)     one matrix product in place of several of the same vector; their rows stand behind each other
    Row(new, of)      results behind each other, as one
    Fold(new, old)     a composite whose body holds old operators, in their order

Everything is compared as in check_inplace.py: kind, version and options of every operator, name, type, shape and scales of every tensor,
every number. A CPU without a kernel for the composite computes its body, and so the very same.

A kernel goes by the name, the attributes and the inputs of a composite and never looks into the body. What it makes of them is not shown
here. So a composite passes only when MEANINGS has a check for its name: check(attributes, constants, body) raises Refused where a kernel
would compute something else than the body.
"""
from typing import Callable, NamedTuple

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import gated_delta
from .errors import Refused
from .fields import chosen, content, numbers

MEANINGS = {gated_delta.NAME: gated_delta.check}  # {name of a composite: check(Folded)}
FLOAT, HALF_BYTES = tfl.TensorType.FLOAT32, tfl.TensorType.INT4


class Join(NamedTuple):
    new: int  # the number of the product in the new graph
    old: tuple  # the numbers of the products in the old graph, in the order of their rows


class Fold(NamedTuple):
    new: int  # the number of the composite in the new graph
    old: tuple  # the numbers of the operators in the old graph, in the order of the body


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

    def __init__(self, comparison, old, new, pair, back, where):
        self.c, self.pair, self.back, self.where = comparison, pair, back, where
        (_, self.old_tensors, self.before), (_, self.new_tensors, self.after) = old, new
        self.makes = {t: op for op in self.before for t in numbers(op, "Outputs")}
        self.makes_new = {t: op for op in self.after for t in numbers(op, "Outputs")}
        self.values = {}
        self.joined, self.results = {}, set()  # {result of a Join or a Row: {(first number, count): old tensor}}, and all such results

    def prove(self, proofs):
        for p in proofs:
            (self.join if isinstance(p, Join) else self.row if isinstance(p, Row) else self.fold)(p)
        for t, parts in self.joined.items():
            if parts:
                self.differ(f"nothing cuts the tensor {self.new_tensors[t].Name().decode()} into its old parts")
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
        """Whether a tensor of the new graph holds nothing but 0 and 1: RESHAPE and CAST alone have made it, out of truth values."""
        old = self.back.get(t, -1)
        return old >= 0 and self.origin(old)[1][-1] == tfl.TensorType.BOOL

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
            inside = self.joined.pop(t, None) if t in self.results else {(0, shape(self.new_tensors[t])[-1]): left[0] if left else -1}
            if not inside:
                self.differ(f"{what} holds a joined result that is used already")
            for (start, size), old in sorted(inside.items()):
                if not left or left.pop(0) != old or t not in self.results and not self.pair(old, t):
                    self.differ(f"{what} holds something else")
                parts[at + start, size] = old
            at += shape(self.new_tensors[t])[-1]
            if shape(self.new_tensors[t])[:-1] != whole[:-1] or nameless(self.new_tensors[t], "shape") != nameless(self.new_tensors[out], "shape"):
                self.differ(f"{what}: the sizes or types of its inputs")
        if left or at != whole[-1]:
            self.differ(f"{what} is not complete")
        self.joined[out] = parts
        self.results.add(out)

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
        reader = _Body(self, dict(zip(inner, ins)), tensors, p.old, what)
        left = list(p.old)
        for number, inside in enumerate(operators):
            kind = c.new.codes[inside.OpcodeIndex()]
            if not reader.cuts(inside, kind) and not reader.again(inside, kind):
                if not left:
                    self.differ(f"{what} has in its body the operator {number}, which the old graph does not have there")
                reader.same(self.before[left.pop(0)], inside)
        if left:
            self.differ(f"{what} leaves out the operators {', '.join(map(str, left))}")
        reader.finish(numbers(body, "Outputs"), numbers(op, "Outputs"))
        self._meaning(name, options, ins, [k for k, b in enumerate(inner) if b not in reader.read])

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
        self._made(old, outs[0])
        return True

    def again(self, op, kind):
        """Whether this is a RESHAPE that gives an input the shape of another old tensor with the same numbers, as one mask in two shapes."""
        ins, outs = numbers(op, "Inputs"), numbers(op, "Outputs")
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

    def _whole_numbers(self, t):
        place = self.c.new.inside[self.tensors[t].Buffer()]
        if self.tensors[t].Type() != tfl.TensorType.INT32 or place is None or t in self.outer:
            return None
        return np.frombuffer(b"".join(bytes(p) for p in place.pieces()), "<i4").tolist()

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
                if not self._constant(self.p.old_tensors[old], self.tensors[new]):
                    return False
            elif n in self.p.results or self.p.values.get(n, old) != old or not self.p.pair(old, n):
                return False
            self.value[new] = old
        return self.value[new] == old

    def _constant(self, old, new):
        c, name = self.c, old.Name().decode()
        if not any(p for p in (c.old.inside[old.Buffer()], old.ExternalBuffer())):
            return False
        x, y = c.tensor(old), c.tensor(new)
        if x != y or x[1]:  # scales that are tensors themselves are not followed into a body
            return False
        c.constant(old.Buffer(), new.Buffer(), name)
        c.weight(old.ExternalBuffer(), new.ExternalBuffer(), name)
        return True

    def _made(self, old, new):
        if new in self.value or new in self.outer or self.c.tensor(self.p.old_tensors[old]) != self.c.tensor(self.tensors[new]):
            self.p.differ(f"{self.what}: the tensor {self.tensors[new].Name().decode()} in its body")
        self.value[new] = old

    def finish(self, inner, outer):
        if len(inner) != len(outer) or not outer or any(b not in self.value or b in self.outer for b in inner):
            self.p.differ(f"{self.what} does not fit the results of its body")
        for b, n in zip(inner, outer):
            if not self.p.pair(self.value[b], n):
                self.p.differ(f"{self.what}: its result {self.p.new_tensors[n].Name().decode()}")
            self.p.values[n] = self.value[b]
        if len(self.used - {-1}) != len(self.tensors):
            self.p.differ(f"{self.what} has a tensor in its body that nothing uses")


def shape(tensor):
    return [int(n) for n in np.atleast_1d(tensor.ShapeAsNumpy())] if tensor.ShapeLength() else []


def bits(values):
    return np.asarray(values).view("u1")


def without(kind, *fields):
    """For `content`: some fields of one kind of table do not count."""
    return lambda k, field, value: None if k == kind and field in fields else value


def blank(tensor):
    """What two tensors have in common that differ in their rows only."""
    cut = {"Tensor": ("name", "shape", "shapeSignature", "buffer", "externalBuffer"), "QuantizationParameters": ("scale", "zeroPoint")}
    return content(tensor, lambda kind, field, value: None if field in cut.get(kind, ()) else value)


def nameless(tensor, *more):
    """A tensor without its name and its numbers."""
    return content(tensor, without("Tensor", "name", "buffer", "externalBuffer", "isVariable", *more))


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

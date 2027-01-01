"""Trace a dense share to its matrix. Only row zero is a logical weight."""
from collections import defaultdict, namedtuple
from copy import copy
from math import prod

import numpy as np

from .errors import Refused
from .old_graph import NUMPY, OUTSIDE, TYPES, Model

Path = namedtuple("Path", "moe inside steps")


class Fault(Refused):
    """An invalid gate must not be copied by an edit in place."""

    front = ""


def layer_numbers(operators, outputs):
    """The next cache to see a mixture belongs to the following layer."""
    first = {t: int(k.rsplit("_", 1)[1]) for k, t in outputs.items() if k.startswith("kv_cache_") and k.rsplit("_", 1)[1].isdigit()}
    end = max(first.values(), default=0) + 1
    for op in reversed(operators):
        following = min((first.get(i, end) for i in op.outputs), default=end)
        for i in op.inputs:
            first[i] = min(first.get(i, end), following)
        yield op, following - 1


class Edges:
    """The model reader uses tensors. The comparison reader uses tensor numbers."""

    def __init__(self, makers, graph=None, sub=None):
        self.makers = makers
        if sub is None:
            self.kind = lambda o: o.kind
            self.shape = lambda t: t.shape
            self.dtype = lambda t: t.type
            self.stored = lambda t: t.place is not None
            self.values = lambda t: t.values()
            self.fused = lambda o: o.option(0, "b")
        else:
            self.kind = graph.name
            self.shape = lambda i: tuple(sub.tensors[i].shape)
            self.dtype = lambda i: TYPES.get(sub.tensors[i].type)
            self.stored = lambda i: graph.stored(sub.tensors[i]) is not None
            self.values = lambda i: graph.constant(sub.tensors[i])
            self.fused = lambda o: getattr(o.builtinOptions, "fusedActivationFunction", 0)

    def source(self, t, steps=None):
        """Keep the skipped steps when the writer will replace the whole gate."""
        steps = [] if steps is None else steps
        while t in self.makers and len(steps) < len(self.makers):
            op = self.makers[t]
            kind = self.kind(op)
            if kind in ("RESHAPE", "SQUEEZE", "EXPAND_DIMS") or kind == "CAST" and self.dtype(t) == self.dtype(op.inputs[0]):
                t = op.inputs[0]
            elif kind in ("MUL", "ADD", "SUB", "DIV") and not self.fused(op):
                neutral = 1 if kind in ("MUL", "DIV") else 0
                for i in range(2 if kind in ("MUL", "ADD") else 1):
                    c = op.inputs[1 - i]
                    if (c not in self.makers and self.dtype(c) in NUMPY and prod(self.shape(c)) == 1
                            and self.stored(c) and self.values(c).item() == neutral):
                        t = op.inputs[i]
                        break
                else:
                    break
            else:
                break
            steps.append(op)
        return t

    def maker(self, t, kind):
        op = self.makers.get(self.source(t))
        return op if op is not None and self.kind(op) == kind else None

    def projections(self, source, targets):
        """Stop at the input of moe so a preceding layer cannot supply a router."""
        todo, seen = list(targets), {self.source(source)}
        while todo:
            t = self.source(todo.pop())
            if t in seen or t not in self.makers:
                continue
            seen.add(t)
            op = self.makers[t]
            if self.kind(op) == "FULLY_CONNECTED":
                yield op
            else:
                todo.extend(op.inputs)

    def trace(self, t):
        # Several appended shares may wrap the same sigmoid differently.
        t, steps = self.source(t), []
        while t in self.makers and len(steps) < len(self.makers):
            op = self.makers[t]
            steps.append(op)
            if self.kind(op) == "FULLY_CONNECTED":
                return steps[::-1]
            if self.kind(op) not in ("LOGISTIC", "SLICE"):
                break
            t = self.source(op.inputs[0], steps)
        return []

    def cuts(self, steps):
        """Return the starting rows of the cuts from four scores to one, or None for an unknown layout."""
        rows = []
        for op in steps:
            if self.kind(op) != "SLICE":
                continue
            before, after = self.shape(op.inputs[0]), self.shape(op.outputs[0])
            args = [self.source(t) for t in op.inputs[1:]]
            if len(args) != 2 or any(t in self.makers or self.dtype(t) != "INT32" or self.shape(t) != (len(before),) or not self.stored(t) for t in args):
                return None
            start, size = (tuple(self.values(t)) for t in args)
            if not before or any(start[:-1]) or before[:-1] != after[:-1]:
                return None
            if before[-1] == 4 and after[-1] == 1:
                rows.append(start[-1])
            elif before != after or start[-1]:
                return None
            if any(s != n and not (s == -1 and width - a == n) for s, n, width, a in zip(size, after, before, start)):
                return None
        return rows


def paths(operators, mixtures, name, outputs, graph=None, sub=None, edges=None, *, check_input=True, guard=False, joined=False):
    """Only a single score on the dense contribution can be a padded gate."""
    if not mixtures:
        return {}
    e = edges or Edges({t: op for op in operators for t in op.outputs}, graph, sub)
    addends = defaultdict(list)
    for op in operators:
        if e.kind(op) == "ADD":
            a, b = op.inputs
            addends[e.source(a)].append(b)
            addends[e.source(b)].append(a)

    def factors(moe):
        _, shares, indices = moe.inputs[:3]
        join = e.maker(shares, "CONCATENATION")
        if join and e.maker(indices, "CONCATENATION"):
            for t in join.inputs[1:]:
                yield t, True
        else:
            for other in addends[moe.outputs[0]]:
                if mul := e.maker(other, "MUL"):
                    for t in mul.inputs:
                        yield t, False

    def refuse(what):
        layer = next(i for op, i in layer_numbers(operators, outputs) if op is moe)
        raise Fault(f"{what} for the dense gate in layer {layer} of {name}.")

    found = {}
    for moe in mixtures:
        if len(moe.inputs) < 3 or not len(moe.outputs):
            continue
        x, _, indices = moe.inputs[:3]
        routers = None
        for t, inside in factors(moe):
            # Check the factor as used, before a reshape can hide its channels.
            if e.shape(t)[-1:] != (1,) or not (steps := e.trace(t)):
                continue
            fc = steps[0]
            shape = e.shape(fc.inputs[1])
            if len(shape) != 2 or not joined and shape[0] not in (1, 4) or guard and shape[0] == 1:
                continue
            if routers is None:
                routers = {id(o) for o in e.projections(x, [indices])}
            if id(fc) in routers:
                if joined and shape[0] > 4 and any(e.kind(o) == "SLICE" for o in steps):
                    found[id(fc)] = Path(moe, inside, steps)
                continue
            if shape[0] not in (1, 4):
                continue
            cuts = e.cuts(steps)
            if cuts is None or len(cuts) != int(shape[0] == 4):
                continue
            if cuts:
                if cuts[0]:
                    refuse("Take only the first score of each token")
                w = e.source(fc.inputs[1])
                if sub is not None and (wide := e.maker(w, "DEQUANTIZE")):
                    w = e.source(wide.inputs[0])
                if e.dtype(w) in ("FLOAT16", "FLOAT32") and e.stored(w) and np.any(e.values(w).reshape(4, -1)[1:]):
                    refuse("Use three rows of zeros after the first row")
            if guard:
                continue
            if check_input and e.source(fc.inputs[0]) != e.source(x):
                raise Refused("Use the same input for the dense gate and moe.")
            if sub is None:
                altered = fc.option(1, "b") or any(fc.inputs[2:])
            else:
                altered = getattr(fc.builtinOptions, "weightsFormat", 0) or any(i >= 0 for i in fc.inputs[2:])
            if (altered or e.fused(fc) or shape[1] != e.shape(x)[-1] or e.shape(t) != (*e.shape(x)[:-1], 1)
                    or sum(e.kind(o) == "LOGISTIC" for o in steps) != 1):
                raise Refused("Use the sigmoid of one dense gate score per token without bias.")
            found[id(fc)] = Path(moe, inside, steps)
    return found


def validate(container, section):
    """Look at shape vectors before building any operators or reading custom options."""
    def weights(group):
        key, _, other = group.partition(":")
        return container.weights_of(other.lower() or section.model_type) if key == OUTSIDE else None

    model = Model(container.source, section.begin, weights)
    if not {"custom operator moe", "FULLY_CONNECTED", "SLICE"}.issubset(model.codes):
        return model
    for signature in model.table.tables(7):
        sub = model._subgraphs[signature.number(4, "I")]
        if not any(len(shape := t.numbers(0)) == 2 and shape[0] == 4 for t in sub.tables(0)):
            continue
        try:
            call = model.signature(signature.text(2))
            ops = call.graph.layer_ops
            paths(ops, [o for o in ops if o.kind == "custom operator moe"], call.name, call.outputs, guard=True)
        except Fault:
            raise
        except Refused:
            # An opaque custom operator need not be understood to copy its bytes.
            pass
        finally:
            model._graphs.clear()
    return model


def first_row(matrix):
    if matrix.rows == 1:
        return matrix
    row = copy(matrix)
    row.rows, row.codes = 1, matrix.codes[:1]
    return row


def stand_in(matrix, shape):
    if matrix.shape == shape:
        return matrix
    if matrix.shape != (1, shape[-1]) or shape[0] != 4:
        raise Refused("Use one or four rows for the dense gate.")
    padded = copy(matrix)
    padded.shape = shape
    padded.rows = np.pad(matrix.rows, ((0, 3), (0, 0)))
    return padded

"""Read the choice from the indices of moe, in a writer proof or a stored graph.

A numerical probe can miss a single bad comparison between experts. Check
the two reductions, including their constants and both views of the scores.
"""

import numpy as np

from .errors import Refused
from .forms import rank_limit
from .gate import Edges
from .graph import WEIGHT
from .old_graph import TYPES


def routed(made, moe):
    """The choice before any shared experts are appended."""
    ids = moe.inputs[2]
    if joined := Edges(made).maker(ids, "CONCATENATION"):
        ids = joined.inputs[0]
    inside = moe.attributes["num_active_experts"] - ids.shape[-1]
    return Choice(made, ids, moe.attributes["num_experts"] - inside)


class Choice:
    def __init__(self, made, ids, n, graph=None, sub=None):
        self.made, self.graph, self.sub = made, graph, sub
        self.steps, self.best = set(), None
        steps = []
        ids = Edges(made, graph, sub).source(ids, steps)
        # The rank proof also needs the reshape immediately after the conversion to INT32.
        if self.kind(made.get(ids)) == "CAST" and steps and self.kind(steps[-1]) == "RESHAPE":
            ids = steps[-1].outputs[0]
        top = made.get(ids)
        self.by_rank = self.kind(top) == "RESHAPE" and self.kind(made.get(top.inputs[0])) == "CAST"
        self.ids = ids
        self.n = n
        self.multiplied = self.direct = False
        if self.by_rank:
            self.scores = self.rank(ids)
        else:
            self.scores = top.inputs[0] if self.kind(top) == "TOPK_V2" and len(top.outputs) == 2 and ids == top.outputs[1] else None

        self.uncorrected, self.correction = self.find_correction(self.scores)
        self.masked = self.finite = None
        self.real = self.n
        self.logits = self.uncorrected
        self.padding()
        if self.by_rank:
            self.places(self.real if self.direct else self.n)
            self.check(self.limit, float(self.real - 1), "the last expert number")
        if self.by_rank and self.correction is not None and not self.multiplied:
            raise Refused("Use the rank multiplier 2048 after the router correction.")

    def padding(self):
        edges = Edges(self.made, self.graph, self.sub)
        rank = edges.maker(self.scores, "SELECT_V2")
        if not rank or rank.inputs[0] in self.made:
            return
        mask, scores, low = rank.inputs
        if edges.dtype(mask) != "BOOL" or not edges.stored(mask) or edges.shape(mask) != (1, 1, self.n):
            raise Refused("Use one constant mask for the real experts.")
        values = edges.values(mask).ravel()
        self.real = int(values.sum())
        if (not self.real or self.n % 4 or not 1 <= self.n - self.real <= 3
                or not np.array_equal(values, np.arange(self.n) < self.real) or self.shape(self.ids)[-1] > self.real):
            raise Refused("Choose only among the real experts before the filling rows.")
        # Earlier files ranked the masked probabilities.
        softmax = edges.maker(scores, "SOFTMAX")
        hidden = softmax and edges.maker(softmax.inputs[0], "SELECT_V2")
        if hidden and hidden.inputs[0] == mask:
            self.check(hidden.inputs[2], -np.inf, "the hidden expert logits")
            self.check(low, -1., "the hidden expert ranks")
            self.masked = hidden
            self.logits = hidden.inputs[1]
            return
        self.check(low, -np.inf, "the hidden expert ranks")
        clean = edges.maker(scores, "SELECT_V2")
        finite = clean and edges.maker(clean.inputs[0], "LESS")
        absolute = finite and edges.maker(finite.inputs[0], "ABS")
        if not absolute or absolute.inputs[0] != clean.inputs[1] or self.by_rank and not self.direct:
            raise Refused("Check the finite scores of the padded router.")
        self.check(finite.inputs[1], np.inf, "the finite expert test")
        self.check(clean.inputs[2], -65504., "the fallback expert logits")
        self.masked, self.finite = rank, finite
        self.logits = clean.inputs[1]

    def find_correction(self, scores):
        """Follow the indices back to the scores. The shares use the uncorrected values."""
        edges = Edges(self.made, self.graph, self.sub)
        scores = edges.source(scores)
        add = self.made.get(scores)
        if self.kind(add) == "SELECT_V2" and len(add.inputs) == 3:
            # The grouped decoder can apply the mask after the correction.
            # The routing proof still runs the entire mask and both TOPKs.
            add = self.made.get(edges.source(add.inputs[1]))
        if self.kind(add) == "ADD" and len(add.inputs) == 2:
            for i in (0, 1):
                bias = edges.source(add.inputs[i])
                if bias in self.made or edges.dtype(bias) != "FLOAT32":
                    continue
                shape = edges.shape(add.inputs[i])
                if not shape or shape[-1] != self.n or any(d != 1 for d in shape[:-1]):
                    continue
                # Before packing, the writer has only a name for the weight.
                if edges.stored(bias) or self.sub is None and bias.name.startswith(WEIGHT) and bias.name.endswith(".expert_bias"):
                    return edges.source(add.inputs[1 - i]), bias
        return scores, None

    def kind(self, op):
        if op is not None:
            return self.graph.name(op) if self.graph else op.kind

    def shape(self, i):
        return tuple(self.sub.tensors[i].shape) if self.sub else i.shape

    def check(self, i, expected, what):
        t = self.sub.tensors[i] if self.sub else i
        kind = TYPES[t.type] if self.sub else t.type
        expected = np.asarray(expected)
        correct = "INT32" if expected.dtype.kind == "i" else "FLOAT32"
        if i not in self.made and kind == correct and self.shape(i) == expected.shape:
            if self.sub:
                values = self.graph.constant(t) if self.graph.stored(t) is not None else None
            else:
                values = t.values() if t.place else None
            if values is not None and np.array_equal(values.ravel(), expected.ravel()):
                return
        raise Refused(f"Check {what} in the expert choice.")

    def step(self, i, kind, extra=None, what=None):
        op = self.made.get(i)
        if self.kind(op) != kind or len(op.inputs) != (2 if extra is not None else 1) or len(op.outputs) != 1:
            raise Refused(f"Use {kind} in the rank calculation of the router.")
        self.steps.add(id(op))
        if kind == "SUM" and not (op.builtinOptions.keepDims if self.sub else op.option(0, "?")):
            raise Refused("Keep the dimensions of each sum of the expert ranks.")
        if kind in ("ADD", "MUL", "SUB") and (op.builtinOptions.fusedActivationFunction if self.sub else op.option(0, "b")):
            raise Refused("Use plain arithmetic for the expert ranks.")
        if extra is not None and extra is not True:
            self.check(op.inputs[1], extra, what or kind)
        return op.inputs[0]

    def rank(self, ids):
        n = self.n
        shape = self.shape(ids)
        if shape[:-1] not in ((1,), (1, 1)) or not 1 <= shape[-1] <= n:
            raise Refused("Use expert ranks only for one token with one index per choice.")
        k = shape[-1]
        if why := rank_limit(n, k):
            raise Refused(why)
        best = self.step(ids, "RESHAPE", shape)
        self.best = best
        limited = self.step(best, "CAST")
        if self.kind(self.made.get(limited)) != "MINIMUM":
            raise Refused("The expert ranks need a MINIMUM limit before the conversion to whole numbers.")
        numbers = self.step(limited, "MINIMUM", True)
        self.limit = self.made[limited].inputs[1]
        values = self.step(numbers, "SUM", [1])
        rows = self.shape(values)[1]
        if rows not in (n, n + 4):
            raise Refused("Compare only the routed scores and optional gate group.")
        i = np.arange(rows, dtype="f4").reshape(1, rows, 1, 1)
        active = self.step(values, "MUL", i, "the expert numbers")
        x = self.step(active, "MAXIMUM", [0.])
        x = self.step(self.step(x, "ADD", [1.]), "MUL", [-1.])
        self.offset = self.step(x, "ABS")
        delta = self.step(self.offset, "ADD", True)
        self.moves = self.step(delta, "SUM", [3])
        x = self.step(self.moves, "MUL", True)
        self.signed = self.step(self.step(x, "MAXIMUM", [0.]), "SIGN")
        d = self.step(self.signed, "MUL", True)
        row = self.step(d, "SUB", True)
        column = self.made[d].inputs[1]
        if self.kind(self.made.get(row)) == "CAST":
            self.direct = True
            greater, less = self.step(row, "CAST"), self.step(column, "CAST")
            row = self.step(greater, "GREATER", True)
            column = self.made[greater].inputs[1]
            if self.step(less, "LESS", True) != row or self.made[less].inputs[1] != column:
                raise Refused("Compare the same pairs of expert scores both ways.")
        scores = self.step(row, "RESHAPE", [1, 1, 1, rows])
        other = self.step(column, "RESHAPE", [1, rows, 1, 1])
        if scores != other or self.shape(scores) not in ((1, rows), (1, 1, rows)):
            raise Refused("Compare two views of the same expert scores.")
        source = Edges(self.made, self.graph, self.sub).source(scores)
        if self.kind(self.made.get(source)) == "MUL":
            scores = self.step(source, "MUL", 2048., "the rank multiplier")
            self.multiplied = True
        return scores

    def places(self, n):
        rows = self.shape(self.moves)[1]
        k = self.shape(self.ids)[-1]
        i = np.arange(rows).reshape(1, rows, 1, 1)
        j = i.reshape(1, 1, 1, rows)
        offsets = np.where(i < n, i - np.arange(k), n).astype("f4")
        self.check(self.made[self.offset].inputs[1], offsets, "the offsets of the expert places")
        sides = np.where((i < n) & (j < n), np.sign(j - i), 0).astype("f4")
        for value in (self.moves, self.signed):
            self.check(self.made[value].inputs[1], sides, "the signs of the expert comparisons")

    def gate(self, product, operators):
        """Only row n supplies the sigmoid. No padding row may enter either branch."""
        if self.scores is None:
            raise Refused("Give moe the numbers in the same order as the chosen scores.")
        full = product.outputs[0]
        n, t = self.n, self.shape(full)[1]
        cuts = [o for o in operators if self.kind(o) == "SLICE" and o.inputs[0] == full]
        gates = [o for o in cuts if self.shape(o.outputs[0]) == (1, t, 1)]
        if len(gates) != 1:
            raise Refused("Take one gate score from the joined router.")
        gate = gates[0]
        self.check(gate.inputs[1], [0, 0, n], "the row of the dense gate")
        self.check(gate.inputs[2], [1, t, 1], "the size of the dense gate")
        at = self.logits
        edges = Edges(self.made, self.graph, self.sub)
        while self.kind(op := self.made.get(at)) in ("LOGISTIC", "SOFTMAX"):
            at = edges.source(op.inputs[0])
        if self.by_rank and at == full:
            return gate
        if self.kind(op) == "SLICE" and op.inputs[0] == full and not self.by_rank:
            self.check(op.inputs[1], [0, 0, 0], "the first routed row")
            self.check(op.inputs[2], [1, t, n], "the number of routed rows")
        elif self.kind(op) == "GATHER" and op.inputs[0] == full and self.by_rank:
            self.check(op.inputs[1], np.arange(n), "the routed rows")
        else:
            raise Refused("Leave the gate and filling rows out of the expert choice.")
        return gate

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
        self.multiplied = False
        if self.by_rank:
            self.scores = self.rank(ids)
        else:
            self.scores = top.inputs[0] if self.kind(top) == "TOPK_V2" and len(top.outputs) == 2 and ids == top.outputs[1] else None

        self.uncorrected, self.correction = self.find_correction(self.scores)
        if self.by_rank and self.correction is not None and not self.multiplied:
            raise Refused("Use the rank multiplier 2048 after the router correction.")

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
        numbers = self.step(limited, "MINIMUM", float(n - 1), "the last expert number")
        values = self.step(numbers, "SUM", [1])
        rows = self.shape(values)[1]
        if rows not in (n, n + 4):
            raise Refused("Compare only the routed scores and optional gate group.")
        i = np.arange(rows, dtype="f4").reshape(1, rows, 1, 1)
        active = self.step(values, "MUL", i, "the expert numbers")
        x = self.step(active, "MAXIMUM", [0.])
        x = self.step(self.step(x, "ADD", [1.]), "MUL", [-1.])
        offsets = np.full((1, rows, 1, k), n, "f4")
        offsets[:, :n] = i[:, :n] - np.arange(k)
        delta = self.step(self.step(x, "ABS"), "ADD", offsets, "the offsets of the expert places")
        x = self.step(delta, "SUM", [3])
        sides = np.zeros((rows, rows), "f4")
        upper = np.triu(np.ones((n, n), "f4"), 1)
        sides[:n, :n] = upper - upper.T
        sides = sides.reshape(1, rows, 1, rows)
        x = self.step(x, "MUL", sides, "the signs of the expert comparisons")
        x = self.step(self.step(x, "MAXIMUM", [0.]), "SIGN")
        d = self.step(x, "MUL", sides, "the signs of the expert comparisons")
        row = self.step(d, "SUB", True)
        scores = self.step(row, "RESHAPE", [1, 1, 1, rows])
        other = self.step(self.made[d].inputs[1], "RESHAPE", [1, rows, 1, 1])
        if scores != other or self.shape(scores) not in ((1, rows), (1, 1, rows)):
            raise Refused("Compare two views of the same expert scores.")
        source = Edges(self.made, self.graph, self.sub).source(scores)
        if self.kind(self.made.get(source)) == "MUL":
            scores = self.step(source, "MUL", 2048., "the rank multiplier")
            self.multiplied = True
        return scores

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
        at = self.uncorrected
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

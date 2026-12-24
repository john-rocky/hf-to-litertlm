"""Reads as little of a graph as a question needs, so that a file behind an https address can be judged by a few of its pieces.

    Skim(model)            `model` is an old_graph.Model
    .signatures            {name: Call}, a graph with the names of its inputs and outputs
    .multiplications(call) how much a graph computes in its matrix products
"""
import re
from functools import cached_property

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .old_graph import OPERATORS

COMPOSITE = "STABLEHLO_COMPOSITE"
EFFECTS = {  # operators that do more than to compute their outputs, or that may
    "ASSIGN_VARIABLE", "CALL", "CALL_ONCE", "CUSTOM", "DELEGATE", "HASHTABLE", "HASHTABLE_FIND", "HASHTABLE_IMPORT", "HASHTABLE_SIZE",
    "IF", "MULTINOMIAL", "RANDOM_STANDARD_NORMAL", "RANDOM_UNIFORM", "READ_VARIABLE", "STABLEHLO_CASE", "STABLEHLO_CUSTOM_CALL",
    "STABLEHLO_RNG_BIT_GENERATOR", "STABLEHLO_WHILE", "VAR_HANDLE", "WHILE",
}  # fmt: skip
NAMES = set(OPERATORS.values())
MOE = "custom operator moe"  # the mixture of experts of the runtime itself: one output, and nothing is kept from call to call
SPARSE = {"odml.sparse_sdpa_transposed"}  # attention to a part of the cache; how large that is shows only when it runs


class Operator:
    def __init__(self, skim, table):
        self.skim, self.table = skim, table

    @cached_property
    def code(self):
        """The kind of the format: CUSTOM for an operator of somebody's own, None for one that this tool has never heard of."""
        name = self.skim.model.codes[self.table.number(0, "I")]
        return "CUSTOM" if name.startswith("custom operator ") and name != MOE else name if name in NAMES or name == MOE else None

    @cached_property
    def name(self):
        """The same for a reader: a composite has the name of what it stands for."""
        return self.table.table(12).text(0) if self.code == COMPOSITE else self.skim.model.codes[self.table.number(0, "I")]

    @cached_property
    def inputs(self):
        return self.table.numbers(1).tolist()

    @cached_property
    def outputs(self):
        return self.table.numbers(2).tolist()

    @cached_property
    def body(self):
        return self.table.table(12).number(1, "i") if self.code == COMPOSITE else None

    @cached_property
    def has_effect(self):
        """Whether it may do more than compute its outputs, by itself or in its body."""
        if self.code is None or self.code in EFFECTS or not self.outputs or self.table.numbers(7, "u1").any():
            return True
        return self.body is not None and self.skim.graph(self.body).has_effect


class Graph:
    def __init__(self, skim, index):
        self.skim, self.index, self.table = skim, index, skim.model._subgraphs[index]

    @cached_property
    def outputs(self):
        return self.table.numbers(2).tolist()

    @property
    def count(self):
        return self.table.vector(3)[1]

    @cached_property
    def operators(self):
        return [Operator(self.skim, t) for t in self.table.tables(3)]

    @cached_property
    def has_effect(self):
        return any(o.has_effect for o in self.operators)

    @cached_property
    def _tensors(self):
        return self.table.tables(0)

    def shape(self, tensor):
        return self._tensors[tensor].numbers(0).tolist()

    def is_variable(self, tensor):
        return tensor >= 0 and bool(self._tensors[tensor].number(5, "?"))

    def kind(self, tensor):
        return self._tensors[tensor].number(1, "b")

    def few_floats(self, tensor):
        """The numbers of a constant of at most four 32-bit floats, else nothing."""
        if tensor < 0 or self.kind(tensor) != tfl.TensorType.FLOAT32 or np.prod(self.shape(tensor), dtype=np.int64) > 4:
            return []
        table = self.skim.buffers[self._tensors[tensor].number(2, "I")]
        if (at := table.number(1, "Q")) > 1:  # in graphs of more than two gigabytes the numbers lie behind the tables
            return np.frombuffer(table.source.read(table.base + at, table.number(2, "Q")), "<f4")
        return table.numbers(0, "u1").view("<f4")


class Call:
    """A graph that can be called by a name."""

    def __init__(self, skim, table):
        self.name, self.graph = table.text(2), skim.graph(table.number(4, "I"))
        self.inputs, self.outputs = ([(p.text(0), p.number(1, "I")) for p in table.tables(field)] for field in (0, 1))

    @cached_property
    def tokens(self):
        """How many tokens it takes at once: the number of its positions."""
        return next((int(np.prod(self.graph.shape(t))) for name, t in self.inputs if name in ("input_pos", "positions")), 0)


class Skim:
    def __init__(self, model):
        self.model, self._graphs = model, {}
        self.signatures = {c.name: c for c in (Call(self, t) for t in model.table.tables(7))}

    @cached_property
    def buffers(self):
        return self.model.table.tables(4)

    def graph(self, index):
        if index not in self._graphs:
            self._graphs[index] = Graph(self, index)
        return self._graphs[index]

    def multiplications(self, graph, some=None):
        """(number of multiplications in the matrix products of a graph, or of some of its operators; {names of operators that it can not count})."""
        total, unknown = 0, set()
        for i, op in enumerate(graph.operators):
            if some is not None and i not in some:
                continue
            if op.name in SPARSE:
                unknown.add(op.name)
            elif op.body is not None:
                body = self.graph(op.body)
                if not hasattr(body, "counted"):
                    body.counted = self.multiplications(body)
                total += body.counted[0]
                unknown |= body.counted[1]
            elif op.code in ("FULLY_CONNECTED", "BATCH_MATMUL", "CONV_2D", "DEPTHWISE_CONV_2D"):
                total += int(np.prod(graph.shape(op.outputs[0]), dtype=np.int64)) * self._inner(graph, op)
            elif op.code == MOE and len(op.inputs) == 10:
                total += self._experts(graph, op)
            elif op.code in (None, "CUSTOM", MOE):
                unknown.add(re.sub("^custom operator ", "", op.name))
        return total, unknown

    @staticmethod
    def _experts(graph, op):
        """Each token goes through some of the experts: three matrices of the size [outputs, experts, 1, inputs], each with its scales behind it."""
        tokens, chosen = graph.shape(op.inputs[0])[:-1], graph.shape(op.inputs[2])[-1]
        one = sum(int(np.prod(s)) // s[1] for s in (graph.shape(op.inputs[i]) for i in (3, 5, 7)))
        return int(np.prod(tokens)) * chosen * one

    def _inner(self, graph, op):
        """How many products are added up for one number of the result."""
        if op.code == "BATCH_MATMUL":
            options = op.table.table(4)
            return graph.shape(op.inputs[0])[-2 if options is not None and options.number(0, "?") else -1]
        weights = graph.shape(op.inputs[1])
        return weights[-1] if op.code == "FULLY_CONNECTED" else int(np.prod(weights[1:] if op.code == "CONV_2D" else weights[1:3]))


assert tfl.BuiltinOperator.STABLEHLO_COMPOSITE == 206  # the format counts its operators; a schema that counts otherwise would be read wrongly

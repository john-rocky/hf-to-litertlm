"""Where a value of a graph comes from and where it goes, with the bodies of all composites opened.

Values are numbered. An operator inside the body of a composite is a step like any other, so a graph reads the same whether its
converter used composites or not.
"""
from collections import defaultdict, deque

import numpy as np

from .old_graph import constant

ROOTS = {"RSQRT", "SQRT", "POW"}


class Step:
    def __init__(self, index, operator, inputs, outputs):
        self.index, self.kind, self.operator = index, operator.kind, operator
        self.inputs, self.outputs = inputs, outputs


class Flow:
    def __init__(self, signature, products=False):
        self.products = products
        self.steps, self.tensors = [], []
        self.readers, self.maker, self.fixed = defaultdict(list), {}, set()
        graph = signature.graph
        self.counted = getattr(graph, "counted", {})
        scope = {id(t): self._new(t) for t in graph.inputs}
        self._add(graph, scope)
        self.inputs = {name: scope[id(t)] for name, t in signature.inputs.items()}
        self.outputs = {scope[id(t)]: name for name, t in signature.outputs.items()}

    def _new(self, tensor):
        self.tensors.append(tensor)
        return len(self.tensors) - 1

    def _add(self, graph, scope):
        def known(tensor):
            if tensor is None:
                return None
            if id(tensor) not in scope:
                scope[id(tensor)] = self._new(tensor)
                if constant(graph, tensor):
                    self.fixed.add(scope[id(tensor)])
            return scope[id(tensor)]

        for o in getattr(graph, "layer_ops", graph.operators):
            inputs = [known(t) for t in o.inputs]
            # For role discovery, the router and the experts read the same norm.
            if self.products and o.kind == "CAST" and {o.inputs[0].type, o.outputs[0].type} == {"FLOAT16", "FLOAT32"}:
                scope[id(o.outputs[0])] = inputs[0]
                continue
            if o.body is None:
                step = Step(len(self.steps), o, inputs, [known(t) for t in o.outputs])
                self.steps.append(step)
                for x in set(inputs) - {None}:
                    self.readers[x].append(step)
                for x in step.outputs:
                    self.maker[x] = step
                continue
            body = graph.model.graph(o.body)
            inner = {id(t): x for t, x in zip(body.inputs, inputs)}
            self._add(body, inner)
            for t, inside in zip(o.outputs, body.outputs):
                scope[id(t)] = inner[id(inside)]

    # Constants

    def size(self, x):
        return int(np.prod(self.tensors[x].shape, dtype=np.int64))

    def values(self, x):
        return self.tensors[x].values()

    def number(self, x):
        """The value of a floating point constant with one element, else None."""
        if x in self.fixed and self.size(x) == 1 and self.tensors[x].type in ("FLOAT32", "FLOAT16"):
            return float(self.values(x).reshape(-1)[0])
        return None

    def multiplier(self, x):
        """A private FLOAT32 result used only by one plain multiplication by a constant."""
        if x in self.outputs or x in self.inputs.values() or len(self.readers[x]) != 1:
            return None
        step, source = self.readers[x][0], self.tensors[x]
        if (step.kind != "MUL" or step.operator.option(0, "b") or len(step.inputs) != 2 or step.inputs[0] != x or step.inputs[1] not in self.fixed
                or len(step.outputs) != 1 or self.tensors[step.inputs[1]].type != "FLOAT32" or self.maker[x].index >= step.index):
            return None
        result = self.tensors[step.outputs[0]]
        if self.maker[step.outputs[0]] is not step or any(t.table.number(5, "?") for t in (source, result, self.tensors[step.inputs[1]])):
            return None
        if source.type == result.type == "FLOAT32" and source.shape == result.shape and not source.place and not result.place:
            return self.number(step.inputs[1])

    def logit_cap(self):
        """Recognize the two scalar factors around a tanh at the output projection."""
        def factor(x):
            step = self.maker.get(x)
            if step and step.kind == "MUL":
                value = self.multiplier(step.inputs[0])
                if value is not None and 0 < value < np.inf:
                    return step.inputs[0], value
            return x, 1.

        output = next((i for i, name in self.outputs.items() if name == "logits"), None)
        x, cap = factor(output)
        step = self.maker.get(x)
        if step and step.kind == "TANH":
            y, scale = factor(step.inputs[0])
            head = self.maker.get(y)
            if head and head.kind == "FULLY_CONNECTED":
                return step.index, cap, scale

    def in_norms(self, steps):
        """The indices of those of `steps` that take the mean of squares: from x * x up to the root. They hold numbers such as 1 / width."""
        roots = {s.index for s in self.steps if s.kind in ROOTS}
        squares = [s for s in steps if s.kind == "SQUARE" or s.kind == "MUL" and s.inputs[0] == s.inputs[1]]
        return {s.index for s in squares} | {s.index for s in self.forward([x for s in squares for x in s.outputs], roots)[0]}

    def numbers_of(self, steps, kinds):
        """(step, number) for every step of these kinds that has a constant of one element."""
        found = []
        for s in steps:
            if s.kind in kinds:
                found += [(s, n) for x in s.inputs if (n := self.number(x)) is not None]
        return found

    # Walks. Both give the steps in the order of their distance, and leave out what lies behind a step of `stop`.

    def forward(self, values, stop=()):
        """(steps on the way, steps of `stop` that were met, values met)"""
        steps, met, seen, line = {}, {}, set(values), deque(values)
        while line:
            for s in self.readers[line.popleft()]:
                if s.index in stop:
                    met[s.index] = s
                elif s.index not in steps:
                    steps[s.index] = s
                    new = [x for x in s.outputs if x not in seen]
                    seen.update(new)
                    line.extend(new)
        return list(steps.values()), list(met.values()), seen

    def backward(self, values, stop=()):
        """The same against the direction of the graph."""
        steps, met, seen, line = {}, {}, set(values), deque(values)
        while line:
            s = self.maker.get(line.popleft())
            if s is None:
                continue
            if s.index in stop:
                met[s.index] = s
            elif s.index not in steps:
                steps[s.index] = s
                new = [x for x in s.inputs if x is not None and x not in seen]
                seen.update(new)
                line.extend(new)
        return list(steps.values()), list(met.values()), seen

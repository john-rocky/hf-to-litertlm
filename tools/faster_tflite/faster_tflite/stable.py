"""Algebraic replacements for intermediates that need excess exponent range."""

from collections import Counter
from math import prod

import numpy as np

from .model import OP, TYPE, append_buffer, append_tensor, fixed, items, operation, payload_size, schema, shape
from .norm import Matcher, _axes, _constant, _kind, _plain


def half_constants(model, graph, producers):
    """Map decoded float32 constants to their dense float16 storage."""
    stored = {}
    for i, op in producers.items():
        if (_kind(model, op) != OP.DEQUANTIZE or len(op.inputs) != 1 or len(op.outputs) != 1
                or len(items(op.intermediates)) or any(items(op.mutatingVariableInputs))):
            continue
        j = int(op.inputs[0])
        if j < 0 or j in producers or j in items(graph.inputs) or i in items(graph.inputs):
            continue
        raw, decoded = graph.tensors[j], graph.tensors[i]
        if (raw.type == TYPE.FLOAT16 and decoded.type == TYPE.FLOAT32 and shape(raw) == shape(decoded)
                and all(fixed(t) and not t.isVariable and t.sparsity is None
                        and not (t.quantization and (len(items(t.quantization.scale)) or t.quantization.detailsType))
                        for t in (raw, decoded))
                and payload_size(model.buffers[raw.buffer].data) == 2 * prod(shape(raw))):
            stored[i] = j
    return stored


def stabilize(model, graphs, report=print):
    counts = Counter()
    for number in sorted(graphs):
        graph = model.subgraphs[number]
        match = Matcher(model, graph)
        halves = half_constants(model, graph, match.producer)
        nodes = []
        remove = set()
        zero = None

        def plain(op):
            return (_plain(op) and len(items(op.outputs)) == 1 and
                    all(i >= 0 and graph.tensors[i].type == TYPE.FLOAT32 and
                        not graph.tensors[i].isVariable and
                        not (graph.tensors[i].quantization and len(items(graph.tensors[i].quantization.scale)))
                        for i in [*op.inputs, *op.outputs]))

        def parent(i, kind, user):
            op = match.producer.get(i)
            if _kind(model, op) == kind and plain(op) and match.only_user(op) is user:
                return op

        def one(i):
            if any(d != 1 for d in shape(graph.tensors[i])):
                return False
            value = (_constant(model, graph, halves[i], TYPE.FLOAT16, "<f2") if i in halves else
                     _constant(model, graph, i, TYPE.FLOAT32, "<f4"))
            return value is not None and value.item() == 1

        def temp(i, tag):
            t = graph.tensors[i]
            j = append_tensor(graph, f"stable/{i}/{tag}", t.type, shape(t))
            graph.tensors[j].shapeSignature = t.shapeSignature
            return j

        for op in graph.operators:
            nodes.append(op)
            kind = _kind(model, op)
            if kind not in (OP.LOG, OP.DIV, OP.SQRT) or not plain(op):
                continue
            y = op.outputs[0]
            if kind == OP.SQRT:
                square = parent(op.inputs[0], OP.SQUARE, op) or parent(op.inputs[0], OP.MUL, op)
                if square and len(set(square.inputs)) == 1:
                    remove.add(id(square))
                    nodes[-1] = operation(model, OP.ABS, [square.inputs[0]], [y])
                    counts["sqrt(square)"] += 1
                continue
            if kind == OP.DIV:
                # A direct last-axis softmax. The sum must keep its axis,
                # and neither the sum nor the raw exponentials may escape.
                numerator, denom = op.inputs
                exp = match.producer.get(numerator)
                total = match.producer.get(denom)
                rank = len(shape(graph.tensors[numerator]))
                if (_kind(model, exp) == OP.EXP and plain(exp) and
                        _kind(model, total) == OP.SUM and _plain(total) and
                        total.inputs[0] == numerator and match.only_user(total) is op and
                        match.users[numerator] == [total, op] and
                        getattr(total.builtinOptions, "keepDims", False) and rank and
                        _axes(model, graph, total) in ((rank - 1,), (-1,))):
                    remove.update((id(exp), id(total)))
                    nodes[-1] = operation(model, OP.SOFTMAX, list(exp.inputs), [y], schema.SoftmaxOptionsT(beta=1.))
                    counts["softmax"] += 1
                    continue
            add = parent(op.inputs[-1], OP.ADD, op)
            if not add or not any(map(one, add.inputs)):
                continue
            exp = parent(add.inputs[int(one(add.inputs[0]))], OP.EXP, add)
            if not exp:
                continue
            x = exp.inputs[0]
            if shape(graph.tensors[x]) != shape(graph.tensors[y]):
                continue  # A broadcast added dimensions.
            neg = match.producer.get(x)
            if kind == OP.DIV:
                if not one(op.inputs[0]) or _kind(model, neg) != OP.NEG or not plain(neg):
                    continue
                if match.only_user(neg) is exp:
                    remove.add(id(neg))
                remove.update((id(add), id(exp)))
                nodes[-1] = operation(model, OP.LOGISTIC, [neg.inputs[0]], [y])
                counts["sigmoid"] += 1
                continue
            if (_kind(model, neg) == OP.NEG and
                    _kind(model, match.producer.get(neg.inputs[0])) == OP.ABS):
                continue  # Already stable.
            if zero is None:
                zero = append_tensor(graph, "stable/zero", TYPE.FLOAT32, (), append_buffer(model, np.float32(0)))
            absolute, negative = temp(x, "abs"), temp(x, "negative")
            positive, tail = temp(y, "positive"), temp(y, "tail")
            remove.update((id(add), id(exp)))
            nodes[-1:] = [
                operation(model, OP.ABS, [x], [absolute]),
                operation(model, OP.NEG, [absolute], [negative]),
                operation(model, OP.EXP, [negative], list(exp.outputs)),
                operation(model, OP.ADD, list(add.inputs), list(add.outputs), schema.AddOptionsT()),
                operation(model, OP.LOG, list(op.inputs), [tail]),
                operation(model, OP.MAXIMUM, [x, zero], [positive]),
                operation(model, OP.ADD, [positive, tail], [y], schema.AddOptionsT()),
            ]
            counts["softplus"] += 1
        graph.operators = [op for op in nodes if id(op) not in remove]
    if counts:
        report("Stabilized " + ", ".join(f"{n} {label}" for label, n in counts.items()) + ".")
    return sum(counts.values())

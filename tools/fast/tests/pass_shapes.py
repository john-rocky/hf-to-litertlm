"""Fingerprint operator order, data flow, shapes and options, including the CPU bodies."""
import hashlib
import json

from fast.container import Source
from fast.old_graph import Model


def descriptions(source):
    model = Model(Source(source))
    bodies = {}

    def describe(graph):
        made = {t: ("input", i) for i, t in enumerate(graph.inputs)}
        for j, op in enumerate(graph.operators):
            inputs = []
            for t in op.inputs:
                if t is None:
                    inputs.append(None)
                    continue
                value = made.get(t)
                if value is None and (t.type == "INT32" and t.shape[0] <= 1024 or not t.shape):
                    value = t.values().tolist()
                inputs.append((t.shape, value))
            options = []
            if op.options:
                for i, field in enumerate(op.options.fields):
                    if not field:
                        continue
                    kind = "b" if op.kind in ("FULLY_CONNECTED", "BATCH_MATMUL", "MEAN", "SUM", "MUL", "ADD", "SUB") else "i"
                    options.append((i, op.option(i, kind)))
            if op.body is not None and op.body not in bodies:
                bodies[op.body] = digest(describe(model.graph(op.body)))
            yield op.kind, inputs, [t.shape for t in op.outputs], options, op.attributes, bodies.get(op.body)
            made.update({t: (j, i) for i, t in enumerate(op.outputs)})
        yield [made[t] for t in graph.outputs]

    for name in model.signature_names:
        call = model.signature(name)
        yield name, list(describe(call.graph))


def digest(lines):
    h = hashlib.sha256()
    for line in lines:
        h.update(json.dumps(line, sort_keys=True).encode())
    return h.hexdigest()

"""Count packed Qwen encoder headers without allocating the matrix payloads."""
from math import prod
from unittest.mock import patch

import numpy as np

from fast import picture_graph, qwen_eye, qwen_graph
from fast.container import Source
from fast.old_graph import BITS, Model


def header(c, writer=qwen_graph, first=qwen_eye.PATCH):
    rng = np.random.default_rng(42)
    # Distinct gains, biases and scales let the binder share only matching rows.
    weights = {key: rng.standard_normal(shape, dtype="f4") for key, shape in c.shapes() if len(shape) == 1}
    weights[first] = np.zeros(dict(c.shapes())[first], "f4")

    def scales(matrix, start, count):
        if matrix.steps is None:
            matrix.steps = rng.uniform(.001, .01, matrix.shape[0]).astype("<f4")
        return matrix.steps[start:start + count].tobytes()

    with patch.object(picture_graph.Projection, "scales", scales):
        packed = writer.encoder(c, weights)
    return Model(Source(packed.graph_header))


def walk(model):
    """Keep ports, count results through their last read and charge widened matrices separately."""
    stored = {}
    expanded = peak = largest = scores = ports = 0

    def size(t):
        return prod(t.shape)*BITS[t.type]//8

    for name in model.signature_names:
        g = model.signature(name).graph
        for t in g.tensors:
            if t.place:
                address, length, _ = t.place
                stored[address] = length
                if t.type == "INT8":
                    for field, width in ((2, 4), (3, 8)):
                        at, count = t.quantization.vector(field)
                        stored[at] = width*count
                if t.type in ("INT8", "FLOAT16"):
                    expanded += 4*prod(t.shape)
        fixed = set(g.inputs + g.outputs)
        ports += sum(map(size, fixed))
        largest = max(largest, *map(size, fixed))
        last = {t: op for op in g.operators for t in op.inputs}
        active = {}
        high = 0
        for op in g.operators:
            if op.kind == "DEQUANTIZE":
                continue
            for t in op.outputs:
                if t not in fixed:
                    active[t] = size(t)
                    largest = max(largest, active[t])
                if op.kind == "SOFTMAX":
                    scores = max(scores, size(t))
            high = max(high, sum(active.values()))
            for t in op.inputs:
                if last[t] is op:
                    active.pop(t, None)
        assert not active
        peak += high
    return dict(largest_bytes=largest, attention_bytes=scores, live_bytes=ports+peak,
                port_bytes=ports, stored_bytes=sum(stored.values()), expanded_bytes=expanded)


def page(**changes):
    from dataclasses import replace
    return replace(qwen_eye.Vision(768, 3072, 12, 12, 16, 48, 1.e4, 1024, (.5,)*3, (.5,)*3, 5, 1564, 8), **changes)

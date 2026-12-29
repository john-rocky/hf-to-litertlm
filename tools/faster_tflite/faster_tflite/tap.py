"""Find the first divergent float operators on the host CPU."""

import math

import numpy as np

from .model import items, name, op_name
from .runtime import FLOAT_TYPES
from .segments import invocations


def _outputs(source, sig, inputs, mode, answers):
    graph = source.model.subgraphs[sig.graph]
    live = {i for op in graph.operators for i in items(op.outputs)
            if i >= 0 and graph.tensors[i].type in FLOAT_TYPES}
    live.update(sig.outputs.values())
    for _, runner, indices, available in invocations(source, sig, [(None, inputs)], live, tap=mode):
        for label, i in sig.outputs.items():
            if available is None or i in available:
                answers[label] = runner.tensor(i)
        for pos, op in enumerate(graph.operators):
            for i in items(op.outputs):
                if i in indices and graph.tensors[i].type in FLOAT_TYPES:
                    yield int(i), pos, op, runner
        del runner


def _range(value):
    if not value.size:
        return "empty"
    if value.size == 1:
        return f"{value.item():.7g}"
    return f"[{value.min():.7g}, {value.max():.7g}]"


def _db(a, b):
    # Limit scratch space even for a very large convolution result.
    signal = error = 0.
    a, b = a.reshape(-1), b.reshape(-1)
    for begin in range(0, a.size, 1 << 19):
        x = a[begin:begin + (1 << 19)].astype(np.float64)
        delta = x - b[begin:begin + (1 << 19)]
        signal += float(np.sum(x*x))
        error += float(np.sum(delta*delta))
    if not math.isfinite(error):
        return -math.inf
    return (10 * math.log10(signal/error) if signal else -math.inf) if error else math.inf


def compare(base, left, expected, candidate, right, actual, label):
    """Stream both graphs in execution order. Added operators need no
    counterpart to be checked for nonfinite outputs."""
    truth, answers = {}, {}
    graph = candidate.model.subgraphs[right.graph]
    ref = _outputs(base, left, expected, "float", truth)
    fast = _outputs(candidate, right, actual, "half", answers)
    positions = {i: pos for pos, op in enumerate(base.model.subgraphs[left.graph].operators)
                 for i in items(op.outputs)}
    current = next(ref, None)
    bad = low = checked = unmatched = 0
    for i, pos, op, runner in fast:
        value = runner.tensor_view(i)
        finite = np.isfinite(value).all()
        db = None
        if i in positions:
            while current and current[1] < positions[i]:
                del current
                current = next(ref, None)
            if current and current[1] == positions[i] and i in current[2].outputs:
                a = current[3].tensor_view(i)
                if a.shape == value.shape:
                    db = _db(a, value) if finite else -math.inf
                del a
        if db is None:
            unmatched += 1
        else:
            checked += 1
        if not finite or db is not None and db < 25:
            bad += int(not finite)
            low += int(finite)
            if (low if finite else bad) <= 5:
                inputs = []
                for j in items(op.inputs):
                    if j >= 0:
                        inputs.append(f"{j} {name(graph.tensors[j].name)}={_range(runner.tensor_view(j))}")
                why = f"{db:.2f} dB" if finite else "nonfinite"
                print(f"{label} op {pos} {op_name(candidate.model, op)} tensor {i} "
                      f"{name(graph.tensors[i].name)} {why}, inputs " + ", ".join(inputs))
        del value, runner
    del current
    for _ in ref:
        pass
    print(f"{label} tapped {checked + unmatched} float outputs, {bad} nonfinite, "
          f"{low} finite below 25 dB, {unmatched} without a matching reference.")
    return truth, answers

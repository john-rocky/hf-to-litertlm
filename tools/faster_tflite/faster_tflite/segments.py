"""Bound the memory used to read activations of large, static dataflow graphs."""

from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import math

from ai_edge_litert import schema_py_generated as S

from .model import OP, code, fixed, items, mark_cpu16, payload_size, shape, small_weights, write_verified
from .runtime import CpuRunner, NUMPY_TYPES
from .transforms import subgraph_references

BLOCK_BYTES = 1536 << 20


def _blocks(model, graph, limit=BLOCK_BYTES):
    start = size = 0
    for pos, op in enumerate(graph.operators):
        cost = 0
        for i in items(op.outputs):
            t = graph.tensors[i]
            if t.type not in NUMPY_TYPES or not fixed(t):
                return []
            cost += math.prod(shape(t)) * NUMPY_TYPES[t.type].itemsize
        # XNNPACK can fold a constant DEQUANTIZE into its consumer. Leaving
        # it dangling at a block boundary fails delegate setup on LiteRT 2.5.
        if (size and size + cost > limit and
                code(model.operatorCodes[graph.operators[pos-1].opcodeIndex]) != OP.DEQUANTIZE):
            yield start, pos
            start = pos
            size = 0
        size += cost
    yield start, len(graph.operators)


def _runner(model, sig, tap, work, *, reference=False):
    if tap == "half":
        from .half_cpu import native, runner
        if not native() or small_weights(model.model):
            return runner(model, sig, reference=reference)
        if not reference:
            model = mark_cpu16(model, Path(work) / "marked.tflite")
    return CpuRunner(model, sig, reference=reference or tap != "half")


def _invoke(model, sig, tap, work, runner, values):
    try:
        runner = runner or _runner(model, sig, tap, work)
        runner.invoke(values)
    except (RuntimeError, ValueError) as error:
        if not any(word in str(error).lower() for word in ("xnnpack", "delegate", "failed to invoke")):
            raise
        action = f"Tap {tap}" if tap else "Range scan"
        print(f"{action} for {sig.key} failed with XNNPACK. Retrying without delegates.")
        runner = _runner(model, sig, tap, work, reference=True)
        runner.invoke(values)
    return runner


def invocations(source, signature, cases, live, *, tap=None):
    """Yield available tensors for each case in each block."""
    model = source.model
    graph = model.subgraphs[signature.graph]
    # A tap keeps one block of each model alive for comparison.
    blocks = list(_blocks(model, graph, BLOCK_BYTES // 2 if tap else BLOCK_BYTES))
    if (len(blocks) < 2 or blocks[-1][1] != len(graph.operators)
            or any(t.isVariable or not fixed(t) for t in graph.tensors)
            or any(subgraph_references(op) or code(model.operatorCodes[op.opcodeIndex]) == OP.CUSTOM
                   for op in graph.operators)):
        if tap:
            from .roots import _observed_model
            with TemporaryDirectory() as work:
                observed = _observed_model(source, Path(work) / "tap.tflite", {signature.graph: set(live)})
                runner = None
                for case, values in cases:
                    runner = _invoke(observed, signature, tap, work, runner, values)
                    yield case, runner, live, None
            return
        runner = CpuRunner(source, signature, preserve=True)
        for case, values in cases:
            runner.invoke(values)
            yield case, runner, live, None
        return

    # Run consecutive blocks with their intermediate results exposed. Carry
    # only tensors read by later blocks across each boundary. Retain the
    # original tensor indices so observers and range checks are unchanged.
    cases = list(cases)
    saved = [{i: values[k] for k, i in signature.inputs.items()} for _, values in cases]
    last = {i: pos for pos, op in enumerate(graph.operators) for i in op.inputs if i >= 0}
    passthrough = set(graph.outputs) - {i for op in graph.operators for i in op.outputs}
    live = set(live)
    with TemporaryDirectory() as work:
        for start, end in blocks:
            part = copy(graph)
            part.operators = graph.operators[start:end]
            made = {i for op in part.operators for i in op.outputs}
            read = {i for op in part.operators for i in op.inputs if i >= 0}
            if start == 0:
                read.update(passthrough)
            part.inputs = sorted(i for i in read - made if i in saved[0])
            carry = {i for i in made if last.get(i, -1) >= end}
            part.outputs = sorted(made | passthrough if start == 0 else made)
            used = {graph.tensors[i].buffer for i in read}
            piece = S.ModelT(version=model.version, operatorCodes=model.operatorCodes, subgraphs=[part],
                             buffers=[b if j in used else S.BufferT() for j, b in enumerate(model.buffers)])
            path = Path(work) / f"{start}.tflite"
            export = write_verified(path, piece)
            sig = export.signatures["default"]
            runner = None
            available = made | (set(part.inputs) & set(graph.inputs)) | {
                i for i in read if payload_size(model.buffers[graph.tensors[i].buffer].data)}
            indices = live & available
            for (case, _), state in zip(cases, saved):
                runner = _invoke(export, sig, tap, work, runner, {k: state[i] for k, i in sig.inputs.items()})
                yield case, runner, indices, available
                for i in list(state):
                    if last.get(i, -1) < end:
                        del state[i]
                state.update({i: runner.tensor(i) for i in carry})
            del runner, export
            path.unlink()

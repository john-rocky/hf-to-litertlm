"""Move GPU sampler suppression into the decoder after weight quantization."""
from collections import defaultdict
from copy import copy
from pathlib import Path
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as fb

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools" / "gpu_graph"))
from gpu_graph_retrofit import add_tensor, load_tflite, make_op, write_tflite


def _add_mask(model, graph, index, ids):
    logits = graph.tensors[index]
    dtype = {fb.TensorType.FLOAT16: "<f2", fb.TensorType.FLOAT32: "<f4"}.get(logits.type)
    if dtype is None or logits.shape is None or not len(logits.shape):
        raise ValueError("suppress_tokens requires floating-point logits with a vocabulary axis")
    width = logits.shape[-1]
    signature = logits.shapeSignature
    if width <= 0 or (signature is not None and len(signature) and signature[-1] != width):
        raise ValueError("suppress_tokens requires a static logits vocabulary width")
    if min(ids) < 0 or max(ids) >= width or len(ids) == width:
        raise ValueError(f"suppress_tokens must leave a valid choice among {width} logits, IDs {min(ids)}..{max(ids)}")

    values = np.zeros(width, dtype=dtype)
    values[list(ids)] = -np.inf
    bias = add_tensor(model, graph, b"suppress_tokens_bias", logits.type, [width], const=values)
    result = copy(logits)
    result.name, result.buffer = b"suppressed_logits", 0
    output = len(graph.tensors)
    graph.tensors.append(result)
    op = make_op(model, fb.BuiltinOperator.ADD, [index, bias], [output], fb.BuiltinOptions.AddOptions,
                 fb.AddOptionsT())
    graph.operators = [*(graph.operators or []), op]
    graph.outputs = [output if t == index else t for t in graph.outputs]
    return output


def suppress_logits(source, destination, token_ids):
    """Return the original path for an empty list, otherwise a separate masked graph."""
    if token_ids is None:
        return source
    if not isinstance(token_ids, list) or any(type(i) is not int for i in token_ids):
        raise ValueError("suppress_tokens must be a list of integer token IDs")
    if not token_ids:
        return source
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("suppress_tokens requires a separate output graph")
    with open(source, "rb") as stream:
        if stream.read(8)[4:] != b"TFL3":
            raise ValueError("suppress_tokens requires a TFLite decoder graph")
    model, data_start, size = load_tflite(source)
    if any(op.largeCustomOptionsOffset for g in model.subgraphs for op in g.operators or []):
        raise ValueError("suppress_tokens graph rewrite does not support external custom options")

    # Signatures can share a subgraph. Rewrite each physical output only once.
    targets = defaultdict(list)
    other_outputs = set()
    decoded = False
    for sig in model.signatureDefs or []:
        logits = [o for o in sig.outputs or [] if o.name == b"logits"]
        if sig.signatureKey.startswith(b"decode"):
            if len(logits) != 1:
                raise ValueError(f"suppress_tokens could not identify logits for {sig.signatureKey!r}")
            decoded = True
        for out in sig.outputs or []:
            key = (sig.subgraphIndex, out.tensorIndex)
            if out.name == b"logits":
                targets[key].append(out)
            else:
                other_outputs.add(key)
    if not decoded:
        raise ValueError("suppress_tokens requires a decode signature with logits")
    if other_outputs.intersection(targets):
        raise ValueError("suppress_tokens logits alias another signature output")

    ids = set(token_ids)
    model.operatorCodes = model.operatorCodes or []
    for (subgraph, index), outputs in targets.items():
        graph = model.subgraphs[subgraph]
        if index not in graph.outputs:
            raise ValueError("suppress_tokens logits are missing from the subgraph outputs")
        result = _add_mask(model, graph, index, ids)
        for out in outputs:
            out.tensorIndex = result
    write_tflite(model, source, data_start, size, destination)
    return str(destination)

"""Move GPU sampler suppression into the decoder after weight quantization."""
from collections import defaultdict
from copy import copy
from pathlib import Path
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as fb

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools" / "gpu_graph"))
from gpu_graph_retrofit import add_tensor, load_tflite, make_op, write_tflite


def _add_mask(model, graph, index, ids, source_vocab_size):
    logits = graph.tensors[index]
    dtype = {fb.TensorType.FLOAT16: "<f2", fb.TensorType.FLOAT32: "<f4"}.get(logits.type)
    if dtype is None or logits.shape is None or not len(logits.shape):
        raise ValueError("suppress_tokens requires floating-point logits with a vocabulary axis")
    width = logits.shape[-1]
    signature = logits.shapeSignature
    if width <= 0 or (signature is not None and len(signature) and signature[-1] != width):
        raise ValueError("suppress_tokens requires a static logits vocabulary width")
    vocab = width if source_vocab_size is None else source_vocab_size
    if vocab <= 0 or width not in (vocab, vocab + (-vocab % 4)):
        raise ValueError(f"suppress_tokens: unexpected logits width {width} for source vocabulary {vocab}")
    if any(i < 0 or i >= vocab for i in ids) or len(ids) == vocab:
        raise ValueError(f"suppress_tokens must leave a valid choice among {vocab} source IDs")
    ids = ids.union(range(vocab, width))
    if not ids:
        return index

    def intermediate(name, tensor_type):
        tensor = copy(logits)
        tensor.name, tensor.buffer, tensor.type = name, 0, tensor_type
        graph.tensors.append(tensor)
        return len(graph.tensors) - 1

    # The sampler may narrow FLOAT32 outputs to half. Reserve the lowest
    # finite half for bans and the next half (-65472) for allowed scores.
    # The comparison also sends unordered (NaN) inputs to the allowed floor.
    lower = add_tensor(model, graph, b"logit_floor", logits.type, [],
                       const=np.array(-65472, dtype=dtype))
    ceiling = np.full(width, 65504, dtype=dtype)
    ceiling[list(ids)] = -65504
    upper = add_tensor(model, graph, b"logit_ceilings", logits.type, [width], const=ceiling)
    above = intermediate(b"above_logit_floor", fb.TensorType.BOOL)
    bounded = intermediate(b"floored_logits", logits.type)
    output = intermediate(b"suppressed_logits", logits.type)
    graph.operators = [
        *(graph.operators or []),
        make_op(model, fb.BuiltinOperator.GREATER, [index, lower], [above]),
        make_op(model, fb.BuiltinOperator.SELECT_V2, [above, index, lower], [bounded]),
        make_op(model, fb.BuiltinOperator.MINIMUM, [bounded, upper], [output]),
    ]
    graph.outputs = [output if t == index else t for t in graph.outputs]
    return output


def suppress_logits(source, destination, token_ids, *, source_vocab_size=None):
    """Mask source IDs and synthetic alignment lanes in each logits output."""
    if token_ids is None:
        token_ids = []
    if not isinstance(token_ids, list) or any(type(i) is not int for i in token_ids):
        raise ValueError("suppress_tokens must be a list of integer token IDs")
    if not token_ids and (source_vocab_size is None or source_vocab_size % 4 == 0):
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
        result = _add_mask(model, graph, index, ids, source_vocab_size)
        for out in outputs:
            out.tensorIndex = result
    write_tflite(model, source, data_start, size, destination)
    return str(destination)

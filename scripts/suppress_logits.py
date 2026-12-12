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
    if logits.type not in (fb.TensorType.FLOAT16, fb.TensorType.FLOAT32) or logits.shape is None or not len(logits.shape):
        raise ValueError("suppress_tokens requires floating-point logits with a vocabulary axis")
    width = logits.shape[-1]
    signature = logits.shapeSignature
    if width <= 0 or (signature is not None and len(signature) and signature[-1] != width):
        raise ValueError("suppress_tokens requires a static logits vocabulary width")
    vocab = width if source_vocab_size is None else source_vocab_size
    if vocab <= 0 or (source_vocab_size is not None and width != vocab + (-vocab % 4)):
        raise ValueError(f"suppress_tokens: unexpected logits width {width} for source vocabulary {vocab}")
    if any(i < 0 or i >= vocab for i in ids) or len(ids) == vocab:
        raise ValueError(f"suppress_tokens must leave a valid choice among {vocab} source IDs")
    ids = ids.union(range(vocab, width))
    if not ids:
        return index

    # Subtract the largest *allowed* score before narrowing to the sampler
    # buffer. Softmax is translation invariant. A finite ban at -65504 is
    # now at least 65504 below the peak: expf(-65504 / 100) rounds to zero.
    # The phone's subsequent x * 0 mask also stays finite.
    f32 = fb.TensorType.FLOAT32
    ops = list(graph.operators or [])

    def op(name, kind, inputs, typ=f32, *, shape=None, options=None, options_type=0):
        tensor = copy(logits)
        tensor.name, tensor.buffer, tensor.type = name.encode(), 0, typ
        if shape is not None:
            tensor.shape = shape
            if tensor.shapeSignature is not None and len(tensor.shapeSignature):
                tensor.shapeSignature = [*tensor.shapeSignature[:-1], 1]
        graph.tensors.append(tensor)
        out = len(graph.tensors) - 1
        ops.append(make_op(model, kind, inputs, [out], options_type, options))
        return out

    def scalar(name, value):
        return add_tensor(model, graph, name, f32, [], const=np.array(value, "<f4"))

    B = fb.BuiltinOperator
    scores = index
    if logits.type != f32:
        scores = op("fp32_scores", B.CAST, [index], options_type=fb.BuiltinOptions.CastOptions,
                    options=fb.CastOptionsT(inDataType=logits.type, outDataType=f32))
    # Arithmetic kernels can flush FP32 subnormals before comparing them.
    # Rank the original IEEE bits in signed integer order. For a negative bit
    # pattern b the key is INT_MIN - b; both signed zeros therefore map to 0.
    i32 = fb.TensorType.INT32

    def integer(name, value):
        return add_tensor(model, graph, name, i32, [], const=np.array(value, "<i4"))

    zero = integer(b"zero", 0)
    minus_one = integer(b"minus_one", -1)
    max_int = integer(b"max_int", np.iinfo(np.int32).max)

    def ordered_bits(value, name, shape=None):
        def step(suffix, kind, args, typ=i32):
            if kind == B.ADD:
                return op(name + suffix, kind, args, typ, shape=shape, options_type=fb.BuiltinOptions.AddOptions,
                          options=fb.AddOptionsT())
            return op(name + suffix, kind, args, typ, shape=shape)
        # Bound the unused positive branch so no intermediate overflows.
        neg = step("_negative", B.MINIMUM, [value, minus_one])
        off = step("_offset", B.ADD, [neg, max_int])
        reverse = step("_reversed", B.NEG, [off])
        key = step("_key", B.ADD, [reverse, minus_one])
        positive = step("_positive", B.GREATER_EQUAL, [value, zero], fb.TensorType.BOOL)
        return step("_ordered", B.SELECT_V2, [positive, value, key])

    bits = op("source_bits", B.BITCAST, [scores], i32)
    keys = ordered_bits(bits, "source")
    finite_limit = 0x7f7fffff
    low = integer(b"lowest_source_key", -finite_limit)
    ordered = op("ordered_scores", B.LESS_EQUAL, [keys, integer(b"positive_infinity", finite_limit + 1)],
                 fb.TensorType.BOOL)
    finite = op("nan_to_floor", B.SELECT_V2, [ordered, keys, low], i32)
    finite = op("finite_lower_bound", B.MAXIMUM, [finite, low], i32)
    ceilings = np.full(width, finite_limit, "<i4")
    ceilings[list(ids)] = -finite_limit
    upper = add_tensor(model, graph, b"source_ceilings", i32, [width], const=ceilings)
    eligible = op("eligible_keys", B.MINIMUM, [finite, upper], i32)
    axis = add_tensor(model, graph, b"vocabulary_axis", i32, [1],
                      const=np.array([len(logits.shape) - 1], "<i4"))
    peak_shape = [*logits.shape[:-1], 1]
    peak_key = op("peak_key", B.REDUCE_MAX, [eligible, axis], i32, shape=peak_shape,
                  options_type=fb.BuiltinOptions.ReducerOptions, options=fb.ReducerOptionsT(keepDims=True))
    peak = op("peak", B.BITCAST, [ordered_bits(peak_key, "peak", peak_shape)], shape=peak_shape)
    # Below-peak infinities/NaNs have already been assigned a finite key.
    # Reuse original finite values without an integer-to-float numeric cast.
    source = op("eligible_scores", B.BITCAST, [ordered_bits(eligible, "eligible")])
    delta = op("relative_scores", B.SUB, [source, peak], options_type=fb.BuiltinOptions.SubOptions,
               options=fb.SubOptionsT())
    bounded = op("bounded_delta", B.MAXIMUM, [delta, scalar(b"lowest_allowed", -65472)])
    # Keep even adjacent source scores from rounding into a tie at zero
    # in a half-precision buffer (including devices that flush subnormals).
    below = op("below_peak", B.LESS, [eligible, peak_key], fb.TensorType.BOOL)
    negative = op("negative_delta", B.MINIMUM, [bounded, scalar(b"negative_gap", -2**-14)])
    ranked = op("ranked_scores", B.SELECT_V2, [below, negative, bounded])
    ceilings = np.zeros(width, "<f4")
    ceilings[list(ids)] = -65504
    cap = add_tensor(model, graph, b"logit_ceilings", f32, [width], const=ceilings)
    output = op("suppressed_logits", B.MINIMUM, [ranked, cap])
    if logits.type != f32:
        output = op("half_logits", B.CAST, [output], logits.type, options_type=fb.BuiltinOptions.CastOptions,
                    options=fb.CastOptionsT(inDataType=f32, outDataType=logits.type))
    graph.operators = ops
    graph.outputs = [output if t == index else t for t in graph.outputs]
    return output


def suppress_logits(source, destination, token_ids, *, source_vocab_size=None):
    """Mask source IDs and synthetic alignment lanes in each logits output."""
    if token_ids is None:
        token_ids = []
    if not isinstance(token_ids, list) or any(type(i) is not int for i in token_ids):
        raise ValueError("suppress_tokens must be a list of integer token IDs")
    if not token_ids and source_vocab_size is None:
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

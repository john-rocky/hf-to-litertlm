"""Random inputs, made from the shapes of a model and from how it reads them."""

from math import prod
from pathlib import Path

import numpy as np

from .model import OP, TYPE, Error, code, items, shape
from .runtime import NUMPY_TYPES, Case
from .transforms import constant

FOLLOW = {OP.RESHAPE, OP.SQUEEZE, OP.EXPAND_DIMS, OP.TRANSPOSE, OP.SLICE, OP.STRIDED_SLICE}
LENGTHS = "len", "valid", "num_", "count", "frames"  # words in the name of an input that holds the number of real entries
HIDDEN = -1e4  # an additive mask on the padding


def index_ranges(model, graph):
    """{input: entries of the smallest table that it indexes}, and the inputs that index in a way we cannot bound.

    Token numbers can be stored as floats too.
    """
    bounds, unknown = {}, set()

    def visit(graph, origin, active):
        for op in graph.operators:
            kind, ins = code(model.operatorCodes[op.opcodeIndex]), list(map(int, items(op.inputs)))
            sources = [origin.get(i, (set(), set())) for i in ins]  # inputs read as they are, and computed with
            inputs = set().union(*(a | b for a, b in sources))
            index = size = None
            if kind == OP.GATHER:
                index, size = 1, shape(graph.tensors[ins[0]])[getattr(op.builtinOptions, "axis", 0)]
            elif kind == OP.EMBEDDING_LOOKUP:
                index, size = 0, shape(graph.tensors[ins[1]])[0]
            elif kind == OP.ONE_HOT:
                index, depth = 0, graph.tensors[ins[1]]
                if depth.type == TYPE.INT32 and constant(model, depth):
                    size = int(np.frombuffer(bytes(model.buffers[depth.buffer].data), "<i4")[0])
            elif kind == OP.GATHER_ND:
                index, size = 1, min(shape(graph.tensors[ins[0]])[:shape(graph.tensors[ins[1]])[-1]], default=None)
            elif kind in (OP.SCATTER_ND, OP.SLICE):  # where a slice of fixed size may begin is not written down
                index = int(kind == OP.SLICE)
            if index is not None:
                direct, computed = sources[index]
                unknown.update(computed)
                if size is None or size < 1:
                    unknown.update(direct)
                else:
                    bounds.update({i: min(size, bounds.get(i, size)) for i in direct})

            outputs = [(set(), inputs)] * len(items(op.outputs))
            if kind in FOLLOW or kind == OP.CAST and graph.tensors[op.outputs[0]].type in (TYPE.INT32, TYPE.INT64):
                outputs = [sources[0]]
            elif kind in (OP.MAXIMUM, OP.MINIMUM) and (held := [constant(model, graph.tensors[i]) for i in ins]).count(True) == 1:
                outputs = [sources[held.index(False)]]  # a clamp, which leaves an index of the table as it is
            elif kind == OP.CONCATENATION:
                outputs = [tuple(set().union(*side) for side in zip(*sources))]
            elif kind == OP.STABLEHLO_COMPOSITE and (number := op.builtinOptions2.decompositionSubgraphIndex) not in active:
                body = model.subgraphs[number]
                inner = visit(body, dict(zip(map(int, body.inputs), sources, strict=True)), active | {number})
                outputs = [inner.get(int(i), (set(), set())) for i in body.outputs]
            elif kind in (OP.IF, OP.WHILE, OP.CALL_ONCE, OP.STABLEHLO_WHILE, OP.STABLEHLO_COMPOSITE):
                unknown.update(inputs)
            origin.update(zip(map(int, items(op.outputs)), outputs))
        return origin

    visit(graph, {int(i): ({int(i)}, set()) for i in items(graph.inputs)}, set())
    return bounds, unknown


def random_values(source, signature, *, seed=0):
    """Random inputs that fill every shape."""
    values = random_cases(source, signature, {}, (1,), seed=seed)[0].values
    return {label: values.get(f"{signature.key}/{label}", values.get(label)) for label in signature.inputs}


def mask_inputs(graph, signature, moved, indices):
    """The inputs named as masks, or else those beside the data that hold nothing but the length."""
    data = moved.keys() - indices
    bare = {i for i in data if prod(d for axis, d in enumerate(shape(graph.tensors[i])) if axis not in moved[i]) == 1}
    named = {i for label, i in signature.inputs.items() if i in data and label.lower().endswith("mask")}
    return named or (bare if data - bare or moved.keys() & indices else set())


def random_cases(source, signature, moved, fills, *, additive=False, seed=0, ranges=None):
    """One case per number of real entries in `fills`, padded with zeros to the full length.

    `moved` = {input: axes that carry the length}. A mask is one on the real entries and zero on the padding, or with
    `additive` zero on the real entries and a large negative number on the padding. `ranges` = what index_ranges finds.
    """
    graph = source.model.subgraphs[signature.graph]
    (sizes, unknown), cases = ranges or index_ranges(source.model, graph), []
    masks = mask_inputs(graph, signature, moved, sizes.keys() | unknown)
    prefix = f"{signature.key}/" if "valid" in signature.inputs else ""  # apart from the number of real entries
    for trial, valid in enumerate(fills):
        rng, values = np.random.default_rng(seed + trial), {"valid": np.array(valid)}
        for label, i in signature.inputs.items():
            tensor, axes = graph.tensors[i], moved.get(i, ())
            dims, dtype = shape(tensor), NUMPY_TYPES.get(tensor.type)
            if dtype is None or any(d < 0 for d in dims):
                raise Error(f"Supply cases with --inputs for input {label!r}")
            real = tuple(slice(valid) if axis in axes else slice(None) for axis in range(len(dims)))
            value = np.zeros(dims, dtype)
            size = value[real].shape
            if i in masks:
                if additive and dtype.kind == "f":
                    value[(slice(None),) * max(axes) + (slice(valid, None),)] = HIDDEN
                else:
                    value[real] = 1
            elif i in sizes:
                kept = np.iinfo(dtype).max + 1 if dtype.kind in "iu" else 2 ** (np.finfo(dtype).nmant + 1) if dtype.kind == "f" else 2
                bound = min(sizes[i], kept)  # what the type of the input can hold
                value[real] = rng.integers(min(1, bound - 1), bound, size)
            elif not axes and prod(dims) == 1:  # a length, a step or a time
                value[...] = valid if dtype.kind in "iu" and any(word in label.lower() for word in LENGTHS) else rng.uniform(0, 1) if dtype.kind == "f" else 0
            elif i in unknown:  # an index in a range that we do not know: zero is the safe one
                pass
            elif dtype.kind in "fc":  # small and large numbers, so that thresholds are passed too
                value[real] = rng.uniform(-1, 1, size) * rng.choice((1, 4), size)
            else:
                value[real] = rng.integers(0, 2, size)
            values[prefix + label] = value
        cases.append(Case(Path(f"random inputs, {valid} real entries"), values))
    return cases

"""Random inputs, made from the shapes of a model and from how it reads them."""

from math import prod
from pathlib import Path

import numpy as np

from .accept import rate_entries
from .model import OP, TYPE, Error, code, items, name, shape
from .runtime import NUMPY_TYPES, Case
from .transforms import constant

FOLLOW = {OP.RESHAPE, OP.SQUEEZE, OP.EXPAND_DIMS, OP.TRANSPOSE, OP.SLICE, OP.STRIDED_SLICE}
LENGTHS = "len", "valid", "num_", "count", "frames"  # words in the name of an input that holds the number of real entries
HIDDEN = -1e4  # an additive mask on the padding


def index_ranges(model, graph, capacities=None):
    """{input: entries of the smallest table that it indexes}, and the inputs that index in a way we cannot bound.

    Token numbers can be stored as floats too.
    """
    bounds, widest, unknown = {}, {}, set()

    def visit(graph, origin, active):
        negative = {}  # the flag "x < 0", and its x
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
            elif kind == OP.DYNAMIC_UPDATE_SLICE:
                index = 2
            elif kind == OP.STRIDED_SLICE:
                for direct, computed in sources[1:]:
                    unknown.update(direct | computed)
            elif kind in (OP.SCATTER_ND, OP.SLICE):  # where a slice of fixed size may begin is not written down
                index = int(kind == OP.SLICE)
            if index is not None:
                direct, computed = sources[index]
                dims = shape(graph.tensors[ins[0]])
                limits = dims[:shape(graph.tensors[ins[1]])[-1]] if kind == OP.GATHER_ND else (size,)
                if capacities is not None and (direct or computed):
                    # Keep every component and every use. The smallest dimension
                    # alone can hide a change on another axis of GATHER_ND.
                    capacities.append((kind, limits))
                unknown.update(computed)
                if size is None or size < 1:
                    unknown.update(direct)
                else:
                    bounds.update({i: min(size, bounds.get(i, size)) for i in direct})
                    widest.update({i: max([*limits, widest.get(i, 1)]) for i in direct})

            outputs = [(set(), inputs)] * len(items(op.outputs))
            if kind in FOLLOW or kind == OP.CAST and graph.tensors[op.outputs[0]].type in (TYPE.INT32, TYPE.INT64):
                outputs = [sources[0]]
            elif kind in (OP.MAXIMUM, OP.MINIMUM) and (held := [constant(model, graph.tensors[i]) for i in ins]).count(True) == 1:
                outputs = [sources[held.index(False)]]  # a clamp, which leaves an index of the table as it is
            elif kind == OP.LESS and constant(model, zero := graph.tensors[ins[1]]) and not any(model.buffers[zero.buffer].data):
                negative[int(op.outputs[0])] = ins[0]
            elif kind in (OP.SELECT, OP.SELECT_V2) and (
                    negative.get(ins[0]) == ins[2] and set().union(*sources[1]) <= sources[2][0]):
                outputs = [sources[2]]  # x < 0 ? x + size : x, as PyTorch wraps an index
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
    unknown.update(i for i, size in bounds.items() if size == 1 < widest[i])  # one row here must not hide the others
    return bounds, unknown


def random_values(source, signature, *, seed=0):
    """Random inputs that fill every shape."""
    values = random_cases(source, signature, {}, (1,), seed=seed)[0].values
    return {label: values.get(f"{signature.key}/{label}", values.get(label)) for label in signature.inputs}


def binary_inputs(model, graph, signature):
    comparisons = {OP.EQUAL, OP.NOT_EQUAL, OP.LESS, OP.LESS_EQUAL, OP.GREATER, OP.GREATER_EQUAL,
                   OP.LOGICAL_AND, OP.LOGICAL_OR, OP.LOGICAL_NOT}
    masks = set()
    for label, i in signature.inputs.items():
        if "mask" in label.lower() or "mask" in name(graph.tensors[i].name).lower():
            masks.add(i)
            continue
        if i in items(graph.outputs):
            continue
        uses = [(code(model.operatorCodes[op.opcodeIndex]), port)
                for op in graph.operators for port, j in enumerate(items(op.inputs)) if i == j]
        if uses and all(k in comparisons or k in (OP.SELECT, OP.SELECT_V2) and port == 0 for k, port in uses):
            masks.add(i)
    return masks


def mask_inputs(graph, signature, moved, indices):
    """The inputs named as masks, or else those beside the data that hold nothing but the length."""
    data = moved.keys() - indices
    bare = {i for i in data if prod(d for axis, d in enumerate(shape(graph.tensors[i])) if axis not in moved[i]) == 1}
    named = {i for label, i in signature.inputs.items() if i in data and "mask" in label.lower()}
    return named or (bare if data - bare or moved.keys() & indices else set())


def mask_values(model, graph):
    """Recognize (1 - mask) * penalty and 1 + mask * scale, including unnamed masks."""
    origins = {i: i for i in graph.inputs}
    inverse, scaled, binary, hidden = {}, {}, set(), {}
    for op in graph.operators:
        kind = code(model.operatorCodes[op.opcodeIndex])
        if kind not in (OP.RESHAPE, OP.TRANSPOSE, OP.MUL, OP.SUB, OP.ADD):
            continue
        a, out = op.inputs[0], op.outputs[0]
        if kind in (OP.RESHAPE, OP.TRANSPOSE):
            if a in origins:
                origins[out] = origins[a]
            continue
        b = op.inputs[1]
        if kind == OP.SUB or constant(model, graph.tensors[a]):
            a, b = b, a
        t = graph.tensors[b]
        if t.type != TYPE.FLOAT32 or prod(shape(t)) != 1 or not constant(model, t):
            continue
        value = float(np.frombuffer(model.buffers[t.buffer].data, "<f4")[0])
        if kind == OP.SUB and value == 1 and a in origins:
            inverse[out] = origins[a]
        elif kind == OP.MUL and value <= -100 and a in inverse:
            binary.add(inverse[a])
        elif kind == OP.MUL and 0 < value <= .01 and a in origins:
            scaled[out] = origins[a], value
        elif kind == OP.ADD and value == 1 and a in scaled:
            index, scale = scaled[a]
            hidden[index] = -1 / scale
    return binary, hidden


def random_cases(source, signature, moved, fills, *, additive=False, seed=0, ranges=None, capacities=None, linked=()):
    """One case per number of real entries in `fills`, padded with zeros to the full length.

    `moved` = {input: axes that carry the length}. A mask is one on the real entries and zero on the padding, or with
    `additive` zero on the real entries and a large negative number on the padding. Where the model shows which kind
    it takes, the mask is of that kind. `ranges` = what index_ranges finds.
    """
    graph = source.model.subgraphs[signature.graph]
    (sizes, unknown), cases = ranges or index_ranges(source.model, graph), []
    masks = mask_inputs(graph, signature, moved, sizes.keys() | unknown)
    flags, hidden = mask_values(source.model, graph) if moved else (set(), {})
    binary = (binary_inputs(source.model, graph, signature) | flags) - sizes.keys() - unknown
    prefix = f"{signature.key}/" if "valid" in signature.inputs else ""  # apart from the number of real entries
    for trial, valid in enumerate(fills):
        rng, values = np.random.default_rng(seed + trial), {"valid": np.array(valid)}
        for label, i in signature.inputs.items():
            tensor, axes = graph.tensors[i], moved.get(i, ())
            dims, dtype = shape(tensor), NUMPY_TYPES.get(tensor.type)
            if dtype is None or any(d < 0 for d in dims):
                raise Error(f"Supply cases with --inputs for input {label!r}")
            # Probe every shortened axis at its own capacity. The first
            # length controls valid and any search for a lookahead limit.
            primary = next(iter(capacities)) if capacities else None
            limits = {a: capacities[dims[a]] if capacities and dims[a] != primary else valid for a in axes}
            for a in axes:
                if dims[a] in linked:
                    limits[a] = max(1, rate_entries(valid, primary, capacities[primary], dims[a], limits[a])[1])
            real = tuple(slice(limits.get(axis)) for axis in range(len(dims)))
            value = np.zeros(dims, dtype)
            size = value[real].shape
            if i in masks:
                if (i in hidden or additive and i not in flags) and dtype.kind == "f":
                    value.fill(hidden.get(i, HIDDEN))
                    # A square additive attention mask hides keys, including
                    # for padded queries. Do not mask an entire softmax row.
                    value[tuple(slice(limits[max(axes)]) if a == max(axes) else slice(None)
                                for a in range(len(dims)))] = 0
                else:
                    value[real] = 1
            elif i in binary:
                value[real] = rng.integers(0, 2, size)
            elif i in sizes:
                kept = np.iinfo(dtype).max + 1 if dtype.kind in "iu" else 2 ** (np.finfo(dtype).nmant + 1) if dtype.kind == "f" else 2
                bound = min(sizes[i], kept)  # what the type of the input can hold
                # Every number differs in the next case, so that a small table cannot repeat itself. Zero often means
                # padding, so a table of two rows gives ones first and a mixture next.
                low, rng2 = min(1, bound - 1), np.random.default_rng(len(values))
                if bound == 2:
                    numbers = rng2.integers(0, 2, dims) if (seed + trial) % 2 else np.ones(dims, int)
                    numbers.flat[0] = 1 - (seed + trial) % 2
                else:
                    numbers = low + (rng2.integers(0, bound - low, dims) + seed + trial) % (bound - low)
                value[real] = numbers[real]
            elif i in unknown:  # an index in a range that we do not know
                pass
            elif not axes and prod(dims) == 1:  # a length, a step or a time
                value[...] = valid if dtype.kind in "iu" and any(word in label.lower() for word in LENGTHS) else rng.uniform(0, 1) if dtype.kind == "f" else 0
            elif dtype.kind in "fc":  # small and large numbers, so that thresholds are passed too
                value[real] = rng.uniform(-1, 1, size) * rng.choice((1, 4), size)
            else:
                value[real] = rng.integers(0, 2, size)
            values[prefix + label] = value
        cases.append(Case(Path(f"random inputs, {valid} real entries"), values))
    return cases

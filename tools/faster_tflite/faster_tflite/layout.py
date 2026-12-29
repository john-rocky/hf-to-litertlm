"""Remove round trips through channels-first around pointwise 1-D operations."""
from copy import deepcopy
from math import prod

import numpy as np

from .model import OP, TYPE, append_buffer, append_tensor, fixed, items, op_name, operation, schema, shape
from .transforms import constant


def channels_last(model, graph):
    """Keep [N,1,T,C] across pointwise [N,C,T] regions.

    Make an alternative value alongside each supported computation. Only use
    it at an inverse permutation. Other consumers retain the original value.
    Prune unused copies and the original operations they fully replace.
    """
    tensors = graph.tensors
    alt, views, ops, optional = {}, {}, [], set()
    count = 0

    def dims(i):
        return shape(tensors[i])

    def reshape(i, target, out=None):
        if out is None:
            key = i, target
            if key in views:
                return views[key]
            out = append_tensor(graph, f"layout/view_{i}_{len(views)}", tensors[i].type, target)
            views[key] = out
        op = operation(model, OP.RESHAPE, [i], [out], schema.ReshapeOptionsT(newShape=list(target)))
        ops.append(op)
        optional.add(id(op))
        return out

    def permute(index):
        t = tensors[index]
        if t.type == TYPE.INT32 and constant(model, t):
            return tuple(np.frombuffer(model.buffers[t.buffer].data, "<i4"))

    def broadcast(i):
        if i in alt:
            return alt[i]
        size = dims(i)
        if len(size) > 3:
            return None
        n, c, t = (1,) * (3 - len(size)) + size
        if c != 1 and t != 1:
            return None
        return i if prod(size) == 1 else reshape(i, (n, 1, t, c))

    for op in graph.operators:
        ops.append(op)
        if len(items(op.outputs)) != 1 or not len(items(op.inputs)):
            continue
        xs, y = list(map(int, op.inputs)), int(op.outputs[0])
        if any(i < 0 or not fixed(tensors[i]) or tensors[i].type not in (TYPE.FLOAT32, TYPE.BOOL, TYPE.INT32)
               or (tensors[i].quantization and len(items(tensors[i].quantization.scale))) for i in [*xs, y]):
            continue
        kind, x, result = op_name(model, op), xs[0], dims(y)
        if kind == "TRANSPOSE" and len(result) == 4:
            order = permute(xs[1])
            if order == (0, 3, 1, 2) and result[2] == 1:
                alt[y] = x
            elif order == (0, 2, 3, 1) and x in alt and dims(alt[x]) == result:
                ops.pop()
                reshape(alt[x], result, y)
                count += 1
            else:
                continue
        elif kind == "RESHAPE" and x in alt:
            n, _, t, c = dims(alt[x])
            if result not in ((n, c, t), (n, c, 1, t)):
                continue
            if len(xs) > 1 and not constant(model, tensors[xs[1]]):
                continue
            alt[y] = alt[x]
        elif kind == "SLICE" and x in alt and len(result) == 3:
            # Lift a static [N,C,T] crop to [N,1,T,C]. The singleton
            # axis starts at zero and is retained in its entirety.
            start, size = map(permute, xs[1:])
            if start is None or size is None or len(start) != 3 or len(size) != 3:
                continue
            bounds = []
            for label, vector, extra in (("begin", start, 0), ("size", size, 1)):
                n, c, t = vector
                buf = append_buffer(model, np.array([n, extra, t, c], "<i4"))
                bounds.append(append_tensor(graph, f"layout/{label}_{y}", TYPE.INT32, (4,), buf))
            n, c, t = result
            alt[y] = append_tensor(graph, f"layout/crop_{y}", tensors[y].type, (n, 1, t, c))
            clone = deepcopy(op)
            clone.inputs, clone.outputs = [alt[x], *bounds], [alt[y]]
            ops.append(clone)
            optional.add(id(clone))
        elif (kind in {"ADD", "SUB", "MUL", "SIN", "TANH", "LEAKY_RELU", "SELECT_V2"} and len(result) == 3
              and any(i in alt for i in xs) and all(len(dims(i)) <= 3 for i in xs)):
            inputs = [broadcast(i) for i in xs]
            if None in inputs:
                continue
            n, c, t = result
            alt[y] = append_tensor(graph, f"layout/last_{y}", tensors[y].type, (n, 1, t, c))
            clone = deepcopy(op)
            clone.inputs, clone.outputs = inputs, [alt[y]]
            ops.append(clone)
            optional.add(id(clone))
        else:
            continue
        optional.add(id(op))

    needed, kept = set(graph.outputs), []
    for op in reversed(ops):
        if id(op) not in optional or needed.intersection(items(op.outputs)):
            kept.append(op)
            needed.update(items(op.inputs))
    graph.operators = kept[::-1]
    return count


def layout(src, dst, *, signature=None, cases=(), minimum=60):
    """Rewrite selected entry graphs and verify the affected signatures."""
    from .accept import verify
    from .model import Error, Model, staging, write_verified
    from .transforms import _check_sidecars, isolate_signatures

    source = Model(src)
    _check_sidecars(source.model)
    if signature is not None and signature not in source.signatures:
        raise Error(f"Choose one signature of {', '.join(source.signatures)}")
    if signature is not None:
        isolate_signatures(source, {signature})
    graphs = {s.graph for s in source.signatures.values() if signature is None or s.key == signature}
    counts = {i: channels_last(source.model, source.model.subgraphs[i]) for i in sorted(graphs)}
    total = sum(counts.values())
    if not total:
        return 0, [], 0
    changed = [s.key for s in source.signatures.values() if counts.get(s.graph)]
    with staging(dst, [src, *(case.path for case in cases)]) as temporary:
        output = write_verified(temporary, source.model, source.archive())
        rows = verify(Model(src), output, cases, minimum, required=changed, command="layout")
    return total, rows, len(output.data)

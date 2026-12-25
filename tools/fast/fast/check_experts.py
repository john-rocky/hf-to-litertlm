"""Compare the stored inputs of routers and experts in order and run the products of the experts in floating point."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_file import TYPE, Refused
from .moe import options, unpack
from .reference import ACTIVATIONS


def is_moe(graph, op):
    return graph.model.operatorCodes[op.opcodeIndex].customCode == b"moe"


def router(graph, sub, op, made):
    """The product that gives the scores of the experts, or None for a router of another kind.

    A shared dense branch can have the very same source. Follow the choice of
    weights and indices back to the router's own product."""
    source, weights, indices = op.inputs[:3]
    todo, seen, products = [weights, indices], {source}, []
    while todo:
        i = todo.pop()
        if i in seen or i not in made:
            continue
        seen.add(i)
        step = made[i]
        if graph.name(step) == "FULLY_CONNECTED":
            products.append(step)
        else:
            todo.extend(step.inputs)
    return products[0] if len(products) == 1 and products[0].inputs[0] == source else None


def scaling(graph, sub, codes, scales):
    """What the codes say about their own scales. The operator gets these as an input beside them, and a GPU may go by either."""
    q = sub.tensors[codes].quantization
    if q is None:
        return None
    if isinstance(q.details, tfl.BlockwiseQuantizationT):
        if graph.place(sub.tensors[q.details.scales]) != graph.place(sub.tensors[scales]):
            raise Refused("An expert matrix names other scales than those that moe gets with it.")
        return q.details.zeroPoints, q.details.blockSize
    return q.detailsType, q.quantizedDimension, *(None if x is None else np.asarray(x).tobytes() for x in (q.scale, q.zeroPoint))


def constants(graph, sub, op):
    """Views, including both halves of a packed byte. Only a selected expert is widened."""
    a = flexbuffers.Loads(op.customOptions.tobytes())
    h, f, _, n = options(a)
    if len(op.inputs) != 10 or len(op.outputs) != 1 or min(op.inputs) < 0:
        raise Refused("The mixture needs three pairs of weights and one factor per expert.")
    types = [TYPE.INT4 if a["weight_type"] == "int4" else TYPE.INT8, (TYPE.FLOAT32, TYPE.FLOAT16)] * 3 + [TYPE.FLOAT32]
    values = []
    for j, (i, kind) in enumerate(zip(op.inputs[3:], types)):
        t = sub.tensors[i]
        data = graph.stored(t)
        if data is None or t.type not in (kind if isinstance(kind, tuple) else (kind,)):
            raise Refused("The expert weights need constant codes, scales and factors of the specified types.")
        shape = tuple(t.shape)
        if j == 6:
            valid = shape == (1, 1, 1, n)
        else:
            height, width = (f, h) if j < 4 else (h, f)
            valid = len(shape) == 4 and shape[:3] == (height, n, 1)
            valid &= shape[-1] in ({1, width // 32, width // 128} if j % 2 else {width})
        if not valid:
            raise Refused("The stored expert weights have the wrong sizes.")
        if t.type == TYPE.INT4:
            shape = (*shape[:-1], shape[-1] // 2)
        dtype = {TYPE.FLOAT32: "<f4", TYPE.FLOAT16: "<f2"}.get(t.type, "i1")
        values.append(data.view(dtype).reshape(shape))
    return a, values


def fingerprints(graph, checked):
    """Cache hashes for shared expert buffers. Hash each signature's router codes, scales and bias separately.

    The rows of a router have to keep their order in every graph: a text can
    miss two experts that changed places, because it needs neither of them."""
    known, result = {}, {}
    for name in graph.signatures:
        sub = graph.subgraph(name)
        made = {i: op for op in sub.operators for i in op.outputs}
        layers = []
        for op in sub.operators:
            if not is_moe(graph, op):
                continue
            attrs, tensors = constants(graph, sub, op)
            fields = []
            for i, data in zip(op.inputs[3:], tensors):
                key = graph.place(sub.tensors[i])
                if key not in known:
                    known[key] = hashlib.sha256(data).digest()
                fields.append((data.shape, data.dtype, known[key]))
            fields += [scaling(graph, sub, *op.inputs[i:i + 2]) for i in (3, 5, 7)]
            if (product := router(graph, sub, op, made)) is not None:
                m = graph.matrix(sub, product)
                fields += [None if x is None else hashlib.sha256(np.ascontiguousarray(x)).digest() for x in (m.codes, m.scales, m.bias)]
            layers.append((attrs, fields))
            checked.update((id(op), pos) for pos in (3, 5, 7))
        result[name] = layers
    for name, layers in result.items():
        if layers != result["decode"][:len(layers)]:
            raise Refused(f"The routers, expert matrices or factors of {name} differ from decode.")
    return result["decode"]


def project(x, matrix):
    """Give BLAS the same shape for a token alone and in a long prompt.

    Otherwise even identical rows can get different sums, particularly
    when a single selected token turns a matrix product into a vector one.
    """
    return (matrix @ x[..., None])[..., 0]


def compute(program, op, have, threads):
    """Like the other quantized products of check_run, multiply in 32 bits.
    Group equal indices so all tokens using one expert share its unpacking."""
    attrs, (gate, gs, up, us, down, ds, factors) = constants(program.graph, program.sub, op)
    x, weights, ids = (have[i] for i in op.inputs[:3])
    h, _, k, n = options(attrs)
    if (weights.shape != ids.shape or ids.shape != (*x.shape[:-1], k) or x.shape[-1] != h
            or ids.dtype != np.int32 or ids.min() < 0 or ids.max() >= n):
        raise Refused("The router has to give each token valid expert indices and weights.")
    act = ACTIVATIONS[attrs["activation"]]
    result = np.zeros_like(x[0])

    def selected(e):
        tokens, places = np.nonzero(ids[0] == e)
        inputs = x[0, tokens]
        y = act(project(inputs, unpack(gate, gs, e, inputs))).astype("f4") * project(inputs, unpack(up, us, e, inputs))
        return tokens, project(y, unpack(down, ds, e, y)) * (weights[0, tokens, places] * factors.flat[e])[:, None]

    # Add in expert order, independent of how many threads ran the products.
    with ThreadPoolExecutor(threads) as pool:
        for tokens, values in pool.map(selected, np.unique(ids)):
            np.add.at(result, tokens, values)  # the same expert can stand twice in the list of one token
    return result[None]

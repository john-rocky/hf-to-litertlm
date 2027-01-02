"""Compare the stored inputs of routers and experts in order and run the products of the experts in floating point."""
import hashlib
import mmap
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_choice import Choice
from .check_file import TYPE, Refused, dense_gates, is_moe
from .gate import Edges
from .moe import options, unpack
from .reference import ACTIVATIONS
from .squared_relu import recover, routed


def router(graph, sub, op, made):
    """The product that gives the scores of the experts, or None for a router of another kind.

    A shared dense branch can have the very same source. Follow the choice of
    weights and indices back to the router's own product."""
    source, weights, indices = op.inputs[:3]
    todo = [weights, indices]
    edges = Edges(made, graph, sub)
    if joined := edges.maker(indices, "CONCATENATION"):
        # Only the router supplies TOPK. The dense gate is another projection of the same input.
        todo = [joined.inputs[0]]
    products = list(edges.projections(source, todo))
    return products[0] if len(products) == 1 and edges.source(products[0].inputs[0]) == edges.source(source) else None


def selection(graph, sub, op, made, attrs, product):
    ids = op.inputs[2]
    if joined := Edges(made, graph, sub).maker(ids, "CONCATENATION"):
        ids = joined.inputs[0]
    k = int(sub.tensors[ids].shape[-1])
    n = attrs["num_experts"] - (attrs["num_active_experts"] - k)
    choice = Choice(made, ids, n, graph, sub)
    if choice.real != n:
        if product is None:
            raise Refused("The padded router needs a single projection.")
        matrix = graph.matrix(sub, product)
        fill = slice(choice.real, n)
        if (matrix.bits != 8 or matrix.block or matrix.bias is not None or matrix.rows not in (n, n + 4)
                or matrix.codes[fill].any() or not np.all(matrix.scales[fill] == 1)):
            raise Refused("Use zero router rows with scale one for the unused experts.")
    choice.cut = None
    if product is not None and sub.tensors[product.inputs[1]].shape[0] == n + 4:
        choice.cut = choice.gate(product, sub.operators)
        matrix = graph.matrix(sub, product)
        if (matrix.bits != 8 or matrix.block or matrix.bias is not None or matrix.scales.shape != (n + 4, 1)
                or matrix.codes[-3:].any() or not np.all(matrix.scales[-3:] == 1)):
            raise Refused("Give the joined router one INT8 scale per row and three zero rows with scale one.")
    return choice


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
            valid &= (shape[-1] > 0 and width % shape[-1] == 0 and width // shape[-1] in (32, 64, 128, width)
                      if j % 2 else shape[-1] == width)
        if not valid:
            raise Refused("The stored expert weights have the wrong sizes.")
        if t.type == TYPE.INT4:
            shape = (*shape[:-1], shape[-1] // 2)
        dtype = {TYPE.FLOAT32: "<f4", TYPE.FLOAT16: "<f2"}.get(t.type, "i1")
        values.append(data.view(dtype).reshape(shape))
    return a, values


def router_source(graph, sub, i, made):
    """Look through the router's changes of shape without crossing a change of precision."""
    seen = set()
    while i not in seen and (op := made.get(i)) and graph.name(op) in ("RESHAPE", "SQUEEZE", "EXPAND_DIMS", "CAST"):
        seen.add(i)
        x = op.inputs[0]
        if sub.tensors[x].type != sub.tensors[i].type:
            break
        i = x
    return i


def operands(graph, sub, op, made):
    x, y = (router_source(graph, sub, i, made) for i in op.inputs)
    return (x, y) if x in made else (y, x)


def router_bias(graph, sub, top, made, count):
    """Only the scores feeding the choice carry the correction."""
    scores = top.scores if isinstance(top, Choice) else top.inputs[0] if top and graph.name(top) == "TOPK_V2" else None
    rank = made.get(router_source(graph, sub, scores, made)) if scores is not None else None
    if not rank or graph.name(rank) != "ADD":
        if getattr(graph.file, "blocks", ""):
            raise Refused("Add the expert correction before the choice.")
        return None
    _, i = operands(graph, sub, rank, made)
    bias = sub.tensors[i]
    if i in made or graph.stored(bias) is None or bias.type != TYPE.FLOAT32 or np.prod(bias.shape) != count:
        raise Refused("Give each expert a constant 32-bit correction.")
    return graph.constant(bias)


def prompt_weight(graph):
    for name in graph.signatures:
        if name != "decode":
            sub = graph.subgraph(name)
            for op in sub.operators:
                if is_moe(graph, op):
                    return float(constants(graph, sub, op)[1][-1].flat[0])
    return None


def scheduled_factor(graph, sub, op, made, arrays, inside):
    """Separate the routing total from the squared ReLU multiplier."""
    shares = made[op.inputs[1]].inputs[0] if inside else op.inputs[1]
    share = made.get(router_source(graph, sub, shares, made))
    total = None
    if share and graph.name(share) == "MUL":
        x, i = operands(graph, sub, share, made)
        scalar = sub.tensors[i]
        share = made.get(x)
        if i in made or scalar.type != TYPE.FLOAT32 or np.prod(scalar.shape) != 1 or graph.stored(scalar) is None:
            raise Refused("Multiply the normalized shares by one constant.")
        total = float(graph.constant(scalar).item())
    if not share or graph.name(share) != "DIV":
        raise Refused("Apply the routing factor once and only to routed experts.")
    total, weight = routed(arrays[-1], inside, total, lambda: prompt_weight(graph), sub.tensors[op.inputs[-1]].name.decode())
    return total, recover(arrays[1], arrays[3], weight)


def fingerprints(graph, checked):
    """Cache hashes for shared expert buffers. Hash each signature's router codes, scales and bias separately.

    The rows of a router have to keep their order in every graph: a text can
    miss two experts that changed places, because it needs neither of them."""
    from .check_routing import scheduled_routing

    known, result = {}, {}
    for name in graph.signatures:
        sub = graph.subgraph(name)
        made = {i: op for op in sub.operators for i in op.outputs}
        dense_gates(graph, sub)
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
            # Squared ReLU uses one code tensor twice. It can link only the first scale table.
            tied = op.inputs[3] == op.inputs[5]
            if tied and tensors[1].shape != tensors[3].shape:
                raise Refused("Use the same block size for both scale tables of shared expert codes.")
            fields += [scaling(graph, sub, *op.inputs[i:i + 2]) for i in ((3, 3, 7) if tied else (3, 5, 7))]
            fields.append(tied)
            scheduled, bias = bool(getattr(graph.file, "blocks", "")), None
            if (product := router(graph, sub, op, made)) is not None:
                choice = None if scheduled else selection(graph, sub, op, made, attrs, product)
                if choice and choice.real != choice.n:
                    fields.append(choice.real)
                if choice and choice.correction is not None:
                    bias = graph.constant(sub.tensors[choice.correction])
                m = graph.matrix(sub, product)
                fields += [None if x is None else hashlib.sha256(np.ascontiguousarray(x)).digest() for x in (m.codes, m.scales, m.bias)]
            if scheduled:
                top, inside, gated = scheduled_routing(graph, sub, op, made, attrs)
                bias = router_bias(graph, sub, top, made, attrs["num_experts"] - inside)
            fields.append(None if bias is None else bias.tobytes())
            if scheduled:
                total, square = scheduled_factor(graph, sub, op, made, tensors, inside)
                fields[6] = inside, gated, total, square
                graph.file.release(*tensors)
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


def _product(x, matrix, exact):
    if not exact:
        return x @ matrix.T
    # Copied branches are compared between a prompt and decode.
    # Keep the same BLAS tile, with no special case for a single row: with loops for AVX2 every bit is then the same.
    pad = -len(x) % 16
    rows = np.pad(x, ((0, pad), (0, 0))) if pad else x
    blocks = rows.reshape(-1, 16, x.shape[1])
    return (matrix @ blocks.swapaxes(1, 2)).swapaxes(1, 2).reshape(len(rows), -1)[:len(x)]


def release(rows):
    if rows.nbytes > 64 << 20 and hasattr(rows._mmap, "madvise"):
        rows._mmap.madvise(mmap.MADV_DONTNEED)


def compute(program, op, have, threads, output=None):
    """Like the other quantized products of check_run, multiply in 32 bits.
    Group equal indices so all tokens using one expert share its unpacking."""
    attrs, tables = constants(program.graph, program.sub, op)
    gate, gs, up, us, down, ds, factors = tables
    file = program.graph.file
    if getattr(file, "blocks", ""):
        # Several prompts use one layer together. Drop its pages when the next layer starts.
        previous = getattr(file, "last_experts", None)
        if previous and previous[0].ctypes.data != gate.ctypes.data:
            file.release(*previous)
        file.last_experts = tables
    x, weights, ids = (have[i] for i in op.inputs[:3])
    h, f, k, n = options(attrs)
    if (weights.shape != ids.shape or ids.shape != (*x.shape[:-1], k) or x.shape[-1] != h
            or ids.dtype != np.int32 or ids.min() < 0 or ids.max() >= n):
        raise Refused("The router has to give each token valid expert indices and weights.")
    check = getattr(program, "check_range", None)
    if check:
        check("the expert input", x)
    act = ACTIVATIONS[attrs["activation"]]
    exact = output is None and not getattr(program, "reference", False)
    result = np.zeros_like(x[0]) if output is None else output
    limit = 4096

    def selected(job):
        e, indices, matrices = job
        tokens, places = divmod(indices, k)
        inputs = x[0, tokens]
        a, b, c = matrices or (None, None, None)
        g = _product(inputs, unpack(gate, gs, e, inputs) if a is None else a, exact)
        hidden = act(g).astype("f4")
        if check:
            check(f"the gate of expert {e}", g, hidden)
        del g
        u = _product(inputs, unpack(up, us, e, inputs) if b is None else b, exact)
        hidden *= u
        if check:
            check(f"the product in expert {e}", u, hidden)
        del u
        values = _product(hidden, unpack(down, ds, e, hidden) if c is None else c, exact)
        if check:
            check(f"the down projection in expert {e}", values)
        coefficient = weights[0, tokens, places] * factors.flat[e]
        values *= coefficient[:, None]
        return tokens, values

    def batches(choices):
        counts = np.bincount(choices.ravel(), minlength=n)
        order = np.argsort(choices, axis=None, kind="stable")
        groups = np.split(order, counts.cumsum()[:-1])
        # Parallelize over experts, or over tokens of a very busy expert.
        # Only the latter needs to keep its matrices across batches.
        jobs = []
        for e in np.flatnonzero(counts):
            if counts[e] <= limit:
                jobs.append((e, groups[e], None))
                if len(jobs) == threads:
                    yield jobs
                    jobs = []
                continue
            if jobs:
                yield jobs
                jobs = []
            width = np.empty((0, h), "f4")
            matrices = unpack(gate, gs, e, width), unpack(up, us, e, width), unpack(down, ds, e, np.empty((0, f), "f4"))
            for start in range(0, counts[e], limit * threads):
                yield [(e, groups[e][i:i + limit], matrices) for i in range(start, min(start + limit * threads, counts[e]), limit)]
            del matrices
        if jobs:
            yield jobs

    with ThreadPoolExecutor(threads) as pool:
        # Keep the comparison in expert order, independent of the number of threads.
        for jobs in batches(ids[0]):
            for tokens, values in pool.map(selected, jobs):
                if (np.diff(tokens) == 0).any():
                    np.add.at(result, tokens, values)
                else:
                    result[tokens] += values
            del jobs
            if output is not None:
                release(x)
                release(output)
    if check:
        check("the sum of the experts", result)
    return result[None] if output is None else result

"""Turn positioned RGB cells into text embeddings."""

import numpy as np

from . import operators, pack, quantize, textures
from .errors import Refused
from .graph import BOOL, INT32, OP, SIDE_BY_SIDE, Model, filled, frequencies, single, tfl
from .pixtral import CONV, MERGE, PROJECTOR, TOWER
from .record import Matrix

LARGEST_MAP = 1 << 26  # numbers in one map of attention, 256 MB in 32 bits
TILES = "picture_tiles.small"
TINY = "picture_tiles.tiny"
TILED = {TILES, TINY}
MAP_LIMITS = {TINY: 3 << 20, TILES: 12 << 20, "picture_parts.few": 112 << 20, "picture_parts.many": 28 << 20}
JOINED = "feed_forward.gate_up.weight"


def patch_filter(c, kernel):
    """Fold RGB normalization into a filter for one patch or a whole cell."""
    p, d = c.patch, c.hidden
    kernel = kernel.transpose(0, 2, 3, 1)
    scale = .5 / np.array(c.std)
    shift = (.5 - np.array(c.mean)) / c.std
    bias = (kernel * shift).sum((1, 2, 3))
    if "picture_patches.one_filter" in c.forms:
        return (kernel * scale).astype("f4").reshape(d, -1), bias.astype("f4")
    blocks = np.zeros((2, 2, d, 2, p, 2, p, 3), "f4")
    for row, col in np.ndindex(2, 2):
        blocks[row, col, :, row, :, col] = kernel * scale
    return blocks.reshape(4*d, c.pixels), np.tile(bias, 4).astype("f4")


def patches(g, c, images, name, bias):
    """Keep the four patches of each cell in reading order."""
    if "picture_patches.one_filter" in c.forms:
        p = c.patch
        rows = g.reshape(images, [2*c.cells, p, 2, 3*p])
        images = g.reshape(g.transpose(rows, [0, 2, 1, 3]), [1, 4*c.cells, 3*p*p])
    # Keep the bias outside the product for GPUs that read a fused bias wrongly.
    first = g.add(linear(g, images, name, len(bias)), g.constant(bias, [1, 1, len(bias)]))
    return g.reshape(first, [1, 4*c.cells, c.hidden])


def merged(weight):
    # The checkpoint's unfold varies patch first, then channel.
    d = len(weight)
    return weight.reshape(d, d, 4).transpose(0, 2, 1).reshape(d, 4*d)


def pixtral_matrix(c, weights, name):
    last = TOWER + f"transformer.layers.{c.layers - 1}.feed_forward."
    if name.endswith(JOINED):
        prefix = name.removesuffix("gate_up.weight")
        return np.vstack([pixtral_matrix(c, weights, prefix + part + "_proj.weight") for part in ("gate", "up")])
    x = weights[name]
    if name == CONV:
        return patch_filter(c, x)[0]
    if c.up_divisor != 1:
        if name == last + "up_proj.weight":
            return x / c.up_divisor
        if name == last + "down_proj.weight":
            return x * (c.up_divisor / c.divisor)
    if c.divisor != 1 and name.endswith(("attention.o_proj.weight", "feed_forward.down_proj.weight")):
        return x / c.divisor
    if name == MERGE:
        return merged(x)
    if name.endswith(".q_proj.weight"):
        return x * np.float32(c.head ** -.5)
    return x


class Projection(Matrix):
    """Read one matrix for its scales and again when the packer asks for its bytes."""

    def __init__(self, c, name, shape, weights, bits, matrix):
        self.c, self.name, self.shape, self.weights, self.bits, self.matrix = c, name, tuple(shape), weights, bits, matrix
        self.scale_bits = 32 if bits == 8 else 0
        self.steps = None

    def values(self):
        return self.matrix(self.c, self.weights, self.name)

    def scales(self, start, count):
        if self.steps is None:
            self.steps = quantize.row_scales(self.values())
            if not np.isfinite(self.steps).all():
                raise Refused(f"Check the scale of {self.name}.")
        return self.steps[start:start + count].tobytes()

    def codes(self, start, count):
        x = self.values()[start:start + count]
        if self.bits == 8:
            return quantize.signed_codes(x, self.steps[start:start + count], 8, 0).tobytes()
        with np.errstate(over="ignore"):
            half = x.astype("<f2")
        if not np.isfinite(half).all():
            raise Refused(f"The values of {self.name} do not fit in half precision.")
        return half.tobytes()


class Bound(pack.Binder):
    def bind(self, graph, tensor, name):
        # Widen once. A hybrid CPU product would round the activations too.
        if self.matrices[name].bits == 8:
            tensor = self.widened(graph, tensor, name, version=5)
        super().bind(graph, tensor, name)


def signed(g, inputs, outputs):
    for name, i in (inputs | outputs).items():
        g.sub.tensors[i].name = name
    g.model.signature(g, inputs, outputs)
    # A broadcast constant needs all its leading axes on a GPU.
    for op in g.sub.operators:
        if g.model.schema.operatorCodes[op.opcodeIndex].builtinCode in SIDE_BY_SIDE:
            rank = len(g.shapes[op.outputs[0]])
            # A choice takes a single number, whatever the rank of its result.
            single = op.inputs[1:] if g.model.schema.operatorCodes[op.opcodeIndex].builtinCode == OP.SELECT_V2 else []
            if any(g.sub.tensors[i].buffer and len(g.shapes[i]) != rank and not (i in single and tuple(g.shapes[i]) in ((), (1,))) for i in op.inputs):
                raise Refused("A picture constant has the wrong rank for its result.")
    return g


def bound(graphs, c, weights, bits, matrix):
    """The graphs of one model. A matrix that several of them use is stored once."""
    matrices = {name: Projection(c, name, g.shapes[i], weights, bits, matrix) for g in graphs for name, i in g.weights.items()}
    return Bound(graphs[0].model.serialize(), matrices, inline=True)


def norm(g, x, gain, eps):
    return rms(g, x, gain, eps, 1)


def state_norm(g, x, gain, eps, divisor):
    if divisor == 1:
        return norm(g, x, gain, eps)
    return rms(g, x, gain, eps, divisor)


def rms(g, x, gain, eps, divisor):
    width = g.shapes[x][-1]
    # Keep one RMS operator. Its decomposition works on the sum when
    # scaling would make the epsilon beside the mean disappear. Only
    # constants participate in the corresponding gain adjustment.
    summed = divisor != 1
    # Even a row of zeros at a Pixtral line mark needs a finite inverse.
    small = max(eps * width / divisor**2, 2.**-24) if summed else eps

    def body(b, a, row):
        total = b.op(OP.SUM if summed else OP.MEAN, [b.multiply(a, a), b.integers([2])], b.shapes[a][:2] + [1],
                     options=filled(tfl.ReducerOptionsT(), keepDims=True))
        inverse = b.each(OP.RSQRT, b.add(total, b.number(small, [1, 1, 1])))
        if summed:
            row = b.multiply(row, b.number(width**.5, [1]))
        return [b.multiply(b.multiply(a, inverse), row)]

    w = g.constant(gain, [width])
    return g.composite("odml.rms_norm", [x, w], [g.shapes[x]], {"epsilon": single(small / width if summed else eps)}, body)[0]


def linear(g, x, name, width):
    return g.linear(x, g.weight(name, [width, g.shapes[x][-1]]))


def integer(g, value):
    return g.constant(value, [1, 1], INT32)


def angles(g, c, x, y):
    rates = frequencies(c.theta, c.head)

    # A GPU reads the axes of a constant from the last one and those of a result from the first one. With four axes both ways agree.
    def phases(position, offsets, rate):
        cell = g.reshape(g.multiply(position, integer(g, 2)), [1, 1, c.cells, 1])
        delta = g.constant(offsets, [1, 1, 1, 4], INT32)
        places = g.op(OP.ADD, [cell, delta], [1, 1, c.cells, 4], INT32)
        pixels = g.cast(g.reshape(places, [1, 1, 4*c.cells, 1]))
        return g.op(OP.MUL, [pixels, g.constant(rate, [1, 1, 1, len(rate)])], [1, 1, 4*c.cells, len(rate)])

    rows = phases(y, [0, 0, 1, 1], rates[::2])
    columns = phases(x, [0, 1, 0, 1], rates[1::2])
    angle = g.concat([rows, columns] * 2, 3)
    return waves(g, c, g.each(OP.COS, angle), g.each(OP.SIN, angle))


def waves(g, c, cos, sin):
    shared = "picture_rotation.shared" in c.forms
    if shared:
        signs = np.repeat([-1, 1], c.head // 2)
        sin = g.multiply(sin, g.constant(signs, [1, 1, 1, c.head]))
    return cos, sin, shared


def rotate(g, x, cos, sin, shared=False):
    size = g.shapes[x][:3] + [g.shapes[x][-1] // 2]
    first = g.slice(x, [0, 0, 0, 0], size)
    last = g.slice(x, [0, 0, 0, size[-1]], size)
    if not shared:
        last = g.multiply(last, g.number(-1, [1]*4))
    shift = g.concat([last, first], 3)
    return g.add(g.multiply(x, cos), g.multiply(shift, sin))


def padding(g, c, x):
    missing = g.op(OP.EQUAL, [x, integer(g, -1)], [1, c.cells], BOOL)
    bias = g.multiply(g.cast(missing), g.number(-10000, [1, 1]))
    each = g.concat([g.reshape(bias, [1, c.cells, 1])] * 4, 2)
    if "picture_mask.in_scores" in c.forms:
        n = 4*c.cells
        column = g.reshape(each, [1, 1, n, 1])
        key = g.concat([column, g.constant(np.zeros(3*n, "f4"), [1, 1, n, 3])], 3)
        query = np.zeros((1, c.heads, n, 4), "f4")
        query[..., 0] = 1
        if c.heads > 1:
            key = g.concat([key] * c.heads, 1)
        return g.constant(query, query.shape), key
    return g.reshape(each, [1, 1, 1, 4*c.cells])


def map_rows(heads, patches, forms=()):
    """Balance the parts after allowing for whole rows in each map."""
    for form, limit in MAP_LIMITS.items():
        if form in forms:
            capacity = max(1, limit // (heads * patches))
            if form in TILED:
                capacity = min(capacity, 256, max(1, patches // 4))
            parts = -(-patches // capacity)
            return -(-patches // parts)
    return -(-patches // -(-heads * patches**2 // LARGEST_MAP))


def patch_shape(c):
    if "picture_patches.one_filter" in c.forms:
        return c.hidden, c.pixels // 4
    return 4*c.hidden, c.pixels


def mask_constants(c):
    # The query suffix and the zeros beside the key bias.
    return 4*c.cells*(4*c.heads + 3) if "picture_mask.in_scores" in c.forms else 0


def workspace(c, scores, vectors, *other):
    """Count live numbers including the two maps, phases and key mask."""
    n = 4*c.cells
    mask = n
    if map_heads(c) < c.heads:
        # Keep the full q, k and v until the last group, its slices and prior results.
        vectors = max(vectors, 7)
    attention = 2*scores + vectors*n*c.hidden
    if "picture_mask.in_scores" in c.forms:
        mask = 4*c.heads*n
        attention += 2*mask
    if "picture_patches.one_filter" in c.forms:
        other = (*other, 2*c.cells*c.pixels)
    return 2*n*c.head + mask + max(attention, *other)


def pieces(g, x, rows, axis=1):
    """Make each slice just before its products, including a short last slice."""
    shape = g.shapes[x]
    n = shape[axis]
    if rows >= n:
        yield x
        return
    for i in range(0, n, rows):
        start, size = [0]*len(shape), shape.copy()
        start[axis], size[axis] = i, min(rows, n-i)
        yield g.slice(x, start, size)


def in_parts(g, x, rows, apply, axis=2):
    """Join the results in input order. Attention cuts queries only."""
    parts = [apply(piece) for piece in pieces(g, x, rows, axis)]
    return g.concat(parts, axis) if len(parts) > 1 else parts[0]


def grouped(g, heads, apply, *tensors):
    """Cut the same heads out of every operand, in window and head order."""
    groups = zip(*(pieces(g, t, heads, 1) for t in tensors), strict=True)
    parts = [apply(*group) for group in groups]
    return g.concat(parts, 1) if len(parts) > 1 else parts[0]


def map_heads(c):
    """All heads in one product. A software driver refuses the texture of such a tall one, but the GPUs that ran these encoders read their pages right.
    The document encoders and those of MiniCPM cut their heads into groups."""
    return c.heads


def attend(g, c, q, k, v, mask, heads):
    """Split independent heads before cutting queries. A mask broadcasts across groups."""
    if isinstance(mask, tuple):
        q, k = g.concat([q, mask[0]], 3), g.concat([k, mask[1]], 3)
        mask = None
    n = g.shapes[q][2]
    rows = map_rows(g.shapes[q][0] * heads, n, c.forms)

    def group(q, k, v):
        # A very large Pixtral page can exceed the limit even at one head.
        # Concatenate its scores before the single softmax over all keys.
        block = 4*textures.LIMIT
        keys = list(pieces(g, k, block, 2))
        values = list(pieces(g, v, block, 2))

        def attended(part):
            parts = [g.product(part, key) for key in keys]
            scores = parts[0] if len(parts) == 1 else g.concat(parts, 3)
            probs = g.softmax(scores if mask is None else g.add(scores, mask))
            total = None
            for p, value in zip(pieces(g, probs, block, 3), values, strict=True):
                result = g.op(OP.BATCH_MATMUL, [p, value], g.shapes[part][:-1] + [c.head], options=tfl.BatchMatMulOptionsT())
                total = result if total is None else g.add(total, result)
            return total

        return in_parts(g, q, rows, attended)

    return grouped(g, heads, group, q, k, v)


def attended_rows(g, c, q, k, v, mask):
    out = attend(g, c, q, k, v, mask, map_heads(c))
    return g.reshape(operators.time_first(g, out), [1, 4*c.cells, c.hidden])


def attention(g, c, x, layer, phases, mask):

    def project(name):
        y = linear(g, x, layer + "attention." + name + "_proj.weight", c.hidden)
        y = operators.heads_first(g, y, c.head)
        if name != "v":
            y = rotate(g, y, *phases)
        return y

    q, k, v = map(project, "qkv")
    return linear(g, attended_rows(g, c, q, k, v, mask), layer + "attention.o_proj.weight", c.hidden)


def flags(g, stride, length, slots):
    indices = g.constant(np.arange(slots), [1, slots], INT32)

    def equal(x, y):
        return g.op(OP.EQUAL, [x, y], [1, slots], BOOL)

    diff = g.subtract(indices, length)
    sign = g.op(OP.SIGN, [diff], [1, slots], INT32, tfl.SignOptionsT())
    mask = equal(sign, integer(g, -1))
    number = g.add(indices, integer(g, 1))
    column = g.op(OP.FLOOR_MOD, [number, stride], [1, slots], INT32)
    mark = g.op(OP.LOGICAL_AND, [equal(column, integer(g, 0)), mask], [1, slots], BOOL)
    end = g.cast(equal(number, length))
    return mask, g.subtract(g.cast(mark), end), end


def arrange(g, c, patches, x, y):
    """Give each cell its own destination. The negative indices of unused cells select nothing."""
    def extent(axis, extra):
        top = g.op(OP.REDUCE_MAX, [axis, g.integers([1])], [1, 1], INT32, filled(tfl.ReducerOptionsT(), keepDims=True))
        return g.add(top, integer(g, extra))

    k, n, width = c.slots, c.cells, 4*c.hidden
    stride = extent(x, 2)
    target = g.add(g.multiply(y, stride), x)
    rows = None
    step = min(4*textures.LIMIT, (2**29 - 1)//k)
    for places, part in zip(pieces(g, target, step), pieces(g, patches, 4*step), strict=True):
        count = g.shapes[places][1]
        route = g.op(OP.ONE_HOT, [places, g.constant(k, [], INT32), g.number(1 / c.route), g.number(0)], [1, count, k],
                     options=filled(tfl.OneHotOptionsT(), axis=-1))
        selected = g.op(OP.BATCH_MATMUL, [g.reshape(route, [1, 1, count, k]), g.reshape(part, [1, 1, count, width])],
                        [1, 1, k, width], options=filled(tfl.BatchMatMulOptionsT(), adjX=True))
        rows = selected if rows is None else g.add(rows, selected)
    rows = g.reshape(rows, [1, k, width])
    mask, line, end = flags(g, stride, g.multiply(stride, extent(y, 1)), k)
    return rows, mask, line, end


def encoder(c, weights, marks):
    model = Model()
    graphs = [one_size(model.graph(name), size, weights, marks) for name, size in c.graphs()]
    return bound(graphs, c, weights, c.bits, pixtral_matrix)


def one_size(g, c, weights, marks):
    images = g.tensor([1, c.slots, c.pixels], name="images")
    xy = g.tensor([1, c.slots, 2], INT32, "positions_xy")
    cells, mask, line, end = tower(g, c, weights, images, xy)
    features = project(g, c, weights, cells, line, end, marks)
    # The runtime selects by the penultimate dimension of features.
    # In a set of sizes it must count cells here, including on a tall picture.
    if g.sub.name != "serving_default":
        features = g.reshape(features, [1, 2, c.cells, c.text])
    return signed(g, {"images": images, "positions_xy": xy}, {"features": features, "mask": mask})


def tower(g, c, weights, images, xy):
    x, y = (g.reshape(g.slice(xy, [0, 0, i], [1, c.cells, 1]), [1, c.cells]) for i in range(2))
    phases, mask = angles(g, c, x, y), padding(g, c, x)
    pixels = g.slice(images, [0, 0, 0], [1, c.cells, c.pixels])
    bias = patch_filter(c, weights[CONV])[1]
    first = patches(g, c, pixels, CONV, bias)
    initial = weights[TOWER + "ln_pre.weight"]
    state = norm(g, first, initial if c.divisor == 1 else initial / c.divisor, c.epsilon)
    for i in range(c.layers):
        layer = TOWER + f"transformer.layers.{i}."
        a = state_norm(g, state, weights[layer + "attention_norm.weight"], c.epsilon, c.divisor)
        state = g.add(state, attention(g, c, a, layer, phases, mask))
        a = state_norm(g, state, weights[layer + "ffn_norm.weight"], c.epsilon, c.divisor)
        state = g.add(state, feed_forward(g, c, a, layer))
    return arrange(g, c, state, x, y)


def feed_forward(g, c, a, layer):
    mlp = layer + "feed_forward."

    def rows(x):
        if "picture_feed_forward.joined" in c.forms:
            product = operators.swiglu(g, linear(g, x, layer + JOINED, 2*c.inner))
        else:
            gate, up = (linear(g, x, mlp + name + "_proj.weight", c.inner) for name in ("gate", "up"))
            product = g.multiply(operators.activated(g, gate, "silu"), up)
        return linear(g, product, mlp + "down_proj.weight", c.hidden)

    if not TILED.intersection(c.forms):
        return rows(a)
    # Each part reads the same matrices. Join only the narrow outputs.
    return in_parts(g, a, c.cells, rows, 1)


def project(g, c, weights, cells, line, end, marks):
    k, d = c.slots, c.hidden
    patches = state_norm(g, g.reshape(cells, [1, 4*k, d]), weights[PROJECTOR + "norm.weight"], c.projector_eps, c.divisor * c.route)
    merged = linear(g, g.reshape(patches, [1, k, 4*d]), MERGE, d)
    hidden = linear(g, merged, PROJECTOR + "linear_1.weight", c.text)
    result = linear(g, operators.activated(g, hidden, "gelu"), PROJECTOR + "linear_2.weight", c.text)
    # A mark has four zero patch vectors, so the biasless projector gives it zero.
    for flag, vector in zip((line, end), marks):
        row = g.op(OP.MUL, [g.reshape(flag, [1, k, 1]), g.constant(vector, [1, 1, c.text])], [1, k, c.text])
        result = g.add(result, row)
    return result


def output_rows(cells, text, signature):
    """Ask the runtime to count the mask. Without this section it takes one vector per cell and cuts off the picture."""
    model = Model()
    # The runtime copies the used rows into one buffer for any size.
    g = model.graph(signature)
    x = g.tensor([1, 2, cells, text], name="args_0")
    rows = g.reshape(x, [1, 2*cells, text])
    signed(g, {"args_0": x}, {"output_0": rows})
    return model.serialize()

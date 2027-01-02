"""Recognize the same Pixtral weights on either side of the encoder boundary."""

import numpy as np

from .check_file import KIND, TYPE
from .errors import Refused

ENCODER = "tf_lite_vision_encoder"
ADAPTER = "tf_lite_vision_adapter"
DEFAULT = "serving_default"


def moved(old, new):
    """Leave other helpers to the byte comparison."""
    def pair(file):
        return {g.model_type: g for g in file.helpers if g.model_type in (ENCODER, ADAPTER)}

    a, b = pair(old), pair(new)
    if len(a) != 2 or len(b) != 2:
        return ()
    try:
        if split(b):
            a, b = b, a
        if split(a) and not split(b) and equivalent(a, b):
            return ENCODER, ADAPTER
    except (ImportError, AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError, Refused):
        pass
    return ()


def split(pair):
    return DEFAULT in pair[ADAPTER].signatures and any(
        pair[ADAPTER].name(op) == "FULLY_CONNECTED" for op in pair[ADAPTER].subgraph(DEFAULT).operators)


def matrices(graph, name):
    """The stored weight of each product, in execution order, whether or not the graph widens it first."""
    sub = graph.subgraph(name)
    stored = {op.outputs[0]: sub.tensors[op.inputs[0]] for op in sub.operators if graph.name(op) == "DEQUANTIZE"}
    return [stored.get(op.inputs[1], sub.tensors[op.inputs[1]]) for op in sub.operators if graph.name(op) == "FULLY_CONNECTED"]


def same_matrix(a, x, b, y):
    if x.name != y.name or not np.array_equal(x.shape, y.shape):
        return False
    if y.type == TYPE.INT8:
        q = y.quantization
        if q.quantizedDimension or len(q.scale) != y.shape[0] or np.any(q.zeroPoint) or not np.all(q.scale > 0):
            return False
    if x.type == y.type:
        if x.type == TYPE.INT8 and not np.array_equal(x.quantization.scale, y.quantization.scale):
            return False
        return np.array_equal(a.stored(x), b.stored(y))
    if x.type != TYPE.FLOAT16 or y.type != TYPE.INT8 or not x.name.startswith(b"multi_modal_projector."):
        return False
    # The checkpoint can have more digits than either file. Allow the rounding interval of each.
    half = a.constant(x).reshape(x.shape)
    codes = b.constant(y).reshape(y.shape)
    step = y.quantization.scale[:, None]
    for i in range(0, len(half), 256):
        block = slice(i, i+256)
        values, scale = half[block], step[block]
        peak = np.maximum(np.abs(values).max(axis=1, keepdims=True).astype("f4"), 1e-9)
        if not np.allclose(scale*127, peak, rtol=.0005, atol=3e-8):
            return False
        delta = np.abs(values - codes[block]*scale)
        if not (delta <= .5001*scale + .00049*np.abs(values.astype("f4")) + 3e-8).all():
            return False
    return True


def constants(graph, name):
    """Bias, gains, angles and marks keep their full precision."""
    sub = graph.subgraph(name)
    for op in sub.operators:
        if graph.name(op) == "odml.rms_norm":
            yield bytes(op.builtinOptions2.compositeAttributes)
        for i in op.inputs:
            if i >= 0:
                t = sub.tensors[i]
                if t.buffer and t.type == TYPE.FLOAT32:
                    yield tuple(t.shape), bytes(graph.stored(t))


def projected(adapter, joined, features):
    """Apply the three rounded products to the patches from the separate tower."""
    from flatbuffers import flexbuffers
    from .check_pictures import normalize
    from .graph import erf

    sub = adapter.subgraph(DEFAULT)
    norm, = [op for op in sub.operators if adapter.name(op) == "odml.rms_norm"]
    gain = adapter.constant(sub.tensors[norm.inputs[1]])
    eps = flexbuffers.Loads(bytearray(norm.builtinOptions2.compositeAttributes))["epsilon"]
    x = normalize(features.reshape(-1, len(gain)).astype("f8"), gain, eps).reshape(len(features), -1)
    for i, t in enumerate(matrices(joined, next(iter(joined.signatures)))[-3:]):
        matrix = joined.constant(t).reshape(t.shape) * t.quantization.scale[:, None]
        x = x @ matrix.T
        if i == 1:
            x *= .5 * (1 + erf(x / np.sqrt(2)))
    return x


def section(graph):
    end, = [end for kind, name, _, end in graph.file.sections if kind == KIND.TFLiteModel and name == graph.model_type]
    return memoryview(graph.file.bytes[graph.begin:end])


def runner(graph):
    from ai_edge_litert.interpreter import Interpreter

    content = bytes(section(graph))
    if graph.external:
        from . import outside_weights
        from .container import Container
        from .fields import open_graph

        box = Container(graph.file.path)
        part, = [s for s in box.sections if s.kind == "TFLiteModel" and s.model_type == graph.model_type]
        content = outside_weights.joined(open_graph(box, part), exact=True)
    return Interpreter(model_content=content, num_threads=1)


def sample(encode, count, pixels, height, width):
    n = height * width
    images = np.zeros((1, 2*count, pixels), "f4")
    images[0, :n] = np.random.default_rng(n).uniform(-1, 1, (n, pixels))
    xy = np.full((1, 2*count, 2), -1, "i4")
    xy[0, :n] = np.indices((height, width))[::-1].reshape(2, n).T
    return encode(images=images, positions_xy=xy)


def equivalent(before, after):
    """Check all the products, then compare the mask and final vectors on a column and a rectangle."""
    from .picture_graph import output_rows

    tower, adapter, joined = before[ENCODER], before[ADAPTER], after[ENCODER]
    if set(tower.signatures) != {DEFAULT} or set(adapter.signatures) != {DEFAULT}:
        return False
    inputs, _ = tower.ports(DEFAULT)
    _, slots, pixels = map(int, tower.subgraph(DEFAULT).tensors[inputs["images"]].shape)
    text = int(adapter.subgraph(DEFAULT).tensors[adapter.ports(DEFAULT)[1]["output_0"]].shape[-1])
    if not joined.signatures or slots % 2:
        return False
    counts = [slots//2] if list(joined.signatures) == [DEFAULT] else [int(name.removeprefix("vision_")) for name in joined.signatures]
    if counts != sorted(set(counts)) or counts[0] < 1 or 2*counts[-1] != slots:
        return False
    if section(after[ADAPTER]) != output_rows(counts[-1], text, list(joined.signatures)[-1]):
        return False
    weights = [(g, t) for g in (tower, adapter) for t in matrices(g, DEFAULT)]
    if not weights or weights[0][1].name != b"vision_tower.patch_conv.weight":
        return False
    fixed = [item for g in (tower, adapter) for item in constants(g, DEFAULT)]
    rounded = False
    shared = None
    for name, count in zip(joined.signatures, counts):
        if name != (DEFAULT if len(counts) == 1 else f"vision_{count}"):
            return False
        inputs, outputs = joined.ports(name)
        ports = joined.subgraph(name).tensors
        shape = (1, 2*count, text) if name == DEFAULT else (1, 2, count, text)
        if tuple(ports[outputs["features"]].shape) != shape or tuple(ports[outputs["mask"]].shape) != (1, 2*count):
            return False
        if tuple(ports[inputs["images"]].shape) != (1, 2*count, pixels) or tuple(ports[inputs["positions_xy"]].shape) != (1, 2*count, 2):
            return False
        if list(constants(joined, name)) != fixed:
            return False
        if any(getattr(op.builtinOptions, "asymmetricQuantizeInputs", False) for op in joined.subgraph(name).operators):
            return False  # this tool never asks for it, and a CPU would round otherwise than described
        found = matrices(joined, name)
        if shared is not None:
            if any(joined.place(x) != joined.place(y) or x.type != y.type or not np.array_equal(x.shape, y.shape)
                   or x.type == TYPE.INT8 and not np.array_equal(x.quantization.scale, y.quantization.scale)
                   for x, y in zip(shared, found, strict=True)):
                return False
            continue
        shared = found
        for (graph, old), new in zip(weights, found, strict=True):
            if not same_matrix(graph, old, joined, new):
                return False
            rounded |= old.type != new.type

    return samples(tower, adapter, joined, counts, pixels, text, rounded)


def samples(tower, adapter, joined, counts, pixels, text, rounded):
    from .check_pictures import error

    slots = 2*counts[-1]
    # Keep only one tower in memory.
    cases = {(min(n, 3), 1) for n in counts} | {(2, 3) for n in counts if n >= 6}
    encode, project = runner(tower).get_signature_runner(), runner(adapter).get_signature_runner()
    expected = {}
    for h, w in cases:
        got = sample(encode, slots//2, pixels, h, w)
        rows = project(args_0=got["features"])["output_0"]
        length = h*(w+1)
        if not np.array_equal(got["mask"], np.arange(slots)[None] < length):
            return False
        expected[h, w] = rows[0, :length].copy()
        if rounded:
            live = np.arange(length) % (w+1) != w
            patches = got["features"][0, :length, :-2][live]
            expected[h, w][live] = projected(adapter, joined, patches)
    del encode, project
    model = runner(joined)
    for name, count in zip(joined.signatures, counts):
        encode = model.get_signature_runner(name)
        for (h, w), want in expected.items():
            if h*w > count:
                continue
            got = sample(encode, count, pixels, h, w)
            if not np.array_equal(got["mask"], np.arange(2*count)[None] < len(want)):
                return False
            rows = got["features"].reshape(2*count, text)
            if rows[len(want):].any() or not np.array_equal(rows[w:len(want):w+1], want[w::w+1]):
                return False
            if not error(rows[:len(want)], want) < .001:
                return False
    return True

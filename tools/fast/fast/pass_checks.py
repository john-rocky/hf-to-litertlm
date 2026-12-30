"""Find the products and gains of a one-part layer, including visits without a cache."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np

from .check_file import File, Line
from .passes import FULL, LINEAR


COPIED = {"norm", "filter", "out_norm", "update_bias"}  # rows that come straight out of the checkpoint


def same(name, stored, x):
    """A copied row is exact. A computed one may end differently, because the file can come from another processor."""
    from .check_spread import computed_alike

    stored, x = np.ravel(stored), np.ravel(x)
    return stored.tobytes() == x.tobytes() or name.rpartition(".")[2] not in COPIED and stored.shape == x.shape and computed_alike(x, stored)


def products(graph, signature="decode"):
    sub = graph.subgraph(signature)
    return {sub.tensors[o.inputs[1]].name.decode(): graph.matrix(sub, o) for o in sub.operators
            if graph.name(o) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP")}


class Stored:
    """Expose the bytes that were read back, in the order used by report.weights_hash."""
    def __init__(self, m):
        self.shape, self.bits, self.block = (m.rows, m.columns), m.bits, m.block
        self.scale_bits = m.raw_scales.itemsize * 8
        self.m = m

    def codes(self, start, count):
        return self.m.codes[start:start+count].tobytes()

    def scales(self, start, count):
        return self.m.raw_scales.reshape(self.shape[0], -1)[start:start+count].tobytes()


def stored(path, matrices):
    from .condition import Row

    graph = File(path).decoder
    found = {name: Stored(m) for name, m in products(graph).items()}
    for t in graph.subgraph("decode").tensors:
        name = t.name.decode()
        if name in matrices and name not in found:
            x = graph.constant(t)
            found[name] = Row(x[::3] if name.endswith(".fade") else x)
    return found


class Rows:
    computed = True

    def __init__(self, w):
        self.w = w
        self.data = np.broadcast_to(np.float32(0), w.shape)

    def floats(self, first, stop):
        return self.w.rows(int(first), int(stop-first))


def right_states(graph, name, c):
    """The interpreter needs the old and new states of a visit at the same depth."""
    inputs, outputs = graph.ports(name)
    wanted, found = [], []
    for j, i in enumerate(c.order):
        if c.parts[i] == FULL:
            wanted.extend((f"kv_cache_k_{j}", f"kv_cache_v_{j}"))
        elif c.parts[i] == LINEAR:
            wanted.extend(c.states(j))
    for op in graph.subgraph(name).operators:
        kind = graph.name(op)
        if kind == "odml.cache_update":
            found.extend(zip(op.inputs[3:5], op.outputs))
        elif kind in ("odml.short_conv_step", "gated_delta_update"):
            found.append((op.inputs[1 if kind == "odml.short_conv_step" else 5], op.outputs[1]))
    return found == [(inputs.get(key), outputs.get(key)) for key in wanted]


def compare(file, original, threads, by_text):
    from .check_rounding import _compare

    graph, checked = file.decoder, set()
    stored = products(graph)
    if stored.keys() != original.weights.keys():
        return Line(False, "The products in the file differ from those of the original.")
    for name in graph.signatures:
        sub = graph.subgraph(name)
        if not right_states(graph, name, original.config):
            return Line(False, f"{name} does not read and write each visit's own states.")
        for key, m in products(graph, name).items():
            if key not in stored or m.identity != stored[key].identity:
                return Line(False, f"{name} has different weights or biases for {key}.")
        seen = set()
        for tensor in sub.tensors:
            key = tensor.name.decode()
            if key in original.vectors:
                seen.add(key)
                x = original.vectors[key].x
                actual = graph.stored(tensor).view("<f4")
                if key.endswith(".fade"):
                    # Check all three steps independently of the writer.
                    steps = actual.reshape(-1, 3)
                    if steps[:, 1:].any():
                        return Line(False, f"{key} in {name} must fade only on the first step.")
                    actual = steps[:, 0]
                    x = np.tile(x.ravel(), len(steps) // x.size)
                if not same(key, actual, x):
                    return Line(False, f"The numbers of {key} in {name} differ from the original.")
        if name == "decode" and seen != original.vectors.keys():
            return Line(False, "The reply graph lacks a gain or a bias.")
    with ThreadPoolExecutor(threads) as pool:
        for name, w in original.weights.items():
            m = copy(stored[name])
            if (pair := (id(w), m.identity)) in checked:
                continue
            checked.add(pair)
            bias = original.vectors.get(name + "_bias")
            if (bias is None) != (m.bias is None) or bias and not same(name + "_bias", m.bias, bias.x):
                return Line(False, f"The bias of {name} differs from the original.")
            m.bias = None
            fault, *_ = _compare("decode", [(name, Rows(w), None)], [m], pool, by_text and name != "embed")
            if fault:
                return Line(False, fault)
    return Line(True, f"{len(checked)} matrices agree with the original within rounding and {len(original.vectors)} rows of gains and biases agree",
                {"matrices": len(checked), "vectors": len(original.vectors)})


def parts(graph, original):
    stored = products(graph)
    for name in original.weights:
        if name != "embed":
            m = copy(stored[name])
            m.bias = None  # The reference adds the bias itself.
            yield name, [m], 0, m.rows


def middle(graph):
    outputs = [(int(k.split(".")[0]), m.identity) for k, m in products(graph).items() if k.endswith((".o", ".out"))]
    return outputs[len(outputs) // 2]


def relus(graph, sub):
    """A squared ReLU is the product of a fused ReLU with itself."""
    square = {op.inputs[0] for op in sub.operators if graph.name(op) == "MUL" and op.inputs[0] == op.inputs[1]}
    return {o.outputs[0] for o in sub.operators if graph.name(o) == "FULLY_CONNECTED"
            and o.builtinOptions.fusedActivationFunction == 1 and o.outputs[0] in square}

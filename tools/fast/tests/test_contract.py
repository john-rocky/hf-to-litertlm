"""contract.py finds each of its conditions in a graph that breaks it, and nothing in right graphs. No model, no download.

The graphs come from the writer, for a small model. Every case changes one thing in one signature. Hardly one of the changes of CASES can be
seen on a CPU, which runs the bodies of the operators. Those of RIGHT use what the conditions leave open, and break none."""
import functools
import inspect
import re
import sys
import unittest
from pathlib import Path

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast import contract  # noqa: E402
from fast.container import Source  # noqa: E402
from fast.contract import ATTENTION, FUSED, GATE, NORM, OTHER, PRODUCT, REFUSED, TURN, UNREAD, WRITE, WRONG  # noqa: E402
from fast.decoder import write_graph  # noqa: E402
from fast.graph import FLOAT32, INT32  # noqa: E402
from fast.graph import Model as ModelMaker  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.record import Config  # noqa: E402

OP, TYPE = tfl.BuiltinOperator, tfl.TensorType
NUMBERS = {TYPE.FLOAT32: "<f4", TYPE.FLOAT16: "<f2", TYPE.INT32: "<i4", TYPE.INT64: "<i8", TYPE.INT8: "i1", TYPE.BOOL: "?"}
SMALL = dict(layers=2, hidden=64, heads=8, kv_heads=2, head_dim=16, ffn=96, vocab=50, cache=40, theta=1e4, norm_eps=1e-5)
STRETCHED = dict(frequencies=tuple(1e4 ** (-i / 8) / (1 + i // 3) for i in range(8)), rope_gain=1.25)
FLOAT_MASK = {"form": "products", "prompt": {"mask": "float"}, "decode": {"mask": "float"}}
FORMS = {form: form for form in ("plain", "published", "max", "products", "rows")} | {"float mask": FLOAT_MASK}
CENTERED = dict(centered_norms=True)
CONFIGS = ({}, STRETCHED, dict(cache=4099), dict(cache=4099, **STRETCHED), dict(head_dim=24), dict(qk_norm="before"), dict(kv_heads=8), CENTERED)
KNOWN = {("plain", 4099): {("float_positions", WRONG)}}  # this form computes its angles with ordinary operators, so it is one for short contexts
LIVE, MASK, KEYS, VALUES = [1, 1, 1, 7], [1, 1, 1, 40], [1, 2, 40, 16], [1, 2, 16, 40]


@functools.cache
def written(form, config, prompt):
    return write_graph(Config(**SMALL | dict(config)), FORMS[form], (prompt,))


class Graph:
    """The graph of a signature, with ways to change it."""

    def __init__(self, form="max", signature="decode", prompt=4, **config):
        self.model = tfl.ModelT.InitFromPackedBuf(bytearray(written(form, tuple(config.items()), prompt)), 0)
        self.signature = next(s for s in self.model.signatureDefs if s.signatureKey == signature.encode())
        self.graph = self.model.subgraphs[self.signature.subgraphIndex]

    def breaks(self):
        builder = flatbuffers.Builder(1 << 20)
        builder.Finish(self.model.Pack(builder), b"TFL3")
        return contract.broken(Model(Source(bytes(builder.Output()))))

    def found(self):
        """{(condition, effect)}"""
        return {(b.check, b.effect) for b in self.breaks()}

    def port(self, name, rename=None, ports=None):
        port = next(p for p in ports or self.signature.inputs if p.name == name.encode())
        port.name = (rename or name).encode()
        return port.tensorIndex

    def all(self, kind):
        """The operators of a kind: the name of a composite, or the number of an ordinary operator."""
        codes = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in self.model.operatorCodes]
        kinds = [codes[o.opcodeIndex] if o.builtinOptions2 is None else o.builtinOptions2.name.decode() for o in self.graph.operators]
        return [o for o, k in zip(self.graph.operators, kinds) if k == kind]

    def first(self, kind):
        return self.all(kind)[0]

    def in_a_body(self):
        self.graph = self.model.subgraphs[self.first(GATE).builtinOptions2.decompositionSubgraphIndex]
        return self

    def tell(self, kind, **changes):
        """Changes attributes of the first operator of a kind. None takes one away."""
        options = self.first(kind).builtinOptions2
        new = flexbuffers.Loads(np.asarray(options.compositeAttributes, "u1").tobytes()) | changes
        options.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({k: v for k, v in new.items() if v is not None})), "u1")

    def change(self, kind, i, type=None, shape=None):
        """Another type or shape for the tensor that the first operator of a kind takes as its input i."""
        t = self.graph.tensors[self.first(kind).inputs[i]]
        t.type, t.shape = t.type if type is None else type, t.shape if shape is None else np.array(shape, "i4")

    def connect(self, operator, i, tensor):
        """Another tensor for input i of an operator, or of the first one of a kind."""
        operator = operator if isinstance(operator, tfl.OperatorT) else self.first(operator)
        operator.inputs = np.array(operator.inputs, "i4")
        operator.inputs[i] = tensor

    def give(self, kind, *tensors):
        """All inputs of the first operator of a kind."""
        self.first(kind).inputs = np.array(tensors, "i4")

    def tensor(self, shape, type=TYPE.FLOAT32, values=None):
        """A new tensor, with values a constant."""
        t, b = tfl.TensorT(), tfl.BufferT()
        t.name, t.type, t.shape, t.hasRank, t.buffer = b"new", type, np.array(shape, "i4"), True, 0
        if type == TYPE.INT8:  # without a scale no GPU takes it
            t.quantization = tfl.QuantizationParametersT()
            t.quantization.scale, t.quantization.zeroPoint = [1.0], [0]
        if values is not None:
            b.data = np.frombuffer(np.asarray(values, NUMBERS[type]).tobytes(), "u1")
            self.model.buffers.append(b)
            t.buffer = len(self.model.buffers) - 1
        self.graph.tensors.append(t)
        return len(self.graph.tensors) - 1

    def whole(self, *values):
        return self.tensor([1, 1, 1, len(values)], TYPE.INT32, values)

    def add(self, before, number, inputs, shape, type, kind=0, options=None):
        """An ordinary operator, put in front of another one. Returns the tensor with its result."""
        code, new = tfl.OperatorCodeT(), tfl.OperatorT()
        code.builtinCode, code.deprecatedBuiltinCode, code.version = number, min(number, 127), 1
        self.model.operatorCodes.append(code)
        new.opcodeIndex, new.inputs, new.outputs = len(self.model.operatorCodes) - 1, inputs, [self.tensor(shape, type)]
        new.builtinOptionsType, new.builtinOptions = kind, options
        self.graph.operators.insert(self.graph.operators.index(before), new)
        return new.outputs[0]


def slices_of_the_range(g):
    """In the order in which the writer makes them: the end, the first slot, the first three numbers, the last three."""
    return [o for o in g.all(OP.SLICE) if o.inputs[0] == g.port("param_tensor")]


def old_range(g):
    return g.add(g.first(PRODUCT), OP.SUB, [g.port("param_tensor"), g.whole(0, 1, 1, 0, 0, 0, 0)], LIVE, TYPE.INT32)


def through(g, kind, i, number, constant, shape, type=TYPE.FLOAT32, *options):
    """What an operator takes as its input i goes through another one, which also takes a constant: a tensor, or a list for a new shape."""
    o, constant = g.first(kind), constant if isinstance(constant, int) else g.tensor([len(constant)], TYPE.INT32, constant)
    g.connect(o, i, g.add(o, number, [o.inputs[i], constant], shape, type, *options))


def with_epsilon(g, shape, *numbers):
    """Another epsilon in the first norm that is written out."""
    sums = g.first(OP.RSQRT).inputs[0]
    g.connect(next(o for o in g.all(OP.ADD) if o.outputs[0] == sums), 1, g.tensor(shape, values=numbers))


def read_once_more(g, kind, shape):
    """The numbers that the first norm makes with an operator of this kind go to another operator as well."""
    x = next(o.outputs[0] for o in g.all(kind) if g.graph.tensors[o.outputs[0]].type == TYPE.FLOAT32)
    g.add(g.graph.operators[-1], OP.COS, [x], shape, TYPE.FLOAT32)


def range_of_positions(g, kind, tokens):
    """[first, first + tokens, first + tokens, 0, 0, 0, 0] out of input_pos."""
    o, one = g.first(kind), [1, 1, 1, 1]
    first = g.add(o, OP.SLICE, [g.port("input_pos"), g.tensor([1], TYPE.INT32, [0]), g.tensor([1], TYPE.INT32, [1])], [1], TYPE.INT32)
    first = g.add(o, OP.RESHAPE, [first, g.tensor([4], TYPE.INT32, one)], one, TYPE.INT32)
    three = g.add(o, OP.MUL, [first, g.whole(1, 1, 1, 0, 0, 0, 0)], LIVE, TYPE.INT32)
    g.connect(o, 2, g.add(o, OP.ADD, [three, g.whole(0, tokens, tokens, 0, 0, 0, 0)], LIVE, TYPE.INT32))


def under(g, number, type, constant=None):
    """The mask of the first attention goes through an operator."""
    through(g, ATTENTION, 3, number, g.tensor(MASK, TYPE.BOOL, np.arange(40) > 20) if constant is None else constant, MASK, type)


def without_range(g):
    g.give(ATTENTION, *g.first(ATTENTION).inputs[:4])


def gathered(g, places, shape=(192,), type=TYPE.INT32):
    """The first gate gets its columns by their places."""
    options = tfl.GatherOptionsT()
    options.axis = 2
    through(g, GATE, 0, OP.GATHER, g.tensor(shape, type, places), [1, 1, 192], TYPE.FLOAT32, tfl.BuiltinOptions.GatherOptions, options)


def many(g, numbers, shape=None):
    """The position, as often as the shape has places."""
    shape = shape or [numbers]
    g.add(g.graph.operators[-1], OP.BROADCAST_TO, [g.port("input_pos"), g.tensor([len(shape)], TYPE.INT32, shape)], shape, TYPE.INT32)


def behind(g, which, make):
    """What `make` makes of the result of a product goes to the operator that reads it. 0: the product with k, 1: the one with v."""
    x = g.all(PRODUCT)[which].outputs[0]
    reader = next(o for o in g.graph.operators if x in list(o.inputs))
    g.connect(reader, list(reader.inputs).index(x), make(reader, x, list(g.graph.tensors[x].shape)))


def with_the_mask(g, o, x, shape):
    return g.add(o, OP.ADD, [x, g.port("mask")], shape, TYPE.FLOAT32)


def reshaped(g, o, x, shape):
    return g.add(o, OP.RESHAPE, [x, g.tensor([len(shape)], TYPE.INT32, shape)], shape, TYPE.FLOAT32)


def computed_scalar(g, end):
    shape = g.tensor([0], TYPE.INT32, [])
    x = g.add(end, OP.RESHAPE, [g.port("input_pos"), shape], [], TYPE.INT32)
    cast = tfl.CastOptionsT()
    cast.inDataType, cast.outDataType = TYPE.INT32, TYPE.FLOAT32
    return g.add(end, OP.CAST, [x], [], TYPE.FLOAT32, tfl.BuiltinOptions.CastOptions, cast)


def with_scalar(g, number=None, options=None):
    end = g.graph.operators[-1]
    x = computed_scalar(g, end)
    if number is not None:
        g.add(end, number, [x, g.tensor([1], values=[2])], [1], TYPE.FLOAT32, getattr(tfl.BuiltinOptions, options), getattr(tfl, options + "T")())
    else:
        reshaped(g, end, x, [1])
        pack = tfl.PackOptionsT()
        pack.valuesCount = 1
        g.add(end, OP.PACK, [x], [1], TYPE.FLOAT32, tfl.BuiltinOptions.PackOptions, pack)


def scalar_choice(g):
    end = g.graph.operators[-1]
    condition = g.tensor([2], TYPE.BOOL, [True, False])
    values = g.tensor([2], values=[1, 2])
    g.add(end, OP.SELECT_V2, [condition, values, computed_scalar(g, end)], [2], TYPE.FLOAT32,
          tfl.BuiltinOptions.SelectV2Options, tfl.SelectV2OptionsT())


def no_choice(g, make):
    """What `make` makes of the product with k goes to the softmax, in place of the choice by the mask."""
    o, x = g.first(OP.SOFTMAX), g.first(PRODUCT).outputs[0]
    g.connect(o, 0, make(g, o, x, list(g.graph.tensors[x].shape)))
    g.graph.operators.remove(g.first(OP.SELECT_V2))


def add_port(g, name, dtype=TYPE.BOOL):
    port = tfl.TensorMapT()
    port.name, port.tensorIndex = name.encode(), g.tensor(MASK, dtype)
    g.signature.inputs.append(port)
    g.graph.inputs = [*g.graph.inputs, port.tensorIndex]
    return port.tensorIndex


def eight_bits(g, kind, i):
    g.change(kind, i, type=TYPE.INT8)


def lose_a_shape(g, rank=False):
    t = next(t for body in g.model.subgraphs for t in body.tensors if len(t.shape) == 0)
    t.shape, t.hasRank = None, rank


def times(g, number, *factor, by=None, type=TYPE.FLOAT32, then=OP.COS):
    """The positions, or what an operator `by` makes of them with a constant, times a factor. And what an operator `then` makes of that."""
    end, x = g.graph.operators[-1], g.port("input_pos")
    if by:
        x = g.add(end, by[0], [x, g.tensor([1], TYPE.INT32, [by[1]])], [1], by[2])
    if type == TYPE.FLOAT32:
        x = g.add(end, OP.CAST, [x], [1], type)
    x = g.add(end, OP.RESHAPE, [x, g.tensor([2], TYPE.INT32, [1, 1])], [1, 1], type)
    g.add(end, then, [g.add(end, number, [x, *factor], [1, 8], type)], [1, 8], type)


def shorten_table(g, rows):
    t = next(t for t in g.graph.tensors if len(t.shape) == 2 and t.shape[0] in (4096, 4100) and g.model.buffers[t.buffer].data is not None)
    t.shape, b = np.array([rows, t.shape[1]], "i4"), g.model.buffers[t.buffer]
    b.data = np.asarray(b.data, "u1")[: 4 * rows * t.shape[1]]


def ring(g):
    """A cache of 40 slots in a context of 80, as a file with a sliding window may hold it: the range turns around in the cache."""
    three, big = slices_of_the_range(g)[2].outputs[0], 1 << 30
    row = next(o for o in g.all(OP.CONCATENATION) if o.inputs[0] == three)
    for number, limits in ((OP.FLOOR_MOD, (40, big, big)), (OP.MINIMUM, (big, 40, 40))):
        three = g.add(row, number, [three, g.whole(*limits)], [1, 1, 1, 3], TYPE.INT32)
    g.connect(row, 0, three)
    g.graph.tensors[g.port("mask")].shape = np.array([1, 1, 1, 80], "i4")
    g.connect(ATTENTION, 3, add_port(g, "local_mask"))
    g.tell(WRITE, is_ring_buffer=True)


CASES, RIGHT = {}, {}


def case(name, found, change, form="max", **config):
    CASES[name] = found, change, form, config


def right(name, change, form="max", **config):
    RIGHT[name] = {}, change, form, config


# Names, inputs, attributes
case("a name without a kernel", {"known_operator": REFUSED}, lambda g: setattr(g.first(GATE).builtinOptions2, "name", b"odml.no_kernel"))
right("a name that is not judged here", lambda g: setattr(g.first(GATE).builtinOptions2, "name", b"odml.l2_clip"))
case("a gain too few", {"inputs": REFUSED}, lambda g: g.give(FUSED, *g.first(FUSED).inputs[:3]))
case("a missing gain", {"inputs": REFUSED}, lambda g: g.connect(FUSED, 3, -1))
case("positions in 64 bits", {"inputs": REFUSED}, lambda g: g.change(FUSED, 1, type=TYPE.INT64))
case("a cache of whole numbers", {"inputs": REFUSED}, lambda g: g.change(ATTENTION, 1, type=TYPE.INT16))
case("no word on which cache it is", {"attributes": REFUSED}, lambda g: g.tell(PRODUCT, is_src=None), "products")
case("eight heads that nobody told", {"attributes": REFUSED}, lambda g: g.tell(FUSED, num_heads=None))
case("two key heads that nobody told", {"attributes": REFUSED}, lambda g: g.tell(FUSED, num_kv_heads=None))
right("q alone", lambda g: (g.give(FUSED, *g.first(FUSED).inputs[:3]), setattr(g.first(FUSED), "outputs", g.first(FUSED).outputs[:1])))
right("eight key heads need no word", lambda g: g.tell(FUSED, num_kv_heads=None), kv_heads=8)
case("a base that nobody told", {"attributes": WRONG}, lambda g: g.tell(FUSED, max_timescale=None))
right("a base that a GPU takes by itself", lambda g: g.tell(FUSED, max_timescale=None), theta=1e6)
case("another base that nobody told", {"attributes": WRONG}, lambda g: g.tell(TURN, max_timescale=None), "published", theta=1e6)
right("the base that a GPU takes for the other rotation", lambda g: g.tell(TURN, max_timescale=None), "published")
case("an epsilon that nobody told", {"attributes": WRONG}, lambda g: g.tell(FUSED, epsilon=None))
right("an epsilon that a GPU takes by itself", lambda g: g.tell(FUSED, epsilon=None), qk_norm="before", norm_eps=1e-6)
case("what no GPU reads", {"attributes": UNREAD}, lambda g: g.tell(NORM, groups=2))
case("nobody reads q", {"every_output_read": OTHER}, lambda g: g.connect(g.all(ATTENTION)[1], 0, g.first(ATTENTION).inputs[0]))

# Norms, rotation, gate
right("an epsilon in a row of one", lambda g: with_epsilon(g, [1, 1, 1], 1e-5), **CENTERED)
case("an epsilon for each token", {"written_norm": UNREAD}, lambda g: with_epsilon(g, [1, 4, 1], *[1e-5] * 4), signature="prefill_4", **CENTERED)
case("a mean that is read twice", {"written_norm": UNREAD}, lambda g: read_once_more(g, OP.MEAN, [1, 1, 1]), **CENTERED)
case("the inside of a norm read by another operator", {"written_norm": UNREAD}, lambda g: read_once_more(g, OP.SUB, [1, 1, 64]), **CENTERED)
case("a gain as a row", {"gain": WRONG}, lambda g: g.change(FUSED, 2, shape=[1, 16]))
case("a gain beyond 16 bits", {"gain": WRONG}, lambda g: g.connect(FUSED, 2, g.tensor([16], values=np.full(16, 7e4))))
case("a gain in two rows", {"gain": REFUSED}, lambda g: g.change(NORM, 1, shape=[2, 64]))
case("a gain as a column", {"gain": REFUSED}, lambda g: g.change(NORM, 1, shape=[64, 1]))
case("a gain that is computed", {"gain": REFUSED}, lambda g: through(g, NORM, 1, OP.MUL, g.tensor([1], values=[1]), [64]))
case("positions without a batch", {"positions": REFUSED}, lambda g: g.change(TURN, 1, shape=[1]), "published")
case("two positions for a token", {"positions": WRONG}, lambda g: g.connect(FUSED, 1, g.tensor([1, 2], TYPE.INT32)))
right("one position for all tokens", lambda g: g.connect(FUSED, 1, g.tensor([1, 1], TYPE.INT32)), signature="prefill_4")
case("large positions in 16 bits", {"positions": WRONG}, lambda g: g.change(TURN, 1, type=TYPE.FLOAT32), "published", cache=4096)
right("small positions in 16 bits", lambda g: g.change(TURN, 1, type=TYPE.FLOAT32), "published")
case("large positions times frequencies", {"float_positions": WRONG}, lambda g: times(g, OP.MUL, g.tensor([1, 8])), cache=4099)
case("large positions by a number", {"float_positions": WRONG}, lambda g: times(g, OP.DIV, g.tensor([1, 8])), cache=4099)
case("large positions times a matrix", {"float_positions": WRONG}, lambda g: times(g, OP.BATCH_MATMUL, g.tensor([1, 8])), cache=4099)
case("large positions times a weight", {"float_positions": WRONG}, lambda g: times(g, OP.FULLY_CONNECTED, g.tensor([8, 1]), -1), cache=4099)
right("an odd factor", lambda g: g.add(g.first(GATE), OP.MUL, [g.first(GATE).inputs[0], g.tensor([1], values=[4097])], [1, 1, 192], TYPE.FLOAT32))
right("small positions times frequencies", lambda g: None, "plain", cache=2048)
right("large positions times whole numbers", lambda g: times(g, OP.MUL, g.tensor([1, 8], TYPE.INT32), type=TYPE.INT32), cache=4099)
right("the last bits of large positions", lambda g: times(g, OP.MUL, g.tensor([1, 8]), by=(OP.FLOOR_MOD, 64, TYPE.INT32)), cache=4099)
right("a large number that 16 bits hold", lambda g: times(g, OP.MUL, g.tensor([1, 8]), by=(OP.MAXIMUM, 8192, TYPE.INT32)), cache=4099)
right("a factor that grows with the position", lambda g: times(g, OP.MUL, g.tensor([1, 8]), then=OP.LOG), cache=4099)
right("whether it is the first position", lambda g: times(g, OP.MUL, g.tensor([1, 8]), by=(OP.EQUAL, 0, TYPE.BOOL)), cache=4099)
case("heads of 12", {"whole_groups": WRONG}, lambda g: (g.change(TURN, 0, shape=[1, 8, 1, 12]), g.tell(TURN, proportion=2 / 3)), "published")
case("six pairs turn", {"whole_groups": WRONG}, lambda g: g.tell(TURN, proportion=0.75), "published")
case("a real norm on heads of 24", {"power_of_two": WRONG}, lambda g: g.tell(FUSED, epsilon=1e-6), head_dim=24)
case("less than half a gate", {"gate": WRONG}, lambda g: g.tell(GATE, gate_size=92))
case("half a gate that ends in a group", {"gate": WRONG}, lambda g: (g.give(GATE, g.tensor([1, 1, 188])), g.tell(GATE, gate_size=94)))
right("GELU", lambda g: g.tell(GATE, activation="gelu_tanh"))
case("an unknown activation", {"gate": WRONG}, lambda g: g.tell(GATE, activation="gelu"))
right("two inputs that end in a group", lambda g: (g.give(GATE, *[g.tensor([1, 1, 94])] * 2), g.tell(GATE, gate_size=None)))
case("GELU with two inputs", {"gate": REFUSED}, lambda g: (g.give(GATE, *[g.tensor([1, 1, 96])] * 2), g.tell(GATE, activation="gelu_tanh")))

# The slots in use
case("a count of -7", {"live_range": UNREAD}, lambda g: g.connect(slices_of_the_range(g)[0], 1, g.tensor([4], TYPE.INT32, [0, 0, 0, 4])))
case("the end for the first slot", {"live_range": WRONG}, lambda g: g.connect(slices_of_the_range(g)[2], 1, g.tensor([4], TYPE.INT32, [0, 0, 0, 1])))
case("a count of 3", {"live_range": UNREAD}, lambda g: through(g, PRODUCT, 2, OP.ADD, g.whole(0, 0, 0, 3, 0, 0, 0), LIVE, TYPE.INT32), "products")
case("a count of 0", {"live_range": UNREAD}, lambda g: g.connect(ATTENTION, 4, g.port("param_tensor")))
case("an end told once", {"live_range": WRONG}, lambda g: through(g, PRODUCT, 2, OP.MUL, g.whole(1, 1, 0, 0, 0, 0, 0), LIVE, TYPE.INT32), "products")
case("a range that never moves", {"live_range": WRONG}, lambda g: g.connect(ATTENTION, 4, g.whole(0, 1, 1, 1, 0, 0, 0)))
case("a range from somewhere else", {"live_range": UNREAD}, lambda g: g.connect(ATTENTION, 4, g.tensor(LIVE, TYPE.INT32)))
right("a range out of the positions", lambda g: range_of_positions(g, PRODUCT, 1), "products")
right("a range for the whole prompt, however short it is", lambda g: range_of_positions(g, WRITE, 8), signature="prefill_8", prompt=8)
case("a range for half the prompt", {"live_range": WRONG}, lambda g: range_of_positions(g, WRITE, 4), signature="prefill_8", prompt=8)
case("a range beyond the prompt", {"live_range": WRONG}, lambda g: range_of_positions(g, WRITE, 9), signature="prefill_8", prompt=8)
right("a cache that a prompt fills", lambda g: None, signature="prefill_4", cache=8)
case("a range without its axes", {"live_range": REFUSED}, lambda g: through(g, PRODUCT, 2, OP.RESHAPE, [7], [7], TYPE.INT32), "products")
case("a range without its axes for a cache", {"live_range": WRONG}, lambda g: through(g, WRITE, 2, OP.RESHAPE, [7], [7], TYPE.INT32))
case("a product that misses the new token", {"live_range": WRONG}, lambda g: g.connect(PRODUCT, 2, old_range(g)), "products")
case("a cache that misses the new token", {"live_range": WRONG}, lambda g: g.connect(WRITE, 2, old_range(g)), "products")
right("a product with the cache as it was", lambda g: g.give(PRODUCT, g.first(PRODUCT).inputs[0], g.port("kv_cache_k_0"), old_range(g)), "products")
case("a cache said to be shorter", {"live_range": WRONG}, lambda g: g.tell(WRITE, cache_size=32))
case("a ring without a count", {"ring": WRONG}, lambda g: g.tell(WRITE, is_ring_buffer=True), "products")
case("a ring as long as the context", {"ring": UNREAD}, lambda g: g.tell(WRITE, is_ring_buffer=True))
SLOW = {"window_input": OTHER}  # all that there is to say about a right ring
case("a right ring", SLOW, ring, layers=1)
case("a ring that nobody told", SLOW | {"ring": WRONG}, lambda g: (ring(g), g.tell(WRITE, is_ring_buffer=False)), layers=1)
case("a ring that is told a wrong count", SLOW | {"ring": WRONG, "live_range": UNREAD}, lambda g: (ring(g), CASES["a count of -7"][1](g)), layers=1)
case("a fixed ring", SLOW | {"live_range": WRONG}, lambda g: (ring(g), g.connect(OP.MINIMUM, 0, slices_of_the_range(g)[2].outputs[0])), layers=1)

# Caches, masks, heads
case("a cache with another name", {"cache_name": WRONG}, lambda g: g.port("kv_cache_k_0", "k_cache_0", g.signature.outputs))
case("slots on another axis", {"cache_order": REFUSED}, lambda g: g.tell(WRITE, k_cache_ts_idx=3))
case("a cache without its axes", {"inputs": UNREAD}, lambda g: g.change(ATTENTION, 1, shape=[2, 640]))
case("an attention that denies the cache", {"cache_order": REFUSED}, lambda g: g.tell(ATTENTION, from_cache_update=False))
right("an attention right behind the cache needs no word", lambda g: g.tell(ATTENTION, from_cache_update=None))
right("a product right behind the cache needs no word", lambda g: g.tell(PRODUCT, rhs_cache_update=None), "products")
case("a cache in another order", {"cache_order": REFUSED, "cache_readers": WRONG}, lambda g: through(
    g, PRODUCT, 1, OP.MUL, g.tensor([1], values=[1]), KEYS), "products")
case("the cache as it was, multiplied", {"cache_order": REFUSED, "cache_readers": WRONG, "states": REFUSED}, lambda g: g.give(
    PRODUCT, g.first(PRODUCT).inputs[0], g.add(g.first(PRODUCT), OP.MUL, [g.port("kv_cache_k_0"), g.tensor([1], values=[1])], KEYS, TYPE.FLOAT32),
    old_range(g)), "products")
case("an ordinary product with the cache", {"cache_readers": REFUSED, "every_output_read": OTHER}, lambda g: behind(
    g, 0, lambda o, x, s: g.add(o, OP.BATCH_MATMUL, g.first(PRODUCT).inputs[:2], s, TYPE.FLOAT32)), "products")
right("a result that nobody reads", lambda g: g.add(g.first(PRODUCT), OP.NEG, [g.first(PRODUCT).inputs[1]], KEYS, TYPE.FLOAT32), "products")
right("a cache that keeps its shape", lambda g: through(g, PRODUCT, 1, OP.RESHAPE, KEYS, KEYS), "products")
case("a state changed in place without the port of the live slots", {"states": REFUSED, "live_range": UNREAD}, lambda g: g.port("param_tensor", "live_slots"))
case("ordinary recurrent state beside an in-place cache", {"states": REFUSED}, lambda g: g.add(
    g.graph.operators[-1], OP.MUL, [add_port(g, "kv_cache_r_3", TYPE.FLOAT32), g.tensor([], values=[2])],
    MASK, TYPE.FLOAT32, tfl.BuiltinOptions.MulOptions, tfl.MulOptionsT()))
right("a cache only read", lambda g: g.give(PRODUCT, g.first(PRODUCT).inputs[0], g.port("kv_cache_k_0", "kv_cache_k_9"), old_range(g)), "products")
case("a product that does not know the cache", {"cache_order": REFUSED},
     lambda g: (g.connect(PRODUCT, 1, g.port("kv_cache_k_0")), g.tell(PRODUCT, rhs_cache_update=None)), "products")
# Only the readers of these two are in 8 bits. test_kv_cache.py holds whole caches in 8 bits against the same conditions.
case("a cache that only its reader takes in 8 bits", {"cache_scale": WRONG}, lambda g: (eight_bits(g, ATTENTION, 1), eight_bits(g, ATTENTION, 2), g.tell(ATTENTION, from_cache_update=False)))
right("a product in 8 bits", lambda g: (g.connect(PRODUCT, 1, g.port("kv_cache_k_0")), g.tell(PRODUCT, rhs_cache_update=None, scale=0.5)), "products")
case("a window under is_causal", {"causal_mask": WRONG}, lambda g: under(g, OP.LOGICAL_AND, TYPE.BOOL))
right("a window of numbers under is_causal", lambda g: under(g, OP.ADD, TYPE.FLOAT32))
right("a window for one token without the slots in use", lambda g: (under(g, OP.LOGICAL_AND, TYPE.BOOL), without_range(g)))
case("a window over a cache that only its reader takes in 8 bits", {"cache_scale": WRONG}, lambda g: (under(g, OP.LOGICAL_AND, TYPE.BOOL), eight_bits(g, ATTENTION, 1), eight_bits(g, ATTENTION, 2)))
case("a causal prompt without the slots in use", {"causal_mask": WRONG}, without_range, signature="prefill_4")
right("such a prompt with wide heads", without_range, signature="prefill_4", head_dim=256)
right("such a prompt that reads its mask", lambda g: (without_range(g), g.tell(ATTENTION, is_causal=False)), signature="prefill_4")
case("a window over a cache that is multiplied", {"cache_readers": WRONG}, lambda g: (
    under(g, OP.LOGICAL_AND, TYPE.BOOL), g.tell(ATTENTION, from_cache_update=False),
    through(g, ATTENTION, 1, OP.MUL, g.tensor([1], values=[1]), KEYS), through(g, ATTENTION, 2, OP.MUL, g.tensor([1], values=[1]), VALUES)))
case("the runtime's window under is_causal", SLOW | {"causal_mask": WRONG}, lambda g: g.connect(ATTENTION, 3, add_port(g, "local_mask")))
case("a mask that nobody knows under is_causal", {"causal_mask": UNREAD}, lambda g: under(g, OP.NOT_EQUAL, TYPE.BOOL, g.tensor(MASK, TYPE.BOOL)))
case("a mask turned around behind a slot", {"causal_mask": WRONG}, lambda g: under(g, OP.NOT_EQUAL, TYPE.BOOL))
right("a mask in another form", lambda g: under(g, OP.NOT_EQUAL, TYPE.BOOL, g.tensor(MASK, TYPE.BOOL, np.zeros(40))))
right("a mask of numbers that becomes true and false", lambda g: (
    g.change(ATTENTION, 3, type=TYPE.FLOAT32), under(g, OP.GREATER_EQUAL, TYPE.BOOL, g.tensor([1], values=[0]))))
case("a mask that nobody asked for", SLOW, lambda g: add_port(g, "local_mask"))
case("one mask for all key heads", {"rows_of_heads": WRONG}, lambda g: g.connect(ATTENTION, 3, g.port("mask")), "rows")
case("a mask of two axes for all key heads", {"rows_of_heads": WRONG}, lambda g: g.connect(ATTENTION, 3, g.tensor([1, 40], TYPE.BOOL)), "rows")
case("no mask for any key head", {"rows_of_heads": WRONG}, lambda g: g.give(ATTENTION, *np.delete(g.first(ATTENTION).inputs, 3)), "rows")
right("one mask for wide heads", lambda g: g.connect(ATTENTION, 3, g.port("mask")), "rows", head_dim=256)
right("one mask for two rows", lambda g: g.connect(ATTENTION, 3, g.port("mask")), "rows", heads=4)
right("one mask without the slots in use", lambda g: (g.connect(ATTENTION, 3, g.port("mask")), without_range(g)), "rows")
case("rows that are causal", {"rows_of_heads": WRONG}, lambda g: g.tell(ATTENTION, is_causal=True), "rows")
case("a cache that ends in a block", {"whole_blocks": OTHER}, lambda g: None, cache=42)
case("one mask for all key heads of such a cache", {"whole_blocks": OTHER}, lambda g: g.connect(ATTENTION, 3, g.port("mask")), "rows", cache=42)
case("a mask that is added", {"mask_behind_product": WRONG}, lambda g: no_choice(g, with_the_mask), "float mask")
case("a mask that is added, then another shape", {"mask_behind_product": WRONG}, lambda g: no_choice(
    g, lambda g, o, x, s: reshaped(g, o, reshaped(g, o, with_the_mask(g, o, x, s), [1, 1, 8, 40]), s)), "float mask")
right("a mask that is added in another shape", lambda g: no_choice(
    g, lambda g, o, x, s: reshaped(g, o, with_the_mask(g, o, reshaped(g, o, x, [1, 1, 8, 40]), [1, 1, 8, 40]), s)), "float mask")
right("a mask that is added beside another reader", lambda g: (
    no_choice(g, with_the_mask), g.add(g.first(OP.SOFTMAX), OP.NEG, [g.first(PRODUCT).outputs[0]], [1, 2, 4, 40], TYPE.FLOAT32)), "float mask")
right("a mask that is added, and a choice by it", lambda g: behind(g, 0, functools.partial(with_the_mask, g)), "float mask")
case("a number that is added, and no mask", {"mask_behind_product": WRONG}, lambda g: no_choice(
    g, lambda g, o, x, s: g.add(o, OP.ADD, [x, g.tensor([1], values=[1])], s, TYPE.FLOAT32)), "products")

# Shapes and tables. 4,099 holds the place of the length that the runtime puts in
case("a reshape of a constant", {"constant_inputs": REFUSED},
     lambda g: reshaped(g, g.graph.operators[-1], g.tensor([1], values=[1]), [1, 1]))
right("a sum of two constants", lambda g: g.add(g.graph.operators[-1], OP.ADD, [g.tensor([1], values=[1]), g.tensor([1], values=[2])],
                                                [1], TYPE.FLOAT32, tfl.BuiltinOptions.AddOptions, tfl.AddOptionsT()))
case("a product of a constant and a number without axes", {"constant_inputs": REFUSED},
     lambda g: g.add(g.graph.operators[-1], OP.MUL, [g.tensor([1, 2], values=[1, 1]), g.tensor([], values=[2])],
                     [1, 2], TYPE.FLOAT32, tfl.BuiltinOptions.MulOptions, tfl.MulOptionsT()))
right("a constant times a number with matching rank",
      lambda g: g.add(g.graph.operators[-1], OP.MUL, [g.tensor([1, 1, 2], values=[1, 1]), g.tensor([1, 1, 1], values=[2])],
                      [1, 1, 2], TYPE.FLOAT32, tfl.BuiltinOptions.MulOptions, tfl.MulOptionsT()))
right("two constants joined", lambda g: g.add(g.graph.operators[-1], OP.CONCATENATION, [g.tensor([1], values=[1]), g.tensor([1], values=[2])],
                                              [2], TYPE.FLOAT32, tfl.BuiltinOptions.ConcatenationOptions, tfl.ConcatenationOptionsT()))
case("a product with a computed number without dimensions", {"scalar_arithmetic": REFUSED}, lambda g: with_scalar(g, OP.MUL, "MulOptions"))
case("a sum with a computed number without dimensions", {"scalar_arithmetic": REFUSED}, lambda g: with_scalar(g, OP.ADD, "AddOptions"))
right("a choice with a computed number without dimensions as the second value", scalar_choice)


def choice(g, shape, reverse=False):
    pair = [g.tensor(shape, values=np.ones(shape)), g.tensor([1, 2, 4], values=np.ones(8))]
    condition = g.tensor([1, 2, 1], TYPE.BOOL, [True, False])
    g.add(g.graph.operators[-1], OP.SELECT_V2, [condition, *(pair[::-1] if reverse else pair)],
          [1, 2, 4], TYPE.FLOAT32, tfl.BuiltinOptions.SelectV2Options, tfl.SelectV2OptionsT())

case("a repeated vector", {"select_shape": REFUSED}, lambda g: choice(g, [4]))
case("a repeated marker row", {"select_shape": REFUSED}, lambda g: choice(g, [1, 1, 4]))
case("a repeated zero with axes", {"select_shape": REFUSED}, lambda g: choice(g, [1, 1, 1], True))
right("a scalar choice", lambda g: choice(g, []))
right("a choice with one axis of one", lambda g: choice(g, [1]))
right("a repeated condition over two complete values", lambda g: choice(g, [1, 2, 4]))


def beside(g, shape, number=OP.ADD, type=TYPE.INT32, result=None):
    """A constant list beside a computed tensor of two axes."""
    last = g.graph.operators[-1]
    x = g.add(last, OP.RESHAPE, [g.port("input_pos"), g.tensor([2], TYPE.INT32, [1, 1])], [1, 1], TYPE.INT32)
    x = x if type == TYPE.INT32 else g.add(last, OP.CAST, [x], [1, 1], type)
    count = int(np.prod(shape))
    return g.add(last, number, [x, g.tensor(shape, type, np.arange(count))], [1, count], type if result is None else result)


for kind, result in (("ADD", None), ("MUL", None), ("MINIMUM", None), ("LESS_EQUAL", TYPE.BOOL), ("NOT_EQUAL", TYPE.BOOL)):
    case(f"a list with one axis for two, {kind}", {"fewer_axes": WRONG}, functools.partial(beside, shape=[8], number=getattr(OP, kind), result=result))
case("truth values with one axis for two", {"fewer_axes": WRONG}, lambda g: beside(g, [8], OP.LOGICAL_AND, TYPE.BOOL))
right("a list with as many axes", lambda g: beside(g, [1, 8]))
right("a single whole number", lambda g: beside(g, [1]))
right("floats with one axis for two", lambda g: beside(g, [8], type=TYPE.FLOAT32))
right("a computed number without dimensions cast, reshaped and packed", with_scalar)
case("a number less itself", {"same_input": REFUSED}, lambda g: g.add(
    g.graph.operators[-1], OP.SUB, [g.port("input_pos")] * 2, [1], TYPE.INT32, tfl.BuiltinOptions.SubOptions, tfl.SubOptionsT()))
right("a number times itself", lambda g: g.add(
    g.graph.operators[-1], OP.MUL, [g.port("input_pos")] * 2, [1], TYPE.INT32, tfl.BuiltinOptions.MulOptions, tfl.MulOptionsT()))
def widened(g):
    """Rows of a table of the file in 16 bits, which a DEQUANTIZE makes 32 bits of."""
    table = g.add(g.graph.operators[-1], OP.DEQUANTIZE, [g.tensor([4096, 1], TYPE.FLOAT16, np.zeros((4096, 1)))], [4096, 1], FLOAT32)
    g.add(g.graph.operators[-1], OP.GATHER, [table, g.port("input_pos")], [1, 1], FLOAT32)


right("rows of a table in FLOAT16", widened)
case("a computed table", {"computed_table": REFUSED}, lambda g: g.add(
    g.graph.operators[-1], OP.EMBEDDING_LOOKUP, [g.tensor([1], INT32, [0]), add_port(g, "pixels", FLOAT32)], MASK, FLOAT32))
case("a fixed selection matrix on the left", {"left_matrix": REFUSED}, lambda g: g.add(
    g.graph.operators[-1], OP.BATCH_MATMUL, [g.tensor([1, 1, 1, 1], FLOAT32, [1]), add_port(g, "pixels", FLOAT32)], MASK, FLOAT32))

case("a table of words in 16 bits", {"word_table": REFUSED}, lambda g: g.add(
    g.graph.operators[-1], OP.EMBEDDING_LOOKUP, [g.port("input_pos"), g.tensor([48, 8], TYPE.FLOAT16, np.zeros(384))], [1, 8], TYPE.FLOAT32))


def block_matrix(g, columns):
    t = g.graph.tensors[g.tensor([4, columns], TYPE.INT8, np.arange(4 * columns) % 8)]
    t.name = b"single_block_weight"
    q = t.quantization = tfl.QuantizationParametersT()
    q.detailsType, q.details = tfl.QuantizationDetails.BlockwiseQuantization, tfl.BlockwiseQuantizationT()
    q.details.blockSize, q.details.zeroPoints = 32, -1
    q.details.scales = g.tensor([4, columns // 32], TYPE.FLOAT16, np.ones(4 * (columns // 32)))


def residual(g, left):
    a = g.tensor([1, 64], values=np.ones(64))
    b = g.first(NORM).outputs[0]
    options = tfl.BatchMatMulOptionsT()
    options.adjY = True
    g.add(g.graph.operators[-1], OP.BATCH_MATMUL, [a, b] if left else [b, a], [1, 1, 1], TYPE.FLOAT32,
          tfl.BuiltinOptions.BatchMatMulOptions, options)


case("a fixed query times computed blocks", {"left_matrix": REFUSED}, lambda g: residual(g, True))
right("computed blocks times a fixed query", lambda g: residual(g, False))
case("a single block per row", {"one_block": REFUSED}, lambda g: block_matrix(g, 32))
right("two blocks per row", lambda g: block_matrix(g, 64))
case("a number without a shape", {"written_shape": UNREAD}, lose_a_shape)
right("a number that says that it has no axes", lambda g: lose_a_shape(g, rank=True))
case("a table with 4,099 rows", {"open_length": REFUSED}, lambda g: shorten_table(g, 4099), "published", cache=4099, **STRETCHED)
case("a table of whole numbers", {"open_length": WRONG}, lambda g: g.add(g.graph.operators[-1], OP.EMBEDDING_LOOKUP, [
    g.port("input_pos"), g.tensor([4099, 1], TYPE.INT32, np.arange(4099))], [1, 1], TYPE.INT32), cache=4099)
case("4,099 rows of numbers", {"open_length": REFUSED}, lambda g: g.tensor([4099, 8], values=np.arange(8 * 4099)), cache=4099)
case("two rows of 4,099", {"open_length": WRONG}, lambda g: g.tensor([2, 4099], TYPE.INT32, np.arange(2 * 4099)), cache=4099)
case("a weight with 8,198 rows", {"open_length": WRONG}, lambda g: g.tensor([2 * 4099, 8], TYPE.INT8, np.arange(2 * 4099 * 8) % 9), cache=4099)
case("two rows for 11 tokens", {"open_length": WRONG}, lambda g: g.tensor([2, 11], TYPE.INT32, np.arange(22)), signature="prefill_11", prompt=11)
right("two rows of 11 for a single token", lambda g: g.tensor([2, 11], TYPE.INT32, np.arange(22)), prompt=11)
right("two rows of 4,099 equal numbers", lambda g: g.tensor([2, 4099], TYPE.INT32, np.ones(2 * 4099)), cache=4099)
right("one row of 4,099 numbers in a body", lambda g: g.in_a_body().tensor([1, 4099], values=np.zeros(4099)), cache=4099)
case("two rows of 4,099 numbers in a body", {"open_length": WRONG}, lambda g: g.in_a_body().tensor([2, 4099], values=np.arange(2 * 4099)), cache=4099)
right("a table with 4,096 rows, which holds no place", lambda g: None, "published", cache=4096, **STRETCHED)
right("one row of 4,099 whole numbers", lambda g: g.tensor([1, 4099], TYPE.INT32, np.arange(4099)), cache=4099)
case("a table for half the context", {"table_rows": WRONG}, lambda g: shorten_table(g, 2048), "published", cache=4096, **STRETCHED)
right("a table in 8 bits", lambda g: g.add(
    g.graph.operators[-1], OP.EMBEDDING_LOOKUP, [g.port("input_pos"), g.tensor([40, 8], TYPE.INT8, np.zeros(320))], [1, 8], TYPE.FLOAT32))
right("columns by their places", lambda g: gathered(g, np.arange(192)))
case("a column behind the last", {"table_rows": WRONG}, lambda g: gathered(g, [*range(191), 192]))
case("a column before the first", {"table_rows": WRONG}, lambda g: gathered(g, [*range(191), -1]))
case("places in two axes", {"gather": REFUSED}, lambda g: gathered(g, np.arange(192), [1, 192]))
case("places in 64 bits", {"gather": REFUSED}, lambda g: gathered(g, np.arange(192), type=TYPE.INT64))
right("as many places as a GPU takes at once", lambda g: many(g, 8 * 65535))
case("one group of places too many", {"too_wide": WRONG}, lambda g: many(g, 8 * 65535 + 1))
right("as many numbers in a row of channels", lambda g: many(g, 8 * 65535 + 1, [1, 8 * 65535 + 1]))
right("a list for a context whose length is not known yet", lambda g: many(g, 32 * 32771))
case("rows of a list, too many with the batch", {"too_wide": WRONG}, lambda g: many(g, 128 * 4097, [128, 4097, 1]))
case("a table for the usual length", {"table_rows": UNREAD}, lambda g: shorten_table(g, 4096), "published", cache=4099, **STRETCHED)


class Contract(unittest.TestCase):
    def test_choice_of_integer_zero(self):
        g, shape = ModelMaker().graph("main"), [1, 1, 1, 8]
        zero = g.constant([0], [1]*4, INT32)
        g.select(g.tensor(shape, TYPE.BOOL), g.constant(range(8), shape, INT32), zero)
        self.assertEqual(g.shapes[g.sub.operators[-1].inputs[2]], [])

    def test_constant_product_keeps_shared_scalar(self):
        g = ModelMaker().graph("main")
        x = g.tensor([1, 1, 8], name="x")
        two, row = g.number(2), g.constant(range(8), [1, 1, 8])
        a, b = g.multiply(row, two), g.multiply(x, two)
        g.model.signature(g, {"x": x}, {"y": g.add(a, b)})
        graph = Model(Source(g.model.serialize())).signature("main").graph
        product, scaled, _ = graph.operators
        self.assertEqual(product.inputs[1].shape, (1, 1, 1))
        self.assertEqual(scaled.inputs[1].shape, ())
        self.assertEqual(product.inputs[1].values().item(), 2)
        self.assertEqual(product.inputs[1].place, scaled.inputs[1].place)

    def test_one_block_names_the_matrix(self):
        g = Graph()
        block_matrix(g, 32)
        self.assertTrue(any(b.check == "one_block" and "single_block_weight" in b.text for b in g.breaks()))

    def test_long_draft_texture(self):
        from dataclasses import replace
        from tests.test_drafted import DFLASH, LANGUAGE, made

        draft = replace(DFLASH, config=replace(DFLASH.config, kv_heads=2))
        model = lambda n: Model(Source(made(replace(LANGUAGE, cache=n), draft, prompts=(8,))))
        notes = lambda n: [f.text for f in contract.gpu_inputs([(model(n), "")]) if f.check == "texture"]
        self.assertFalse(notes(8192))
        self.assertIn(" x 65540 texture", notes(131072)[0])

    def test_a_recurrent_state_gets_its_own_advice(self):
        for name, own in (("kv_cache_r_3", True), ("kv_cache_c_3", True), ("kv_cache_k_3", False)):
            g = Graph()
            g.add(g.graph.operators[-1], OP.MUL, [add_port(g, name, TYPE.FLOAT32), g.tensor([], values=[2])],
                  MASK, TYPE.FLOAT32, tfl.BuiltinOptions.MulOptions, tfl.MulOptionsT())
            text, = [b.text for b in g.breaks() if b.check == "states"]
            self.assertEqual("separate input and output buffers for all states" in text, own, name)

    def test_batch_of_a_shorter_list(self):
        for result in ([1, 3, 4], [1, 1, 3, 4]):
            for shape, wrong in (([4], True), ([1, 4], False), ([3, 4], True), ([1, 1, 4], False), ([1, 3, 4], False)):
                with self.subTest(result=result, shape=shape):
                    g = Graph()
                    index = beside(g, shape)
                    g.graph.tensors[index].shape = result
                    self.assertEqual(g.found(), {("fewer_axes", WRONG)} if wrong else set())
                    writer = ModelMaker().graph("main")
                    x = writer.tensor(result, INT32, "x")
                    values = writer.constant(range(int(np.prod(shape))), shape, INT32)
                    y = writer.op(OP.ADD, [x, values], result, INT32)
                    if wrong:
                        with self.assertRaisesRegex(ValueError, "fewer axes"):
                            writer.model.signature(writer, {"x": x}, {"y": y})
                    else:
                        writer.model.signature(writer, {"x": x}, {"y": y})

    def test_the_writer_makes_no_such_list(self):
        def write(shape, type=INT32):
            g = ModelMaker().graph("main")
            x = g.tensor([1, 5, 4], type, "x")
            y = g.op(OP.ADD, [x, g.constant(range(4), shape, type)], [1, 5, 4], type)
            g.model.signature(g, {"x": x}, {"y": y})

        self.assertRaisesRegex(ValueError, "fewer axes than its result", write, [4])
        for shape, *type in ([1, 1, 4],), ([4], FLOAT32):
            write(shape, *type)

    def test_the_graphs_of_the_writer_break_nothing(self):
        for form in FORMS:
            for config in CONFIGS:
                with self.subTest(form=form, config=config):
                    self.assertEqual(Graph(form, **config).found(), KNOWN.get((form, config.get("cache")), set()))

    def test_a_change_breaks_its_condition_and_no_other(self):
        for name, (found, change, form, config) in (CASES | RIGHT).items():
            with self.subTest(name):
                g = Graph(form, **config)
                change(g)
                self.assertEqual(g.found(), set(found.items()))

    def test_every_condition_has_a_case(self):
        names = set(re.findall(r'yield "(\w+)"', inspect.getsource(contract)))
        self.assertEqual(names - {"texture"} | {"cache_scale"}, {check for found, *_ in CASES.values() for check in found})  # kv_cache.py checks the scales of a cache, and test_textures.py has the tall products


if __name__ == "__main__":
    unittest.main()

"""The graph of a cache whose length the app chooses, shown to be the right one for the lengths that the app can ask for.

A prime stands in the place of the length, and the runtime puts the real one there when it opens the file (litert/runtime/magic_number_utils.cc, the same in
LiteRT-LM 0.21.0). It knows no names. Every side that is a multiple of the prime changes, also one that has nothing to do with the cache, and a number that only
follows from the length, such as one slot more, stays as it is. So `written` does here what the runtime does, and compares with the graph for that real length."""
from dataclasses import replace

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import progress
from .container import Source
from .errors import Refused
from .given import by_itself, context_for, largest_room, opened
from .kinds import OtherModel
from .old_graph import Model
from .oldest import notes_about_model

OP, TYPE = tfl.BuiltinOperator, tfl.TensorType
SHAPE_AT = {OP.FILL: 0, OP.RESHAPE: 1, OP.BROADCAST_TO: 1, OP.RANGE: 1, OP.SLICE: 2}  # the input whose numbers the runtime changes
ATTRIBUTES = b"odml.cache_update"  # the one composite whose attributes it changes
NUMBERS = {TYPE.INT32: "<i4", TYPE.INT64: "<i8"}
BY_ROW = {OP.GATHER: 0, OP.EMBEDDING_LOOKUP: 1}  # the input that is a table, read at the rows that are asked for
TRIES = 4


def place_holders(longest):
    return [n for n in range(longest + 1, longest + 256) if opened(n) == longest]


def default_room(container, cache, form):
    slots = opened(cache)
    if slots != cache:
        asked = next((notes_about_model(s.number, container.data(s)).max_num_tokens for s in container.sections if s.kind == "LlmMetadataProto"), 0)
        slots = asked if 0 < asked < cache else by_itself(cache, asked)
    if slots % 4 and (slots == cache or any(parts.get("attention") != "two_products" for parts in form.values())):
        refusal = Refused if slots == cache else OtherModel
        raise refusal(f"The cache has {slots} slots, and a GPU runs the attention as one operator only for a multiple of 4.")
    return slots


def room(cache, lengths):
    shortest = min(map(opened, lengths))
    return (f"Choose at least {(shortest + 3) // 4 * 4:,} and up to {largest_room(cache):,} tokens in multiples of four. "
            f"The shortest prompt graph needs {shortest:,} slots including padding.")


def real_graphs(config, write, *, existing=False):
    """{length: graph} for two lengths that an app can ask for."""
    progress.step("comparing the graph with an open length with the graphs for real lengths")
    longest = largest_room(config.cache) if existing else opened(config.cache)
    real = {longest: write(replace(config, cache=longest))}
    try:
        real[longest - 4] = write(replace(config, cache=longest - 4))
    except ValueError:
        pass  # a prompt as long as the whole cache
    return real


def fault(config, graph, write, copied=()):
    """What the runtime would leave wrong in this graph with an open length, in words; None where it makes the right graphs of it."""
    return next((why for length, other in real_graphs(config, write, existing=True).items() if (why := difference(graph, other, config.cache, length, copied))), None)


def written(config, write, instead=None, settings=None):
    """(config, graph) for the writer `write`, which makes the bytes of a graph from a config. A fixed length is written as it is. `instead`: what to do where
    no open length is possible."""
    longest = opened(config.cache)
    if longest == config.cache:
        return config, write(config)
    real = real_graphs(config, write)
    for prime in place_holders(longest)[:TRIES]:  # another one where a side of the model happens to be a multiple of the first
        if config.learned_positions and largest_room(prime) > config.learned_positions:
            raise Refused(f"{instead or f'Use --context {longest}'} because the runtime could exceed the learned position table.")
        try:
            other = _config(settings, prime, config)
        except Refused as error:  # this length is a side of the model, or close to one
            found = str(error).rstrip(".")
            continue
        if other.window != config.window:
            config = replace(config, window=other.window, window_layers=other.window_layers)
            real = real_graphs(config, write)
        config = replace(config, cache=prime)
        graph = write(config)
        found = next((why for length, other in real.items() if (why := difference(graph, other, prime, length))), None)
        if not found:
            return config, graph
    raise Refused(f"--context open cannot be used with this model, because the released runtime would not put the length into its graph rightly ({found}). "
                  f"{instead or f'Name a length instead, such as --context {longest}'}.")


def _config(settings, prime, config):
    from .hf_config import to_config

    return to_config(settings, context_for(prime)) if settings and prime != config.cache else config


def tensors_of(graph, operators):
    """{(number of the graph, number of the tensor)} of the operators that were copied from an older file, with the sizes that it had. `operators` gives the
    id() of these in a signature."""
    model, plain = Model(Source(graph)), tfl.ModelT.InitFromPackedBuf(graph, 0)
    found = set()
    for s in plain.signatureDefs:
        signature = model.signature(s.signatureKey.decode())
        own = operators(signature)
        found |= {(s.subgraphIndex, t.index) for o in signature.graph.operators if id(o) in own for t in (*o.inputs, *o.outputs) if t is not None}
    return found


def difference(graph, other, prime, length, copied=()):
    """What the runtime would leave different from the graph `other`, which was written for `length`. None where it makes the same graph. `copied`: the tensors
    of operators that an older file already had, as in tensors_of."""
    a, b = (tfl.ModelT.InitFromPackedBuf(x, 0) for x in (graph, other))
    swap = Swap(a, prime, length)
    if len(a.subgraphs) != len(b.subgraphs) or [_signature(s) for s in a.signatureDefs or []] != [_signature(s) for s in b.signatureDefs or []]:
        return "another number of graphs"
    for number, (g, h) in enumerate(zip(a.subgraphs, b.subgraphs)):
        if len(g.operators) != len(h.operators) or len(g.tensors) != len(h.tensors):
            return "other operators"
        for o, p in zip(g.operators, h.operators):
            if _operator(a, o, swap) != _operator(b, p):
                return f"the options of {_kind(a, o)}"
        tables = _tables(a, g)
        for i, (t, u) in enumerate(zip(g.tensors, h.tensors)):
            if (t.type, t.name) != (u.type, u.name):
                return "other operators"
            if (number, i) in copied:
                continue
            shape, wanted = swap.shape(t), _shape(u)
            if i in tables and shape[1:] == wanted[1:] and shape[0] >= wanted[0]:
                shape = wanted  # a longer table of the rotation: a row stands at its own place
            if shape != wanted:
                return f"{_name(t)} gets {shape} and needs {wanted} for {length:,} tokens"
            if u.buffer and (numbers := _bytes(b, u)).size and any(not np.array_equal(x, numbers) for x in swap.numbers(t, numbers.size)):
                return f"the numbers in {_name(t)} do not fit {length:,} tokens"
    return None


class Swap:
    """What the runtime makes of a graph when it puts `length` in the place of `prime`."""

    def __init__(self, model, prime, length):
        self.model, self.prime, self.length = model, prime, length
        self.changed, self.own = set(), set()  # the buffers whose numbers are changed, and the tensors by which they are
        for g in model.subgraphs:
            for o in g.operators:
                at = SHAPE_AT.get(_code(model, o))
                if at is not None and len(o.inputs) > at and (t := g.tensors[o.inputs[at]]).type in NUMBERS and t.buffer:
                    self.changed.add(t.buffer)
                    self.own.add(id(t))

    def one(self, n):
        return n // self.prime * self.length if n and n % self.prime == 0 else n

    def shape(self, tensor):
        return [self.one(n) for n in _shape(tensor)]

    def numbers(self, tensor, size):
        """The bytes of a constant, cut to `size`. Two readings where its buffer also holds the shape for an operator: a runtime can change that one alone."""
        plain = _bytes(self.model, tensor)
        if tensor.buffer not in self.changed:
            return [plain[:size]]
        kind = NUMBERS[tensor.type] if tensor.type in NUMBERS else "<i4"
        new = np.array([self.one(int(n)) for n in plain.view(kind)], kind).view("u1")
        return [new[:size]] if id(tensor) in self.own else [new[:size], plain[:size]]

    def attributes(self, name, raw):
        if name != ATTRIBUTES or not raw:
            return raw
        return {k: self.one(v) if isinstance(v, int) and not isinstance(v, bool) else v for k, v in raw.items()}


def _shape(tensor):
    return [] if tensor.shape is None else [int(n) for n in tensor.shape]


def _name(tensor):
    name = (tensor.name or b"").decode(errors="replace")
    return f"the tensor {name}" if name else "a tensor without a name"


def _bytes(model, tensor):
    data = model.buffers[tensor.buffer].data
    return np.zeros(0, "u1") if data is None else np.frombuffer(bytes(bytearray(data)) if isinstance(data, list) else np.asarray(data, "u1").tobytes(), "u1")


def _code(model, operator):
    code = model.operatorCodes[operator.opcodeIndex]
    return max(code.builtinCode, code.deprecatedBuiltinCode)


def _kind(model, operator):
    name = getattr(operator.builtinOptions2, "name", None)
    return name.decode() if name else next(k for k, v in vars(OP).items() if v == _code(model, operator))


def _tables(model, graph):
    """The constants that an operator only reads by row."""
    by_row, other = set(), set(map(int, graph.outputs))
    for o in graph.operators:
        for at, i in enumerate(o.inputs):
            axis = getattr(o.builtinOptions, "axis", 0) if _code(model, o) == OP.GATHER else 0
            (by_row if BY_ROW.get(_code(model, o)) == at and not axis else other).add(int(i))
    return {i for i in by_row - other if graph.tensors[i].buffer or b":" in (graph.tensors[i].name or b"")}


def _signature(s):
    return s.signatureKey, s.subgraphIndex, *[[(p.name, p.tensorIndex) for p in ports or []] for ports in (s.inputs, s.outputs)]


def _plain(options):
    """The fields of some options as they can be compared."""
    if options is None:
        return None
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(options).items()}


def _operator(model, o, swap=None):
    options, more = _plain(o.builtinOptions), _plain(o.builtinOptions2)
    if _code(model, o) == OP.RESHAPE and len(o.inputs) > 1 and options:
        options.pop("newShape", None)  # the runtime goes by the input
    if more and more.get("compositeAttributes") is not None:
        raw = flexbuffers.Loads(bytes(bytearray(more["compositeAttributes"])))
        more["compositeAttributes"] = swap.attributes(more["name"], raw) if swap else raw
    return _code(model, o), list(map(int, o.inputs)), list(map(int, o.outputs)), options, more, None if o.customOptions is None else bytes(bytearray(o.customOptions))

"""Reads the graphs of a finished model: tensors, constants, operators and the bodies of composites.

Only what is asked for is read. A weight matrix is known by the place of its numbers in the file; the numbers stay where they are.
"""
from functools import cached_property

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import whole_groups
from .container import Table
from .errors import Refused, Unusable
from .lengths import Unsure

OPERATORS = {v: k for k, v in vars(tfl.BuiltinOperator).items() if isinstance(v, int)}
TYPES = {v: k for k, v in vars(tfl.TensorType).items() if isinstance(v, int)}
NUMPY = {"FLOAT32": "<f4", "FLOAT16": "<f2", "INT32": "<i4", "INT64": "<i8", "BOOL": "?"}
BITS = {"FLOAT32": 32, "FLOAT16": 16, "INT8": 8, "INT4": 4, "INT2": 2, "INT32": 32, "INT64": 64, "BOOL": 8}
OUTSIDE = "tflite_weights"  # the group of weights that lie in a section of their own; ":<model type>" names another model's


class Tensor:
    def __init__(self, model, table, index):
        self.model, self.table, self.index = model, table, index
        self.shape = tuple(model.sizes.get(x, x) for x in table.numbers(0).tolist())
        self.type = TYPES.get(table.number(1, "b"), "unknown")

    @cached_property
    def name(self):
        return self.table.text(3) or f"tensor {self.index}"

    @cached_property
    def place(self):
        """(position in the file, bytes, section) of the numbers of a constant; None where there are none."""
        if outside := self.table.number(10, "I"):
            return self.model.outside(outside)
        return self.model.buffer(self.table.number(2, "I"))

    def values(self):
        """The numbers of a small constant, in the shape that it has in the file: `sizes` changes the shapes of what is computed, not of what is stored.
        Only of the row 0, 1, 2 and so on, the numbers of the slots, the front is taken, as the runtime does where it puts in another length."""
        if self.type not in NUMPY:
            raise Refused(f"The constant {self.name} has the type {self.type}, which this tool does not know.")
        at, count, _ = self.place
        numbers, shape = np.frombuffer(self.model.source.read(at, count), NUMPY[self.type]), self.table.numbers(0)
        if numbers.size != np.prod(shape, dtype=np.int64):
            raise Unusable(f"the constant {self.name} has {numbers.size} numbers, which does not fit its size {shape.tolist()}")
        numbers = numbers.reshape(shape)
        if self.type == "INT32" and numbers.size <= 8:  # a longer one says no shape: its numbers are places, not lengths
            for old, new in self.model.sizes.items():
                numbers = np.where(numbers == old, new, numbers)
        elif self.type == "INT32" and (short := (self.model.sizes | self.model.unsure).get(numbers.size)) and np.array_equal(numbers.reshape(-1), np.arange(numbers.size)):
            numbers = numbers[..., :short]
        return numbers

    @property
    def quantization(self):
        return self.table.table(4)


class Operator:
    """`kind` is the name of a composite, or that of an ordinary operator. A missing input is None."""

    added = False  # whether the reader has put it there, see Graph.exchange

    def __init__(self, model, tensors, table, at=0):
        self.at = at  # its place in the list of the file
        self.opcodeIndex = table.number(0, "I")
        code = model.codes[self.opcodeIndex]
        self.options, self.body, self.attributes = table.table(4), None, {}
        self.kind = code
        if code in ("custom operator gated_delta_update", "custom operator moe"):
            raw = bytes(table.numbers(5, "u1"))
            try:
                self.attributes = flexbuffers.Loads(raw) if raw else {}
            except (ValueError, IndexError, TypeError):
                raise Refused(f"Check the options of {code}, which cannot be read.") from None
        if code == "STABLEHLO_COMPOSITE":
            details = table.table(12)
            raw = bytes(details.numbers(2, "u1"))
            self.kind, self.body = details.text(0), details.number(1, "i")
            self.attributes = flexbuffers.Loads(raw) if raw else {}
        self.inputs = [None if x < 0 else tensors[x] for x in table.numbers(1).tolist()]
        self.outputs = [tensors[x] for x in table.numbers(2).tolist()]
        if code == "FULLY_CONNECTED" and len(self.inputs) > 1 and self.inputs[1] and self.inputs[1].type == "INT2":
            self.inputs[1].version = model.versions[self.opcodeIndex]

    def option(self, field, kind="i", default=0):
        return default if self.options is None else self.options.number(field, kind, default)


class Added(Tensor):
    """A tensor that no file holds: a port in the order that the tool reads, or the order of the axes."""

    name, quantization = "added", None

    def __init__(self, model, type, shape, numbers=None):
        self.model, self.type, self.shape, self.numbers = model, type, tuple(shape), numbers
        self.place = None if numbers is None else (0, numbers.nbytes, None)

    def values(self):
        return self.numbers


class Exchange(Operator):
    """An operator that no file holds: it exchanges the last two axes."""

    added = True

    def __init__(self, x, y):
        self.kind, self.options, self.body, self.attributes = "TRANSPOSE", None, None, {}
        self.inputs, self.outputs = [x, Added(x.model, "INT32", (4,), np.array([0, 1, 3, 2], "i4"))], [y]


class Graph:
    def __init__(self, model, table):
        self.model = model
        tensors = [Tensor(model, t, i) for i, t in enumerate(table.tables(0))]
        self.inputs = [tensors[i] for i in table.numbers(1).tolist()]
        self.outputs = [tensors[i] for i in table.numbers(2).tolist()]
        self.operators = read_directly([Operator(model, tensors, t, i) for i, t in enumerate(table.tables(3))])
        self.tensors = tensors
        self.ports = {}  # those that `exchange` has made

    def exchange(self, inner, entering):
        """Puts a transposition of the last two axes between a cache and the graph, next to the operator that reads or makes it. Returns the new port."""
        if (id(inner), entering) not in self.ports:
            *first, a, b = inner.shape
            port = self.ports[id(inner), entering] = Added(self.model, inner.type, (*first, b, a))
            touches = lambda o: any(t is inner for t in (o.inputs if entering else o.outputs))
            at = next((i for i, o in enumerate(self.operators) if touches(o)), 0)
            self.operators.insert(at if entering else at + 1, Exchange(port, inner) if entering else Exchange(inner, port))
            ends = self.inputs if entering else self.outputs
            ends[:] = [port if t is inner else t for t in ends]
        return self.ports[id(inner), entering]

    @cached_property
    def made(self):
        return {id(t) for o in self.operators for t in o.outputs} | {id(t) for t in self.inputs}


def read_directly(operators):
    """The operators of a graph, with every matrix of 16 bits read as it is stored. The runtime has no product with such a matrix (tflite/kernels/
    fully_connected.cc), so in a file a DEQUANTIZE makes 32 bits of it. A CPU and a GPU work that out once, when they open the file."""
    half = {id(o.outputs[0]): o.inputs[0] for o in operators if o.kind == "DEQUANTIZE" and o.inputs[0].type == "FLOAT16" and o.inputs[0].place}
    filters = {o.inputs[1] for o in operators if o.kind == "DEPTHWISE_CONV_2D"}
    for o in operators:
        if o.kind == "DEQUANTIZE" and o.outputs[0] in filters and o.inputs[0].type == "INT8" and o.inputs[0].place:
            if o.inputs[0].shape != o.outputs[0].shape or o.outputs[0].type != "FLOAT32":
                raise Refused("The convolution must widen its filter to 32 bits without changing its shape.")
            half[id(o.outputs[0])] = o.inputs[0]
    for o in operators:
        o.inputs = [half.get(id(t), t) for t in o.inputs]
    return [o for o in operators if id(o.outputs[0]) not in half]


SAME_PORT = {"token_ids": "tokens"}  # another name that some exporters give to an input


class Signature:
    """A graph that can be called: its ports by name.

    Some exporters keep the values in the cache in the order of the keys, [1, heads, slots, width]. Their last two axes are exchanged here,
    so that the rest of the tool reads one order only, [1, heads, width, slots]."""

    def __init__(self, model, table):
        self.name = table.text(2)
        self.graph = model.graph(table.number(4, "I"))
        ports = lambda field: {SAME_PORT.get(p.text(0), p.text(0)): self.graph.tensors[p.number(1, "I")] for p in table.tables(field)}
        self.inputs, self.outputs = ports(0), ports(1)
        if "logits" in self.outputs:
            if not self.outputs["logits"].shape:
                raise Refused(f"The scores of {self.name} are a single number. They need a row with one number for each token.")
            self.row = self.outputs["logits"].shape[-1]  # as the file gives it, with any filling
            scores = whole_groups.real(self.graph, self.outputs["logits"])
            self.graph.outputs[:] = [scores if x is self.outputs["logits"] else x for x in self.graph.outputs]
            self.outputs["logits"] = scores
        if "custom operator moe" in model.codes and not hasattr(self.graph, "layer_ops"):
            from .awake import layers
            self.graph.layer_ops = layers(self.graph, self.name)
        keys = self.inputs.get("kv_cache_k_0")
        for ends in (self.inputs, self.outputs) if keys and len(keys.shape) == 4 and keys.shape[2] != keys.shape[3] else ():
            for name, tensor in ends.items():
                if name.startswith("kv_cache_v_") and tensor.shape == keys.shape:
                    ends[name] = self.graph.exchange(tensor, entering=ends is self.inputs)


class Model:
    """One TFLite model at position `base` of a source. `sections` maps the name of a group of outside weights to a Section.

    `sizes` replaces sizes in all shapes: {32771: 331} gives the model a cache of 331 slots, as the runtime does with the length of the
    context that it is asked for. One that is Unsure is not replaced here: simulate.py settles its places as it runs the graph.
    """

    copy_casts = False
    router_scores = False

    def __init__(self, source, base=0, sections=None, sizes=None):
        self.source, self.base, self.sections = source, base, sections or (lambda group: None)
        self.unsure = {n: short for n, short in (sizes or {}).items() if isinstance(short, Unsure)}
        self.sizes = {n: short for n, short in (sizes or {}).items() if n not in self.unsure}
        self.table = Table.root(source, base)
        self.codes, self.versions = [], []
        for c in self.table.tables(1):
            number = max(c.number(0, "b"), c.number(3, "i"))
            self.versions.append(c.number(2, "i", 1))
            self.codes.append("custom operator " + c.text(1) if c.vector(1)[1] else OPERATORS.get(number, f"operator {number}"))
        self._subgraphs, self._graphs = self.table.tables(2), {}
        self._buffers_at, self._buffer_count = self.table.vector(4)

    @cached_property
    def signature_names(self):
        return [t.text(2) for t in self.table.tables(7)]

    def signature(self, name):
        call = Signature(self, self.table.tables(7)[self.signature_names.index(name)])
        if self.router_scores and any(key.startswith("unnamed_output_") for key in call.outputs):
            from .kinds import omit_scores

            omit_scores(call)
        if name in getattr(self, "counted", {}) and not hasattr(call.graph, "counted"):
            from .linear_counts import share_products

            call.graph.counted = self.counted[name]
            share_products(call.graph, call.graph.counted)
        return call

    def graph(self, index):
        if index not in self._graphs:
            if not 0 <= index < len(self._subgraphs):
                raise Unusable("the graph is damaged: it names a part that it does not have")
            self._graphs[index] = Graph(self, self._subgraphs[index])
        return self._graphs[index]

    def operators(self, index):
        """Read both option unions, including lists. Skip the casts added by packing."""
        from .fields import content

        sub = tfl.Model.GetRootAs(self.source.data, self.base).Subgraphs(index)
        return [(op.kind, content(sub.Operators(op.at), omit=("opcodeIndex",)))
                for op in self.graph(index).operators if not op.added]

    def check_constants(self, proved):
        """Packing binds weights and appends scales. Constants keep their tensor numbers, even in composite bodies."""
        if len(self._subgraphs) != len(proved._subgraphs):
            raise Refused("The file has a different number of graphs than the proof.")
        for i in range(len(self._subgraphs)):
            if self.operators(i) != proved.operators(i):
                raise Refused(f"The operators of graph {i} changed during packing.")
            written = self.graph(i).tensors
            for t in proved.graph(i).tensors:
                if not t.place:
                    continue
                other = written[t.index] if t.index < len(written) else None
                if (other is None or not other.place or other.type != t.type or other.shape != t.shape
                        or self.source.read(*other.place[:2]) != proved.source.read(*t.place[:2])):
                    raise Refused(f"Constant {t.index} in graph {i} differs from the one proved.")

    def buffer(self, index):
        if not index:
            return None
        if index >= self._buffer_count:
            raise Unusable("the graph is damaged: it names a buffer that it does not have")
        at = self._buffers_at + 4 * index
        table = Table(self.source, self.base, at + int(np.frombuffer(self.source.read(at, 4), "<u4")[0]))
        if (offset := table.number(1, "Q")) > 1:  # numbers behind the graph, as files above two gigabytes have them
            return self.base + offset, table.number(2, "Q"), None
        at, count = table.vector(0)
        return (at or 0), count, None

    @cached_property
    def _outside(self):
        groups = [g.text(0) for g in self.table.tables(8)]
        return {t.number(0, "I"): (groups[t.number(1, "I")], t.number(2, "Q"), t.number(3, "Q")) for t in self.table.tables(9)}

    def outside_at(self, number):
        """(group, offset, bytes) of outside weights, as the graph lists them; the section that holds them need not be there."""
        if number not in self._outside:
            raise Unusable("the graph is damaged: it names outside weights that it does not list")
        return self._outside[number]

    def outside(self, number):
        group, offset, count = self.outside_at(number)
        section = self.sections(group)
        if section is None or section.begin + offset + count > section.end:
            raise Unusable(f"the weights of the group {group} are not in the file")
        return section.begin + offset, count, section


def constant(graph, tensor):
    """Whether a tensor holds numbers of the file: no operator makes it, and it is no input."""
    return tensor is not None and id(tensor) not in graph.made and tensor.place is not None


class GraphNotes:
    """Only copy notes whose contents do not depend on the numbering of the old graph."""

    def __init__(self, old, safe):
        self.old, self.keep, self.omitted = old, [], []
        for entry in old.table.tables(6):
            name = entry.text(0)
            if name in safe:
                self.keep.append((name, entry.number(1, "I")))
            else:
                self.omitted.append(name or "unnamed metadata")
        if old.table.vector(5)[1]:
            self.omitted.append("metadata_buffer")

    def __call__(self, model):
        model.description = self.old.table.text(3) or None
        buffers = {0: 0}
        for name, index in self.keep:
            if index not in buffers:
                at, size, _ = self.old.buffer(index)
                buffer = tfl.BufferT()
                buffer.data = np.frombuffer(self.old.source.read(at, size), "u1")
                buffers[index] = len(model.buffers)
                model.buffers.append(buffer)
            note = tfl.MetadataT()
            note.name, note.buffer = name, buffers[index]
            if model.metadata is None:
                model.metadata = []
            model.metadata.append(note)

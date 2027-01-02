"""Writes a .litertlm file from a graph and the weights that belong to it.

    write_file(path, graph, matrices, sections)

graph      the bytes of decoder.write_graph; it names every weight it wants "weight:<name>"
matrices   {name: Matrix}, under the names of record.py; q, k, v and gate, up stay apart, this file stacks them where the graph wants it
sections   everything else in the file, in order: [(kind, {note: value}, bytes)], kinds by the name or the number in the format

A joined matrix is the rows of its parts, one below the other, with their scales. Only a planned token lookup changes its scales. The same input
gives the same bytes on every machine, so there is no clock and no random number in the file.
"""
import hashlib
import math
import os
import shutil
import struct
import tempfile
import uuid
from datetime import datetime, timezone
from functools import cached_property

import flatbuffers
import numpy as np
from litert_lm_builder import litertlm_header_schema_py_generated as header
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import tiles
from . import progress
from .container import HEADER_AT, KIND, MAGIC
from .errors import Refused, Unusable
from .forms import OLDEST_RUNTIME
from .graph import WEIGHT
from .old_graph import OUTSIDE
from .oldest import notes_about_model, oldest_runtime, with_oldest_runtime
from .stored import StoredFilter
from .publish import give_name, is_still

VERSION = 1, 9, 0  # of the container: the one that knows sections of weights
PAGE = 16384  # a section begins at a multiple of this
ALIGN = 64  # and a matrix inside the section of weights at a multiple of this
RUN = 1 << 26  # bytes that are held in memory at once
ORIGIN = "made_by", "made_from", "made_with"
GRAPH = "graph_made_with"
MADE = *ORIGIN, GRAPH
FIRST_ID = 1 << 31  # outside weights are numbered from here
JOINED = {"qkv": ("q", "k", "v"), "gu": ("gate", "up"), "gu_bias": ("gate_bias", "up_bias"), "qkv_bias": ("q_bias", "k_bias", "v_bias"),
          "zba": ("z", "b", "a"), "ba": ("b", "a"), "in_proj": ("z", "channels", "dt")}
JOINED.update({name + "_control": (name + "_forget", name + "_gain") for name in ("q", "k", "v", "mlp")})
JOINED.update(query_parts=("q", "rel", "sink", "gate_attn"), attention_parts=("q", "rel", "sink", "gate_attn", "k", "v"))
STORED = {2: tfl.TensorType.INT2, 4: tfl.TensorType.INT4, 8: tfl.TensorType.INT8, 16: tfl.TensorType.FLOAT16, 32: tfl.TensorType.FLOAT32}
SHARED = "<f4", "<i8"  # scales and zero points
LONGEST_SHAPE = 8  # a list that is no longer may be one of sizes or places


class Builder(flatbuffers.Builder):
    """Starts data at multiples of 16 bytes, and stores equal rows of scales and zero points once: every signature names the same matrices.

    No other list is stored once. The runtime puts the real length into a shape where it lies in the file (UpdateMagicNumberInDimensions in
    LiteRT); if the inputs of an operator were the same bytes, that operator would read another tensor from then on."""

    def __init__(self):
        super().__init__(1 << 20)
        self.seen = {}

    def CreateNumpyVector(self, x):
        if x.dtype.itemsize > 1:
            if x.dtype.str not in SHARED or x.size <= LONGEST_SHAPE:
                return super().CreateNumpyVector(x)
            key = x.dtype.str, x.size, hashlib.sha256(x.tobytes()).digest()
            if key not in self.seen:
                self.seen[key] = super().CreateNumpyVector(x)
            return self.seen[key]
        self.StartVector(1, x.size, 16)
        self.head = self.Head() - x.size
        self.Bytes[self.Head() : self.Head() + x.size] = x.tobytes()
        self.vectorNumElems = x.size
        return self.EndVector()


def packed(item, identifier=None):
    try:
        b = Builder()
        b.Finish(item.Pack(b), file_identifier=identifier)
    except flatbuffers.builder.BuilderSizeError:
        raise Refused("The graph exceeds the 2 GiB limit. Try fewer prompt graphs or larger blocks of weights per scale.") from None
    return bytes(memoryview(b.Bytes)[b.Head():])


def scale_layout(m):
    """The delegate refuses a block scale tensor with just one block per row."""
    block = getattr(m, "block", 0)
    return (0, 32) if block and block == m.shape[1] else (block, m.scale_bits)


def as_packed(m, scales):
    """Scales of the matrix `m` as a new file holds them."""
    if m.scale_bits == 16 and scale_layout(m)[1] == 32:
        return np.frombuffer(scales, "<f2").astype("<f4").tobytes()
    return scales


def packed_scales(m, start, count):
    return as_packed(m, m.scales(start, count))


class Weight:
    """What the graph calls by one name: one matrix, or the rows of several."""

    def __init__(self, name, matrices):
        self.name = name
        layer, _, role = name.rpartition(".")
        names = [name] if name in matrices else [f"{layer}.{n}" for n in JOINED.get(role, ())]
        if not names or any(n not in matrices for n in names):
            raise Unusable(f"the graph asks for the weight {name}, which the model does not have")
        self.parts = [matrices[n] for n in names]
        self.schemes = {(m.bits, *scale_layout(m)) for m in self.parts}
        self.is_row = role not in ("a", "b", "ba") and all(m.shape[0] == 1 for m in self.parts)
        widths = {m.shape[1] for m in self.parts}
        if len(self.schemes) != 1 or (len(widths) != 1 and not self.is_row):
            raise Refused(f"{' and '.join(n.split('.')[-1] for n in names)} of layer {layer} are stored in different ways, so they can not be joined.")
        self.shape = (1, sum(m.shape[1] for m in self.parts)) if self.is_row else (sum(m.shape[0] for m in self.parts), widths.pop())
        self.bits, self.block, self.scale_bits = self.schemes.pop()
        self.identity = tuple(getattr(m, "identity", id(m)) for m in self.parts)  # a tied table and head are one weight

    @property
    def size(self):
        return self.shape[0] * self.shape[1] * self.bits // 8

    def codes(self):
        """The stored numbers, some rows at a time."""
        for m in self.parts:
            rows = max(1, min(RUN, tiles.current.get().bytes) * 8 // (m.shape[1] * m.bits))
            for start in range(0, m.shape[0], rows):
                yield m.codes(start, min(rows, m.shape[0] - start))

    def scales(self):
        data = b"".join(bytes(packed_scales(m, 0, m.shape[0])) for m in self.parts)
        if self.name == "embed" and (power := getattr(self.parts[0], "lookup_power", 0)):
            from .table_lift import raised
            return raised(np.frombuffer(data, f"<f{self.scale_bits // 8}"), power).tobytes()
        return data


class Scales:
    """A second outside buffer for the scales of a blockwise matrix."""

    def __init__(self, weight):
        self.weight = weight
        self.name, self.identity = weight.name + "_scales", (weight.identity, "scales")
        self.size = weight.shape[0] * (weight.shape[1] // weight.block) * weight.scale_bits // 8

    def codes(self):
        yield self.weight.scales()


class Pile:
    """Matrices that lie one behind the other, each at a multiple of ALIGN."""

    def __init__(self):
        self.size, self.chunks = 0, []

    def add(self, w):
        """Where the matrix begins."""
        gap = -self.size % ALIGN
        self.chunks.append((bytes(gap), w))
        self.size += gap + w.size
        return self.size - w.size

    def pieces(self):
        for gap, w in self.chunks:
            yield gap
            yield from w.codes()


class Binder:
    """Puts the weights into a graph. Rows of numbers and scales go into the graph, matrices into a section of their own.

    A matrix of 16 bits goes behind the graph, into the same section, and a DEQUANTIZE makes 32 bits of it. That is the one way that both a CPU
    and a GPU take: no kernel multiplies with 16 bits as they are, and a GPU does not find the numbers of another section behind a DEQUANTIZE."""

    def __init__(self, graph, matrices, elsewhere=None, *, inline=False):
        self.inline = inline
        self.model = m = tfl.ModelT.InitFromPackedBuf(graph, 0)
        self.matrices, self.elsewhere = matrices, elsewhere or {}
        self.groups, self.outside, self.outside_of, self.weights = [OUTSIDE], [], {}, Pile()
        self.stored, self.buffers, self.behind, self.tail = {}, {}, [], Pile()
        self.views = {}
        if "layer_projection" in matrices:
            decode = next(s for s in m.signatureDefs if s.signatureKey == b"decode")
            for t in m.subgraphs[decode.subgraphIndex].tensors:
                if t.name.startswith(WEIGHT.encode()) and t.name.endswith(b".qkv"):
                    joined = t.name[len(WEIGHT):].decode()
                    layer = joined.rpartition(".")[0]
                    before = self.weight(layer + ".q").size
                    for part in ("k", "v"):
                        self.views[layer + "." + part] = joined, before
                        before += self.weight(layer + "." + part).size
        for g in m.subgraphs:
            for t in g.tensors:
                if t.shape is None:  # reading drops the empty shape of a scalar, and some runtimes refuse a scalar without it
                    t.shape = np.zeros(0, "<i4")
        for b in m.buffers[1:]:
            if b.data is None:  # and the data of a constant without elements
                b.data = np.zeros(0, "u1")
        for g in m.subgraphs:
            for t in list(g.tensors):
                if t.name.startswith(WEIGHT.encode()):
                    self.bind(g, t, t.name[len(WEIGHT) :].decode())
        if any(w.bits == 2 for w in self.stored.values()):
            self.product_versions()
        m.externalBuffers = self.outside
        m.externalBufferGroups = []
        for name in self.groups if self.outside else ():
            group = tfl.ExternalBufferGroupT()
            group.name = name
            m.externalBufferGroups.append(group)

    def product_versions(self):
        """Keep the original version on INT2 products, even where other products share an operator code."""
        codes = self.model.operatorCodes
        versions = {c.version: i for i, c in enumerate(codes) if c.builtinCode == tfl.BuiltinOperator.FULLY_CONNECTED}
        for g in self.model.subgraphs:
            for op in g.operators:
                code = codes[op.opcodeIndex]
                if code.builtinCode != tfl.BuiltinOperator.FULLY_CONNECTED:
                    continue
                t = g.tensors[op.inputs[1]]
                if t.type != STORED[2]:
                    continue
                version = max(getattr(getattr(m, "tensor", None), "version", code.version) for m in self.weight(t.name).parts)
                if version not in versions:
                    other = tfl.OperatorCodeT()
                    other.builtinCode = other.deprecatedBuiltinCode = code.builtinCode
                    other.version = version
                    versions[version] = len(codes)
                    codes.append(other)
                op.opcodeIndex = versions[version]

    def weight(self, name):
        if name not in self.stored:
            self.stored[name] = Weight(name, self.matrices)
        return self.stored[name]

    def buffer(self, key, data):
        if key not in self.buffers:
            b = tfl.BufferT()
            b.data = np.frombuffer(data(), "u1")
            self.model.buffers.append(b)
            self.buffers[key] = len(self.model.buffers) - 1
        return self.buffers[key]

    def bind(self, graph, tensor, name):
        if name.endswith(".a_log") and name not in self.matrices:
            rate = self.weight(name.removesuffix("a_log") + "rate")
            values = np.frombuffer(b"".join(rate.codes()), "<f4")
            if tuple(tensor.shape) != values.shape or not np.all(values < 0):
                raise Refused("The block needs one negative rate for each head.")
            tensor.buffer = self.buffer((rate.identity, "log"), lambda: np.log(-values.astype("f8")).astype("<f4").tobytes())
            tensor.name = name
            return
        w = self.weight(name)
        shape = tuple(int(n) for n in tensor.shape)
        if name.endswith(".fade"):
            from .pass_graph import fades
            values = np.frombuffer(b"".join(w.codes()), "<f4")
            tensor.buffer = self.buffer((w.identity, shape), lambda: fades(values, shape).tobytes())
            tensor.name = name
            return
        if getattr(w.parts[0], "inside", False):
            part = w.parts[0]
            made = getattr(part, "tensor_shape", None)
            if shape != (made or part.tensor.shape) or tensor.type != STORED[w.bits]:
                raise Refused(f"The expert weight {name} has changed size or type.")
            if made is None:
                tensor.name = name
            tensor.buffer = self.behind_the_graph(w)
            return
        if isinstance(w.parts[0], StoredFilter):
            self.filter(graph, tensor, w, shape)
            return
        # A four-row history has one row too many for a four-tap filter. Keep the whole
        # history, with zero weight on the oldest row, in both the CPU and GPU operators.
        if name.endswith(".filter") and w.is_row and shape[1:-1] in ((5,), (5, 1), (1, 5)) and w.shape[1] == 4 * shape[-1]:
            tensor.buffer = self.buffer((w.identity, "extended"), lambda: bytes(4 * shape[-1]) + b"".join(w.codes()))
            tensor.name = name
            return
        if name.endswith(".shared_gate") and w.bits in (16, 32) and shape == (4, w.shape[1]) and w.shape[0] == 1:
            if w.bits == 16:
                tensor = self.widened(graph, tensor, name)
                tensor.type = STORED[16]
            tensor.buffer = self.buffer((w.identity, "four_rows"), lambda: b"".join(w.codes()) + bytes(3 * w.size))
            tensor.name = name
            return
        filter_shape = name.endswith(".filter") and w.is_row and len(shape) in (3, 4) and shape[0] == 1
        if filter_shape:
            filter_shape = (len(shape) == 3 or 1 in shape[1:-1]) and math.prod(shape) == w.shape[1]
        # A row of numbers stays in its order, whichever axis it lies on. The gains of a draft model's heads lie on two: one row for each head of each layer.
        one_axis = w.is_row and math.prod(shape) == w.shape[1] and (max(shape) == w.shape[1] or name in ("draft.kn", "position") or getattr(w.parts[0], "inkling", False))
        column = (name.endswith(".sinks") and w.is_row and len(shape) == 4 and shape[0] == shape[3] == 1
                  and shape[1] * shape[2] == w.shape[1] and w.bits == 32)
        if shape != w.shape and not filter_shape and not one_axis and not column:
            raise Unusable(f"the graph wants {name} as {list(shape)}, and the model has {list(w.shape)}")
        if w.bits == 16:
            tensor = self.widened(graph, tensor, name)
        router = name.endswith(".expert_router")
        tensor.name, tensor.type = WEIGHT + name if router else name, STORED[w.bits]
        tensor.quantization = tfl.QuantizationParametersT()
        if w.scale_bits:
            self.scale(graph, tensor, w)
        if w.is_row:
            tensor.buffer = self.buffer((w.identity, "codes"), lambda: b"".join(map(bytes, w.codes())))
        elif self.inline or router or w.bits == 16 or w.bits == 32 and (name == "embed" or name.startswith("book_") or w.identity in self.buffers):
            # A GPU reads a table of 32-bit floats, for tokens or as a factor of a product, only where it lies in the section of the graph.
            tensor.buffer = self.behind_the_graph(w)
        else:
            tensor.externalBuffer = self.place(w)

    def filter(self, graph, tensor, w, shape):
        """The CPU body widens the original bytes. The kernel takes a constant of 32 bits."""
        f, = w.parts
        width = f.tensor.shape[-1]
        if shape == (1, 4, width):
            tensor.name = w.name
            tensor.buffer = self.buffer((w.identity, "float"), lambda: f.floats().tobytes())
            return
        if shape != (1, 4, 1, width):
            raise Refused("A convolution with a filter of signed bytes needs a history of three projections.")
        stored = self.widened(graph, tensor, w.name, 5)
        stored.name, stored.type = w.name, STORED[8]
        stored.buffer = self.buffer((w.identity, "codes"), lambda: f.codes(0, 1))
        q = stored.quantization = tfl.QuantizationParametersT()
        q.quantizedDimension, q.zeroPoint, q.scale = 3, np.zeros(width, "<i8"), np.frombuffer(f.scales(0, 1), "<f4")

    def widened(self, graph, tensor, name, version=3):
        """A new tensor and the DEQUANTIZE that makes the 32 bits of `tensor` from it: see read_directly in old_graph.py."""
        half, op, codes = tfl.TensorT(), tfl.OperatorT(), self.model.operatorCodes
        half.shape, half.hasRank, tensor.name = tensor.shape, True, name + "_as_32_bits"
        if codes[-1].builtinCode != tfl.BuiltinOperator.DEQUANTIZE or codes[-1].version != version:
            code = tfl.OperatorCodeT()
            code.builtinCode = code.deprecatedBuiltinCode = tfl.BuiltinOperator.DEQUANTIZE
            code.version = version  # 3 for half precision, 5 for one scale per channel
            codes.append(code)
        op.opcodeIndex, op.inputs, op.outputs = len(codes) - 1, [len(graph.tensors)], [next(i for i, t in enumerate(graph.tensors) if t is tensor)]
        graph.tensors.append(half)
        graph.operators.insert(0, op)
        return half

    def behind_the_graph(self, w):
        """The number of the buffer of a matrix that lies in the section of the graph, behind it."""
        if w.identity not in self.buffers:
            b = tfl.BufferT()
            b.offset, b.size = ALIGN + self.tail.add(w), w.size  # counted from the end of the graph, until `graph` knows where that is
            self.behind.append(b)
            self.model.buffers.append(b)
            self.buffers[w.identity] = len(self.model.buffers) - 1
        return self.buffers[w.identity]

    def scale(self, graph, tensor, w):
        if not w.block:
            return row_scales(tensor, w)
        if w.bits == 2 and getattr(w.parts[0], "external_scales", False):
            block_scale(graph, tensor, w, external=self.place(Scales(w)))
        else:
            block_scale(graph, tensor, w, self.buffer((w.identity, "scales"), w.scales))

    def place(self, w):
        """The number of the outside buffer that holds a matrix."""
        if w.identity not in self.outside_of:
            x = tfl.ExternalBufferT()
            x.id, x.length = FIRST_ID + len(self.outside), w.size
            if w.name in self.elsewhere:
                model_type, x.offset = self.elsewhere[w.name]
                group = f"{OUTSIDE}:{model_type}"
                if group not in self.groups:
                    self.groups.append(group)
                x.group = self.groups.index(group)
            elif w.name in self.views:
                joined, offset = self.views[w.name]
                index = self.place(self.weight(joined)) - FIRST_ID
                x.id = FIRST_ID + len(self.outside)
                x.group, x.offset = 0, self.outside[index].offset + offset
            else:
                x.group, x.offset = 0, self.weights.add(w)
            self.outside.append(x)
            self.outside_of[w.identity] = x.id
        return self.outside_of[w.identity]

    @cached_property
    def graph_header(self):
        """Only the FlatBuffer, with the places of the constants behind it."""
        graph = packed(self.model, b"TFL3")
        if self.behind:
            size = -(-len(graph) // ALIGN) * ALIGN
            del graph
            for b in self.behind:
                b.offset += size - ALIGN
            graph = packed(self.model, b"TFL3")  # a place takes the same room whatever it is, so the graph is as long as before
            graph += bytes(size - len(graph))
        return graph

    def graph(self):
        """The section of the graph, in pieces."""
        yield self.graph_header
        yield from self.tail.pieces()


def row_scales(tensor, w):
    q = tensor.quantization
    q.scale = np.frombuffer(w.scales(), "<f4" if w.scale_bits == 32 else "<f2").astype("<f4")
    if w.bits != 2 or any(getattr(m, "zeros", True) for m in w.parts):
        q.zeroPoint = np.zeros(w.shape[0], "<i8")


def block_scale(graph, tensor, w, buffer=0, *, external=0):
    """A separate tensor of scales, shared by all signatures through its buffer."""
    q = tensor.quantization
    name = tensor.name.decode() if isinstance(tensor.name, bytes) else tensor.name
    if not name:
        name = f"tensor {graph.tensors.index(tensor)}"
    s = tfl.TensorT()
    s.name, s.type, s.hasRank = name + "_scales", STORED[w.scale_bits], True
    s.shape = np.array([w.shape[0], w.shape[1] // w.block], "<i4")
    s.quantization = tfl.QuantizationParametersT()
    s.buffer, s.externalBuffer = buffer, external
    q.detailsType, q.details = tfl.QuantizationDetails.BlockwiseQuantization, tfl.BlockwiseQuantizationT()
    q.details.scales, q.details.zeroPoints, q.details.blockSize = len(graph.tensors), -1, w.block
    graph.tensors.append(s)


def pair(key, value):
    """A note of the header. A value that is no text comes as (type, number)."""
    p = header.KeyValuePairT()
    kind, value = ("StringValue", value) if isinstance(value, str) else value
    p.key, p.valueType, p.value = key, getattr(header.VData, kind), getattr(header, kind + "T")()
    p.value.value = value
    return p


def head(system, sections):
    """The header: `sections` are (kind, notes, begin, end)."""
    h = header.LiteRTLMMetaDataT()
    h.systemMetadata, h.sectionMetadata = header.SystemMetadataT(), header.SectionMetadataT()
    h.systemMetadata.entries = [pair(k, v) for k, v in system.items()]
    h.sectionMetadata.objects = []
    for kind, notes, begin, end in sections:
        s = header.SectionObjectT()
        s.items, s.dataType = [pair(k, v) for k, v in notes.items()], kind if isinstance(kind, int) else getattr(KIND, kind)
        s.beginOffset, s.endOffset = begin, end
        h.sectionMetadata.objects.append(s)
    return packed(h)


def write_file(path, graph, matrices, sections, items=None, at=None, system=None, elsewhere=None, describe=None, runtime=OLDEST_RUNTIME,
               *, check_space=False, test_space=False):
    """Writes the file and returns {"bytes": size, "sha256": hash}.

    items      the notes of the graph's section; its model type names the section of the weights too
    at         the place of the graph among the sections; the last one if none is given. The weights follow it, if some lie outside.
    system     notes about the whole file, {key: value}
    elsewhere  {name: (model type, offset)} for matrices that lie in the weights of another model, in one of `sections`
    describe   describe(model) may add what the old graph says about its origin
    runtime    the first version of LiteRT-LM that takes the graph
    """
    room = (lambda size: need_room(path, size, size if test_space else 0)) if check_space else None
    parts = file_parts(graph, matrices, sections, items, at, elsewhere, describe, runtime, room=room)
    return write_sections(path, parts, system)


def file_parts(graph, matrices, sections, items, at, elsewhere, describe, runtime, weight_notes=None, *, room=None):
    """The sections ready to write, with the matrices joined as the graph asks for them."""
    items = dict(items or {})
    items.setdefault("model_type", "tf_lite_prefill_decode")
    bound = Binder(graph, matrices, elsewhere)
    if describe:
        describe(bound.model)
    ready = [(kind, dict(notes), with_oldest_runtime(kind, data, runtime)) for kind, notes, data in sections]
    parts = [(kind, notes, lambda d=data: (d,)) for kind, notes, data in ready]
    own = [("TFLiteModel", items, bound.graph)]
    notes = {k: v for k, v in (weight_notes or {}).items() if k not in ("sha256", "model_type")}
    if bound.weights.chunks:
        own.append(("TFLiteWeights", notes | {"model_type": items["model_type"]}, bound.weights.pieces))
    else:
        controls = {"model_type", "backend_constraint", "prefer_activation_type", "model_spread", "model_rounding", "nemotron_h"}
        for key, value in notes.items():
            if key.lower() not in controls:
                items.setdefault(key, value)
    at = len(parts) if at is None else at
    parts[at:at] = own
    if room:
        sizes = [len(data) for _, _, data in ready]
        own_sizes = [len(bound.graph_header) + bound.tail.size]
        if bound.weights.chunks:
            own_sizes.append(bound.weights.size)
        sizes[at:at] = own_sizes
        room(file_size(sizes))
    return parts


def next_page(end):
    return -(-end // PAGE) * PAGE


def file_size(sizes):
    """Mirrors the section placement, including the header page and gaps."""
    end = PAGE
    for size in sizes:
        end = next_page(end) + size
    return end


def write_sections(path, parts, system=None, container_version=VERSION, *, keep_notes=()):
    """Writes any sections, [(kind, notes, function that gives the data piece by piece)], and returns {"bytes": size, "sha256": hash}.

    The file gets an id from the section hashes. Each section gets a sha256 note unless its index is in keep_notes."""
    if os.path.exists(path):
        raise Unusable(f"{path} is there already; this tool never writes over a file")
    part = f"{path}.part"
    try:
        f = open(part, "xb")
    except FileExistsError:
        raise Unusable(f"{part} is there already: another run is writing it, or an earlier one was stopped; remove it or choose another name") from None
    except OSError as e:
        raise Unusable(f"{path} can not be written: {e}") from None
    mine = os.fstat(f.fileno())
    try:
        with f:
            if "FAST_TUNE_ROUND" in os.environ:
                from .tune_round import made

                made(part, path)
            table, begin = [], PAGE
            for kind, notes, pieces in parts:
                f.seek(begin)
                digest = hashlib.sha256()
                for piece in pieces():
                    if f.write(piece) != memoryview(piece).nbytes:
                        raise OSError("Only part of a section was written.")
                    digest.update(piece)
                    del piece  # a view must not keep the previous expert bank alive
                table.append((kind, {**notes, "sha256": digest.hexdigest()}, begin, f.tell()))
                begin = next_page(f.tell())
            system = stamped(system or {}, table)
            for index in keep_notes:
                kind, _, start, end = table[index]
                table[index] = (kind, parts[index][1], start, end)
            data = head(system, table)
            if HEADER_AT + len(data) > PAGE:
                raise Unusable("the header of the new file is too long")
            f.seek(0)
            # The header declares the whole page. So `replace` can lay the table of a later file behind this one and change one byte to point there.
            header = MAGIC + struct.pack("<4IQ", *container_version, 0, PAGE) + data
            if f.write(header) != len(header):
                raise OSError("Only part of the header was written.")
            end = max([PAGE, *(stop for *_, stop in table)])
            if f.seek(0, os.SEEK_END) < end:  # the last part is empty, or there is none
                f.truncate(end)
            f.flush()
            os.fsync(f.fileno())
            mine = os.fstat(f.fileno())
            if not is_still(mine, part):
                raise Unusable(f"{part} was removed or replaced while this run was writing it. Run the command again with another output name.")
    except BaseException as e:
        try:
            if os.path.samestat(mine, os.lstat(part)):  # a run that began since may have its own there
                os.remove(part)
        except FileNotFoundError:
            pass
        if isinstance(e, OSError):
            raise Unusable(f"{path} can not be written: {e}") from None
        raise
    try:
        give_name(part, path)
    except OSError as e:
        raise Unusable(f"{path} can not be written: {e}") from None
    with progress.during("hashing the new file"):
        return {"bytes": os.path.getsize(path), "sha256": digest_of(path)}


def need_room(path, size, for_test=0):
    """Compares the free space with what will be written: the file, and what its test puts into the folder for temporary files for a while."""
    folder, temporary = os.path.dirname(path) or ".", tempfile.gettempdir()
    together = os.stat(folder).st_dev == os.stat(temporary).st_dev
    for place, wanted, what in ((folder, size + for_test * together, "the new file"), (temporary, for_test, "the test")):
        free = shutil.disk_usage(place).free
        if free < wanted:
            raise Unusable(f"there is not enough room in {place}: {what} needs {wanted / 1e9:.1f} GB, and {free / 1e9:.1f} GB are free")


def stamped(system, table):
    """The notes about the file with an id that follows from its content. A date is written only if SOURCE_DATE_EPOCH gives one."""
    out = {k: v for k, v in system.items() if k not in ("uuid", "creation_timestamp")}
    content = hashlib.sha256("".join(notes["sha256"] for _, notes, _, _ in table).encode()).digest()
    out["uuid"] = str(uuid.UUID(bytes=content[:16], version=5))
    if seconds := os.environ.get("SOURCE_DATE_EPOCH"):
        out["creation_timestamp"] = datetime.fromtimestamp(int(seconds), timezone.utc).isoformat()
    return out

def digest_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while piece := f.read(min(RUN, tiles.current.get().bytes)):
            digest.update(piece)
            del piece
    return digest.hexdigest()

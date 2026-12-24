"""Changes the tables of a model and writes them anew.

    model = read_tables(graph)       the tables as objects
    take_out(model, claims)          operators and outputs go
    buffers = sweep(model, before)   and what had a reader before (Uses(model), taken before the change) and has none now
    pieces = written(model, places)  the bytes

The numbers of constants are never held here: a Place says where they lie in the old file, and the new one gets them from there.
"""
import struct

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_inplace import is_body
from .pack import Builder

ALIGN = 16  # the numbers of a constant begin at a multiple of this, as in the files of the converter


def read_tables(graph):
    """The tables of a check_inplace.Graph as objects that can be changed."""
    model = tfl.ModelT.InitFromPackedBuf(graph.tables, 0)
    for i, g in enumerate(model.subgraphs):
        for j, t in enumerate(g.tensors):
            if t.shape is None and not graph.model.Subgraphs(i).Tensors(j).ShapeIsNone():
                t.shape = np.zeros(0, "<i4")  # reading drops the empty size of a scalar
    return model


def take_out(model, claims):
    """Removes the operators and closes the outputs that the claims name."""
    for s in model.signatureDefs:
        claim = claims.get(s.signatureKey.decode())
        if claim is None:
            continue
        g = model.subgraphs[s.subgraphIndex]
        closed = {p.tensorIndex for p in s.outputs if p.name.decode() in claim.closed}
        s.outputs = [p for p in s.outputs if p.tensorIndex not in closed]
        g.outputs = np.array([t for t in g.outputs if t not in closed], "<i4")
        g.operators = [o for i, o in enumerate(g.operators) if i not in claim.gone]


# What is left without a reader


class Uses:
    """Every part of a model that something names: graphs, their tensors, buffers, outside weights."""

    def __init__(self, model):
        self.model, self.graphs, self.tensors, self.buffers, self.outside = model, set(), {}, {0}, set()
        self._graph(0)
        for s in model.signatureDefs or []:
            self._graph(s.subgraphIndex)
            for p in [*s.inputs, *s.outputs]:
                self._tensor(s.subgraphIndex, p.tensorIndex)
        self.buffers |= {m.buffer for m in model.metadata or []} | {int(i) for i in listed(model.metadataBuffer)}

    def _graph(self, index):
        waiting = [index]
        while waiting:
            i = waiting.pop()
            if i in self.graphs:
                continue
            self.graphs.add(i)
            self.tensors[i], g = set(), self.model.subgraphs[i]
            for t in [*listed(g.inputs), *listed(g.outputs)]:
                self._tensor(i, int(t))
            for op in g.operators or []:
                for t in [*listed(op.inputs), *listed(op.outputs), *listed(op.intermediates)]:
                    self._tensor(i, int(t))
                waiting += [b for _, _, found in bodies(op) for b in found if b >= 0]

    def _tensor(self, graph, index):
        if index < 0 or index in self.tensors[graph]:
            return
        self.tensors[graph].add(index)
        t = self.model.subgraphs[graph].tensors[index]
        self.buffers.add(t.buffer)
        if t.externalBuffer:
            self.outside.add(t.externalBuffer)
        for _, _, scale in scale_tensors(t):
            self._tensor(graph, scale)


def listed(vector):
    return [] if vector is None else vector


def bodies(op):
    """[(table, field, [graphs])] for every place where an operator names other graphs."""
    out = []
    for options in (op.builtinOptions, op.builtinOptions2):
        for field, value in vars(options).items() if options is not None else ():
            if is_body(field):
                out.append((options, field, [value] if isinstance(value, int) else [int(i) for i in listed(value)]))
    return out


def scale_tensors(tensor):
    """[(table, field, tensor)] for scales and zero points that are tensors themselves."""
    details = tensor.quantization.details if tensor.quantization is not None else None
    found = [(details, field, getattr(details, field, -1)) for field in ("scales", "zeroPoints")]
    return [x for x in found if isinstance(x[2], int) and x[2] >= 0]


def renumbered(count, gone):
    """{old number: new number} of what stays; -1 stands for nothing."""
    return {old: new for new, old in enumerate(i for i in range(count) if i not in gone)} | {-1: -1}


def stay(items, new):
    return [x for i, x in enumerate(items) if i in new]


def point(table, fields, new):
    for field in fields:
        if (old := getattr(table, field)) is not None and len(old):
            setattr(table, field, np.array([new[int(i)] for i in old], "<i4"))


def sweep(model, before):
    """Takes out what had a reader before the change and has none now. What nobody read before either is not ours to judge, and stays.

    Returns {old number: new number} of the buffers."""
    after = Uses(model)
    graphs = renumbered(len(model.subgraphs), before.graphs - after.graphs)
    buffers = renumbered(len(model.buffers), before.buffers - after.buffers)
    lost = before.outside - after.outside
    tensors = {}
    for i, g in enumerate(model.subgraphs):
        if i in graphs:
            tensors[i] = renumbered(len(g.tensors), before.tensors.get(i, set()) - after.tensors.get(i, set()))
            _renumber_graph(g, tensors[i], buffers, graphs)
    for s in model.signatureDefs:
        for p in [*s.inputs, *s.outputs]:
            p.tensorIndex = tensors[s.subgraphIndex][p.tensorIndex]
        s.subgraphIndex = graphs[s.subgraphIndex]
    for m in model.metadata or []:
        m.buffer = buffers[m.buffer]
    point(model, ("metadataBuffer",), buffers)
    model.subgraphs, model.buffers = stay(model.subgraphs, graphs), stay(model.buffers, buffers)
    if lost:
        model.externalBuffers = [b for b in model.externalBuffers if b.id not in lost]
    del buffers[-1]
    return buffers


def _renumber_graph(g, tensors, buffers, graphs):
    g.tensors = stay(g.tensors, tensors)
    point(g, ("inputs", "outputs"), tensors)
    for t in g.tensors:
        t.buffer = buffers[t.buffer]
        for table, field, value in scale_tensors(t):
            setattr(table, field, tensors[value])
    for op in g.operators or []:
        point(op, ("inputs", "outputs", "intermediates"), tensors)
        for table, field, found in bodies(op):
            one = isinstance(getattr(table, field), int)
            setattr(table, field, graphs[found[0]] if one else np.array([graphs[i] for i in found], "<i4"))


# The new bytes


def written(model, places, *, size_only=False):
    """The bytes of a graph as a list of pieces: the tables, and behind them the numbers of its constants, each of them once.

    places[i] is the Place of the numbers of buffer i, or None for one that is empty, or new and holds its numbers itself. Whether they
    belong to the tables or lie behind them, as in graphs of more than two gigabytes, stays as it was.
    """
    apart = [b.offset > 1 for b in model.buffers]
    for b, place, is_apart in zip(model.buffers, places, apart, strict=True):
        if b.data is not None and place:
            b.data = np.zeros(0, "u1")
        if is_apart:
            b.offset = b.size = 1 << 32  # makes room for the numbers that are put in below
    builder = _Builder()
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    tables = builder.Output()
    new, pieces, at, starts = tfl.Model.GetRootAs(tables, 0), [], len(tables), {}
    for i in sorted((i for i, p in enumerate(places) if p), key=lambda i: places[i].at):
        table, place = new.Buffers(i)._tab, places[i]
        key = place.at, place.count, apart[i]
        if key not in starts:
            head = b"" if apart[i] else struct.pack("<I", place.count)
            gap = bytes(-(at + len(head)) % ALIGN)
            if not size_only:  # Estimating the size needs no bytes of the old constants.
                pieces += [gap + head, *place.pieces()]
            starts[key] = at + len(gap)
            at += len(gap) + len(head) + place.count
        if apart[i]:
            struct.pack_into("<Q", tables, table.Pos + table.Offset(6), starts[key])
            struct.pack_into("<Q", tables, table.Pos + table.Offset(8), place.count)
        else:
            field = table.Pos + table.Offset(4)
            struct.pack_into("<I", tables, field, starts[key] - field)
    return at if size_only else [bytes(tables), *pieces]


class _Builder(Builder):
    """All empty lists of bytes are one."""

    empty = None

    def CreateNumpyVector(self, x):
        if x.size or x.dtype.itemsize > 1:
            return super().CreateNumpyVector(x)
        if self.empty is None:
            self.empty = super().CreateNumpyVector(x)
        return self.empty


class Pieces:
    """Bytes in several places, read as if they were one file."""

    address, name = None, "the new graph"

    def __init__(self, pieces):
        self.pieces = pieces
        self.starts = np.cumsum([0] + [len(p) for p in pieces])
        self.size = int(self.starts[-1])

    def read(self, at, count):
        i, out = int(np.searchsorted(self.starts, at, "right")) - 1, []
        while count > 0:
            start = at - int(self.starts[i])
            part = self.pieces[i][start : start + count]
            out.append(part)
            at, count, i = at + len(part), count - len(part), i + 1
        return memoryview(out[0] if len(out) == 1 else b"".join(map(bytes, out)))


class Stretch:
    """A part of a file as a piece: it is read only where it is asked for."""

    def __init__(self, source, begin, end):
        self.source, self.begin, self.size = source, begin, end - begin

    def __len__(self):
        return self.size

    def __getitem__(self, part):
        start, stop, _ = part.indices(self.size)
        return self.source.read(self.begin + start, stop - start)

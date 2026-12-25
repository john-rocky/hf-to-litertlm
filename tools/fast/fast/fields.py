"""Reads all that a graph says: every field of every table, by the schema and not by what this tool knows about models.

    graph = open_graph(container, section)
    content(table)          a table as nested tuples, which can be compared
    graph.inside, .outside  the places of the numbers of its constants

A table with a field that the schema of the installed litert-lm-builder does not have is refused, because a copy would lose it.
"""
import mmap
import struct
from functools import cached_property, lru_cache
from typing import NamedTuple

from litert_lm_builder import tflite_schema_py_generated as tfl

from .container import Source
from .errors import Refused
from .old_graph import OUTSIDE, Model
from .skim import MOE

RUN = 1 << 26  # bytes that are read at once
UNIONS = {  # a field that holds one of many tables, and the list that says which
    "builtinOptions": tfl.BuiltinOptions,
    "builtinOptions2": tfl.BuiltinOptions2,
    "details": tfl.QuantizationDetails,
    "arraySegments": tfl.SparseIndexVector,
    "arrayIndices": tfl.SparseIndexVector,
}


class Place(NamedTuple):
    """Where the numbers of a constant lie."""

    source: object
    at: int
    count: int

    def pieces(self):
        for start in range(0, self.count, RUN):
            yield self.source.read(self.at + start, min(RUN, self.count - start))


class Rows(NamedTuple):
    """Several places whose bytes are to stand behind each other, as one place."""

    places: tuple

    @property
    def at(self):
        return self.places[0].at

    @property
    def count(self):
        return sum(p.count for p in self.places)

    def pieces(self):
        for p in self.places:
            yield from p.pieces()


class Graph:
    """The tables of one TFLite model, and the places of the numbers of its constants, which are not read before they are needed."""

    def __init__(self, source, begin, size, sections=None):
        self.source, self.begin, self.size = source, begin, size
        self.places = Model(source, begin, sections)
        self.model = tfl.Model.GetRootAs(self.tables, 0)

    @cached_property
    def inside(self):
        """For every buffer its Place, or None where it holds nothing."""
        found = [self.places.buffer(i) for i in range(self.places._buffer_count)]
        return [Place(self.source, x[0], x[1]) if x and x[1] else None for x in found]

    @cached_property
    def outside(self):
        """{number: Place} of the weights in sections of their own."""
        return {i: Place(self.source, *self.places.outside(i)[:2]) for i in self.places._outside}

    @cached_property
    def stored(self):
        """{number: ExternalBuffer}: what the graph says of these weights."""
        found = [self.model.ExternalBuffers(i) for i in range(self.model.ExternalBuffersLength())]
        return {b.Id(): b for b in found}

    @cached_property
    def tables(self):
        """The bytes of the graph. A local file is mapped; of any other source only what lies between large constants is fetched."""
        source, begin = self.source, self.begin
        if isinstance(source, Source) and source.address is None:
            return source.read(begin, self.size)
        room, at = mmap.mmap(-1, self.size), 0  # memory that is never written to costs nothing
        large = sorted((p.at - begin, p.at - begin + p.count) for p in self.inside if p and p.count > 2 * Source.BLOCK)
        for first, last in [*large, (self.size, self.size)]:
            for start in range(at, first, Source.BLOCK):
                count = min(Source.BLOCK, first - start)
                room[start : start + count] = bytes(source.read(begin + start, count))
            at = max(at, last)
        return memoryview(room)

    @cached_property
    def codes(self):
        """The kinds of operators, by name."""
        names = [self.places.codes[i] for i in range(self.model.OperatorCodesLength())]
        return [name if name == MOE else name.split(" operator ")[0].upper() for name in names]

    @cached_property
    def signatures(self):
        """{name: SignatureDef}"""
        found = [self.model.SignatureDefs(i) for i in range(self.model.SignatureDefsLength())]
        return {s.SignatureKey().decode(): s for s in found}


def open_graph(container, section):
    """The graph of a section of an open file."""

    def weights(group):
        name, _, other = group.partition(":")
        return container.weights_of(other.lower() or section.model_type) if name == OUTSIDE else None

    return Graph(container.source, section.begin, section.end - section.begin, weights)


def readers(container, weights):
    """The sections with graphs that take numbers from this section of weights."""
    found = []
    for s in container.sections:
        if s.kind == "TFLiteModel":
            groups = [g.text(0).partition(":") for g in Model(container.source, s.begin).table.tables(8)]
            if any(name == OUTSIDE and (other.lower() or s.model_type) == weights.model_type for name, _, other in groups):
                found.append(s)
    return found


# The tables, field by field


class _Counter:
    def StartObject(self, count):
        self.count = count


@lru_cache(None)
def schema(kind):
    """(number of fields, [(field, name of its reader, is it a list, is it a list of numbers)]) of a table."""
    counter, reader = _Counter(), getattr(tfl, kind)
    getattr(tfl, kind + "Start")(counter)
    names = [(field, field[0].upper() + field[1:]) for field in vars(getattr(tfl, kind + "T")())]
    return counter.count, [(field, get, hasattr(reader, get + "Length"), hasattr(reader, get + "AsNumpy")) for field, get in names]


def known(table):
    """Raises Refused when a table has a field that the schema here does not know."""
    kind, tab = type(table).__name__, table._tab
    start = tab.Pos - struct.unpack_from("<i", tab.Bytes, tab.Pos)[0]
    size = struct.unpack_from("<H", tab.Bytes, start)[0]
    count = schema(kind)[0]
    if size > 4 + 2 * count and any(struct.unpack_from(f"<{size // 2 - 2}H", tab.Bytes, start + 4)[count:]):
        raise Refused(f"The graph has a field in {kind} that this version of litert-lm-builder does not know, so a copy would lose it.")


def content(table, link=lambda kind, field, value: value, *, omit=()):
    """The fields of a table, as nested tuples. `link` can replace indices and `omit` excludes fields of this table."""
    if table is None:
        return None
    known(table)
    kind, out = type(table).__name__, []
    for field, get, is_list, is_numbers in schema(kind)[1]:
        if field in omit:
            continue
        read = getattr(table, get)
        if is_list and getattr(table, get + "IsNone")():
            value = None
        elif is_numbers:
            value = getattr(table, get + "AsNumpy")()
            value = value.dtype.str, value.tobytes()
        elif is_list:
            value = tuple(plain(read(i), link) for i in range(getattr(table, get + "Length")()))
        elif field in UNIONS:
            value = content(chosen(table, field, get), link)
        else:
            value = plain(read(), link)
        out.append((field, link(kind, field, value)))
    return kind, tuple(out)


def without(kind, *fields):
    """For `content`: some fields of one kind of table do not count."""
    return lambda k, field, value: None if k == kind and field in fields else value


def blank(tensor):
    """What two tensors have in common that differ in their rows only."""
    cut = {"Tensor": ("name", "shape", "shapeSignature", "buffer", "externalBuffer"), "QuantizationParameters": ("scale", "zeroPoint")}
    return content(tensor, lambda kind, field, value: None if field in cut.get(kind, ()) else value)


def nameless(tensor, *more):
    """A tensor without its name and its numbers."""
    return content(tensor, without("Tensor", "name", "buffer", "externalBuffer", "isVariable", *more))


def plain(value, link):
    if hasattr(value, "_tab"):
        return content(value, link)
    return struct.pack("<d", value) if isinstance(value, float) else value  # so that no two numbers count as equal that are not


def chosen(table, field, get):
    """The table that a union holds."""
    number, raw = getattr(table, get + "Type")(), getattr(table, get)()
    if not number:
        return None
    names = {v: k for k, v in vars(UNIONS[field]).items() if isinstance(v, int)}
    if number not in names or raw is None:
        raise Refused(f"The graph has {field} of the kind {number}, which this version of litert-lm-builder does not know, so a copy would lose it.")
    out = getattr(tfl, names[number])()
    out.Init(raw.Bytes, raw.Pos)
    return out


def numbers(table, get):
    return [int(x) for x in getattr(table, get + "AsNumpy")()] if getattr(table, get + "Length")() else []



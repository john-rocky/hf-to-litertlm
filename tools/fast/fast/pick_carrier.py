"""Lay out a set of trial graphs over one immutable copy of their constants."""
import bisect
import ctypes
import hashlib
import os
import struct
import sys
import uuid
import zlib
from dataclasses import dataclass

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import pack
from .container import HEADER_AT, KIND_NAMES, MAGIC
from .errors import Refused
from .old_graph import OUTSIDE
from .pack import PAGE, next_page

FICLONERANGE = 0x4020940D


def clone(old, new):
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None)
        if hasattr(libc, "clonefile") and libc.clonefile(os.fsencode(os.path.realpath(old)), os.fsencode(new), 0) == 0:
            os.chmod(new, 0o600)
            return True
    return False


def copy_range(old, out, start, data):
    if sys.platform == "linux" and start is not None and len(data) >= PAGE and (start - out.tell()) % 4096 == 0:
        import fcntl

        edge = -start % 4096
        size = (len(data) - edge) // 4096 * 4096
        out.write(data[:edge])
        data = data[edge:]
        try:
            fcntl.ioctl(out.fileno(), FICLONERANGE, struct.pack("qQQQ", old.fileno(), start + edge, size, out.tell()))
        except OSError:
            pass
        else:
            out.seek(size, os.SEEK_CUR)
            data = data[size:]
    for i in range(0, len(data), pack.RUN):
        out.write(data[i:i + pack.RUN])


def address(data):
    return np.frombuffer(data, "u1").ctypes.data


class Pieces:
    """A range can cover several old matrices joined by the writer."""

    def __init__(self, chunks):
        self.data = [memoryview(p).cast("B") for p in chunks if len(p)]
        self.ends = []
        self.size = 0
        for p in self.data:
            self.size += len(p)
            self.ends.append(self.size)

    def range(self, start, count):
        if start + count > self.size:
            raise Refused("A buffer extends beyond its section.")
        while count:
            i = bisect.bisect_right(self.ends, start)
            offset = start - (self.ends[i - 1] if i else 0)
            piece = self.data[i][offset:offset + count]
            yield piece
            count -= len(piece)
            start += len(piece)


class Bank:
    """Give each sequence of mapped ranges one permanent address. Hash generated constants only."""

    def __init__(self, source):
        self.source = source.data
        self.origin = address(self.source)
        self.offsets, self.chunks, self.size = {}, {}, 0
        self.moved = {}
        self.begin = None

    def add(self, pieces, vector=False, section=False):
        chunks = []
        for piece in pieces:
            if piece.obj is self.source.obj:
                key = address(piece) - self.origin
            else:
                key = hashlib.sha256(piece).digest()
            chunks.append((key, piece))
        identity = (vector, section, tuple((key, len(data)) for key, data in chunks))
        if identity in self.offsets:
            return self.offsets[identity]
        if self.begin is not None:
            raise Refused("This combination needs another layout of the weights.")
        length = sum(len(data) for _, data in chunks)
        first = chunks[0][0] if chunks else None
        offset = self.size + 4 * vector
        align = PAGE if section else pack.ALIGN
        # The kernel can share whole pages only at matching offsets.
        if isinstance(first, int) and length >= PAGE and first % align == 0:
            offset += (first - offset) % 4096
        offset += -offset % align
        self.offsets[identity] = offset
        self.chunks[offset] = (chunks, vector, length)
        self.size = offset + length
        return offset

    def preserve(self, begin):
        # clonefile shares blocks at their original offsets. Move only the matrices
        # displaced by a larger graph, and those whose rows have to be joined.
        end = begin
        possible = []
        for offset, (chunks, vector, length) in self.chunks.items():
            if chunks and not vector and isinstance(start := chunks[0][0], int):
                if start >= begin and start % pack.ALIGN == 0:
                    possible.append((start, length, offset))
        for start, length, offset in sorted(possible):
            if start >= end:
                self.moved[offset] = start - begin
                end = start + length
        for offset, (_, vector, length) in self.chunks.items():
            if offset not in self.moved:
                at = end + 4 * vector
                at += -at % pack.ALIGN
                self.moved[offset] = at - begin
                end = at + length
        self.size = end - begin

    def write(self, old, out, begin, cloned, relocate=True):
        self.begin = begin
        if cloned and relocate:
            self.preserve(begin)
        for offset, (chunks, vector, length) in self.chunks.items():
            at = begin + self.moved.get(offset, offset)
            if vector:
                out.seek(at - 4)
                out.write(struct.pack("<I", length))
            for key, data in chunks:
                if not cloned or at != key:
                    out.seek(at)
                    copy_range(old, out, key if isinstance(key, int) else None, data)
                at += len(data)
        self.chunks.clear()
        return next_page(begin + self.size)


@dataclass
class Layout:
    graph: bytes
    shifts: list
    outside: list
    sections: list
    version: tuple
    system: dict


def point_outside(graph, model, number, buffer, offset):
    if offset == buffer.Offset():
        return
    table = buffer._tab
    if field := table.Offset(8):
        struct.pack_into("<Q", graph, table.Pos + field, offset)
    else:
        # FlatBuffers omits a zero offset. Append just this table and redirect its vector entry.
        changed = tfl.ExternalBufferT.InitFromObj(buffer)
        changed.offset = offset
        data = pack.packed(changed)
        graph.extend(bytes(-len(graph) % 8))
        field = model._tab.Vector(model._tab.Offset(22)) + 4 * number
        struct.pack_into("<I", graph, field, len(graph) + struct.unpack_from("<I", data)[0] - field)
        graph.extend(data)


class Carrier:
    def __init__(self, container, path):
        self.container, self.path = container, path
        self.tables, self.weights, self.kept = (Bank(container.source) for _ in range(3))
        self.room = 0

    def prepare(self, parts, index, system, version=pack.VERSION):
        """Use the writer's actual pieces. The first piece holds the FlatBuffer tables."""
        sections = []
        owner = parts[index][1].get("model_type")
        external = None
        for i, (kind, notes, pieces) in enumerate(parts):
            data = Pieces(pieces())
            if i == index:
                inside = data
                bank, offset = self.tables, 0
            elif KIND_NAMES.get(kind, kind) == "TFLiteWeights" and notes.get("model_type") == owner:
                external = data
                bank, offset = self.weights, 0
            else:
                bank, offset = self.kept, self.kept.add(data.data, section=True)
            sections.append((kind, notes, bank, offset, data.size))
        graph = bytearray(inside.data[0])
        model = tfl.Model.GetRootAs(graph, 0)
        shifts = []
        for i in range(model.BuffersLength()):
            b = model.Buffers(i)
            table = b._tab
            if b.Offset() > 1:
                at = self.tables.add(inside.range(b.Offset(), b.Size()))
                shifts.append((table.Pos + table.Offset(6), at, False))
            elif table.Offset(4) and (start := table.Vector(table.Offset(4))) >= len(graph):
                # An edit in place can leave an inline vector in a separate piece.
                length, = struct.unpack("<I", b"".join(inside.range(start - 4, 4)))
                at = self.tables.add(inside.range(start, length), vector=True)
                shifts.append((table.Pos + table.Offset(4), at, True))
        outside = []
        for i in range(model.ExternalBuffersLength()):
            b = model.ExternalBuffers(i)
            if model.ExternalBufferGroups(b.Group()).Name().decode() == OUTSIDE:
                if external is None:
                    raise Refused("The graph has no section for its outside weights.")
                at = self.weights.add(external.range(b.Offset(), b.Length()))
                outside.append((i, at))
        if self.tables.begin is None:
            self.room = max(self.room, len(graph))
        elif len(graph) > self.room:
            raise Refused("This graph is larger than the room reserved for it.")
        return Layout(zlib.compress(graph, 1), shifts, outside, sections, version, system)

    def build(self):
        self.room = next_page(self.room + max(PAGE, self.room // 2))
        source = self.container.source.name
        cloned = clone(source, self.path)
        with open(source, "rb") as old, open(self.path, "r+b" if cloned else "xb") as out:
            begin = PAGE + self.room
            for bank in (self.tables, self.weights, self.kept):
                begin = bank.write(old, out, begin, cloned, bank is not self.kept)
            out.truncate(begin)

    def front(self, layout):
        graph = bytearray(zlib.decompress(layout.graph))
        model = tfl.Model.GetRootAs(graph, 0)
        for i, offset in layout.outside:
            point_outside(graph, model, i, model.ExternalBuffers(i), self.weights.moved.get(offset, offset))
        if len(graph) > self.room:
            raise Refused("The offsets do not fit in the reserved room.")
        for field, offset, vector in layout.shifts:
            at = self.room + self.tables.moved.get(offset, offset)
            if vector:
                if at - field >= 1 << 32:
                    raise Refused("An inline vector is too far from the graph.")
                struct.pack_into("<I", graph, field, at - 4 - field)
            else:
                struct.pack_into("<Q", graph, field, at)
        sections = []
        for kind, notes, bank, offset, size in layout.sections:
            begin, end = bank.begin + offset, bank.begin + offset + size
            if bank is self.tables:
                begin, end = PAGE, bank.begin + bank.size
            elif bank is self.weights:
                end = begin + bank.size
            sections.append((kind, {k: v for k, v in notes.items() if k != "sha256"}, begin, end))
        # Trial sections have no optional hashes. A full hash of a changing prefix and a 16 GB suffix would read all 16 GB per trial.
        digest = hashlib.sha256(graph)
        digest.update(layout.system["made_with"].encode())
        system = layout.system | {"uuid": str(uuid.UUID(bytes=digest.digest()[:16], version=5))}
        header = pack.head(system, sections)
        if HEADER_AT + len(header) > PAGE:
            raise Refused("The header of this trial is too long.")
        return MAGIC + struct.pack("<4IQ", *layout.version, 0, PAGE) + header.ljust(PAGE - HEADER_AT, b"\0") + graph

    def install(self, front):
        with open(self.path, "r+b") as out:
            out.write(front)
        return self.path

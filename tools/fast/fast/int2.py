"""Temporary CPU copies. Patch tensor types and buffer locations in the original tables.
Keep the graphs, scales, settings, tokenizers and every other constant as published.
"""
import hashlib
import struct
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .check_file import File, TYPE, int2_scales
from .check_stopped import NotFinished
from .container import HEADER_AT, Container, Table
from .errors import Refused, Unusable
from .pack import ALIGN, PAGE, need_room

CHUNK = 1 << 20
NOTE = "The CPU check used temporary INT4 copies of both files with every INT2 code and scale verified"


def has_int2(file):
    return any(t.type == TYPE.INT2 for graph in [file.decoder, *file.helpers] for sub in graph.model.subgraphs for t in sub.tensors)


def in_graph(source, section):
    """Use just the tensor tables where the graph can only be edited in place."""
    root = Table.root(source, section.begin)
    return any(t.number(1, "b") == TYPE.INT2 for sub in root.tables(2) for t in sub.tables(0))


def in_container(container):
    return any(in_graph(container.source, s) for s in container.sections if s.kind == "TFLiteModel")


def room(old, new):
    """Two copies and the runtime cache for the larger one. An inline buffer may require a new vector behind the graph."""
    sizes = [3 * size + PAGE for size in (old, new)]
    return sum(sizes) + max(sizes)


def widen(data):
    """Two signed nibbles per byte. The low two bits of each pair come first."""
    pairs = np.arange(16, dtype="u1")
    low, high = pairs & 3, pairs >> 2
    table = (low | (low & 2) * 6) | ((high | (high & 2) * 6) << 4)
    out = np.empty((len(data), 2), "u1")
    out[:, 0], out[:, 1] = table[data & 15], table[data >> 4]
    return out


class Copy:
    """Collect all aliases before moving any buffer. Another graph may share the decoder's weights."""

    def __init__(self, path):
        self.file = c = Container(path)
        self.edits, self.append = defaultdict(dict), defaultdict(list)
        self.outside, self.wide, self.other = defaultdict(list), set(), set()
        for section in c.sections:
            if section.kind == "TFLiteModel":
                self.graph(section)
        if self.wide & self.other:
            raise Refused("An INT2 buffer is also read as another type.")
        for section, entries in self.outside.items():
            shift, end, other_end = 0, 0, 0
            for offset, size, owner, table in sorted(entries, key=lambda x: x[0]):
                start = section.begin + offset
                if start + size > section.end:
                    raise Refused("An outside matrix extends beyond its weights section.")
                # Widening also changes the tail of a buffer that starts earlier.
                if (start, size) not in self.wide:
                    other_end = max(other_end, start + size)
                elif start < other_end:
                    raise Refused("An INT2 matrix overlaps another buffer.")
                if start < end and start not in self.edits[section]:
                    raise Refused("An INT2 matrix overlaps another buffer.")
                if start in self.edits[section]:
                    n, new = self.edits[section][start]
                    if n != size:
                        raise Refused("Two readers disagree about the size of an INT2 matrix.")
                    moved = new
                else:
                    moved = offset + shift
                    if (start, size) in self.wide:
                        self.edits[section][start] = size, moved
                        end = start + size
                        shift += size + (-size % ALIGN)
                if moved != offset:
                    self.patch(owner, table, 2, "Q", moved)
                if (start, size) in self.wide:
                    self.patch(owner, table, 3, "Q", size * 2)

    def patch(self, section, table, index, kind, value):
        at = table._field(index)
        if at is None:
            raise Refused("A buffer location in the CPU copy cannot be updated.")
        data = struct.pack("<" + kind, value)
        self.edits[section][at] = len(data), data

    def graph(self, section):
        source = self.file.source
        root = Table.root(source, section.begin)
        groups = [g.text(0) for g in root.tables(8)]
        places = {}
        for b in root.tables(9):
            group, _, other = groups[b.number(1, "I")].partition(":")
            if group != "tflite_weights":
                continue
            weights = self.file.weights_of(other.lower() or section.model_type)
            offset, size = b.number(2, "Q"), b.number(3, "Q")
            self.outside[weights].append((offset, size, section, b))
            places[b.number(0, "I")] = weights.begin + offset, size
        inside, other = set(), set()
        for sub in root.tables(2):
            for t in sub.tables(0):
                if t.number(1, "b") != TYPE.INT2:
                    if t.number(10, "I") in places:
                        self.other.add(places[t.number(10, "I")])
                    else:
                        other.add(t.number(2, "I"))
                    continue
                self.patch(section, t, 1, "b", TYPE.INT4)
                if external := t.number(10, "I"):
                    if external not in places:
                        raise Refused("An INT2 matrix has an unknown outside buffer.")
                    self.wide.add(places[external])
                else:
                    inside.add(t.number(2, "I"))
        if inside & other:
            raise Refused("An INT2 buffer is also read as another type.")
        if not inside:
            return

        # FlatBuffer vectors point forward. Leave the old bytes alone and append the wider vector.
        offset = section.end - section.begin
        buffers = root.tables(4)
        for i in sorted(inside):
            b = buffers[i]
            behind = b.number(1, "Q")
            start, size = (section.begin + behind, b.number(2, "Q")) if behind > 1 else b.vector(0)
            if not start or not size or start + size > section.end:
                raise Refused("An INT2 tensor has no stored codes.")
            prefix = b"" if behind > 1 else struct.pack("<I", 2 * size)
            pad = bytes(-(offset + len(prefix)) % ALIGN)
            offset += len(pad)
            if behind > 1:
                self.patch(section, b, 1, "Q", offset)
                self.patch(section, b, 2, "Q", size * 2)
            else:
                self.patch(section, b, 0, "I", section.begin + offset - b._field(0))
            self.append[section].append((pad + prefix, start, size))
            offset += len(prefix) + 2 * size

    def expanded(self, at, size):
        for start in range(at, at + size, CHUNK):
            yield widen(np.frombuffer(self.file.source.read(start, min(CHUNK, at + size - start)), "u1"))

    def pieces(self, section):
        data, at = self.file.source.data, section.begin
        for start, (size, value) in sorted(self.edits[section].items()):
            yield data[at:start]
            if isinstance(value, bytes):
                yield value
            else:
                yield from self.expanded(start, size)
                yield bytes(-size % ALIGN)
            at = start + size
        yield data[at:section.end]
        for prefix, start, size in self.append[section]:
            yield prefix
            yield from self.expanded(start, size)

    def write(self, path):
        c = self.file
        header = bytearray(c.source.data[:min(s.begin for s in c.sections)])
        entries = Table.root(c.source, HEADER_AT).table(1).tables(0)
        with open(path, "xb") as out:
            out.seek(len(header))
            for s, entry in zip(c.sections, entries, strict=True):
                out.seek(-out.tell() % PAGE, 1)
                begin, sha = out.tell(), hashlib.sha256()
                for piece in self.pieces(s):
                    out.write(piece)
                    sha.update(piece)
                for i, value in enumerate((begin, out.tell()), 1):
                    struct.pack_into("<Q", header, entry._field(i), value)
                for note in entry.tables(0):
                    if note.text(0) == "sha256":
                        at, size = note.table(2).vector(0)
                        if size != 64:
                            raise Refused("A section has an invalid checksum.")
                        header[at:at + size] = sha.hexdigest().encode()
            out.seek(0)
            out.write(header)


def verify(original, copy):
    """Read back through the independent test reader. Sign-extend each field separately, including -2."""
    a, b = File(original), File(copy)
    seen = set()
    for before, after in zip([a.decoder, *a.helpers], [b.decoder, *b.helpers], strict=True):
        for sub, other in zip(before.model.subgraphs, after.model.subgraphs, strict=True):
            for old, new in zip(sub.tensors, other.tensors, strict=True):
                if old.type != TYPE.INT2:
                    continue
                if new.type != TYPE.INT4 or not np.array_equal(old.shape, new.shape) or len(old.shape) != 2:
                    raise Refused("The CPU copy has the wrong type or shape for an INT2 matrix.")
                left, block = int2_scales(before, sub, old)
                right, width = int2_scales(after, other, new)
                if block != width or left.dtype != right.dtype or left.tobytes() != right.tobytes():
                    raise Refused("The scales of an INT2 matrix changed in the CPU copy.")
                x, y = before.stored(old), after.stored(new)
                if x is None or y is None or x.size * 4 != np.prod(old.shape) or y.size != 2 * x.size:
                    raise Refused("The CPU copy has the wrong number of codes.")
                key = x.ctypes.data, y.ctypes.data, x.size
                if key in seen:
                    continue
                seen.add(key)
                for i in range(0, x.size, CHUNK):
                    low, high = x[i:i + CHUNK], y[2 * i:2 * (i + CHUNK)].view("i1")
                    for n in range(4):
                        signed = (low << (6 - 2 * n)).view("i1") >> 6
                        other_code = (high[n // 2::2] << (4 - 4 * (n % 2))) >> 4
                        if not np.array_equal(signed, other_code):
                            raise Refused("An INT2 code changed in the CPU copy.")
    Container(copy).check_hashes()


@contextmanager
def copies(old, new):
    """Check disk space before creating either file. Both are verified before either can run."""
    with tempfile.TemporaryDirectory(prefix="fast-int2-") as folder:
        paths = [Path(folder) / f"{name}.litertlm" for name in ("old", "new")]
        try:
            need_room(paths[0], 0, room(Path(old).stat().st_size, Path(new).stat().st_size))
        except Unusable as error:
            raise NotFinished(f"{error}. Free space for the temporary INT4 copies and try again.") from error
        for source, target in zip((old, new), paths):
            Copy(source).write(target)
            verify(source, target)
        yield paths

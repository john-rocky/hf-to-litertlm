"""Reads a .litertlm file by pieces: the header, the sections, and single tables inside a section.

Nothing is loaded as a whole, so a file of many gigabytes, or one behind an https address, can be looked at in seconds.
"""
import hashlib
import http.client
import mmap
import os
import re
import struct
import time
import urllib.error
import urllib.request

import numpy as np
from litert_lm_builder import litertlm_header_schema_py_generated as header

from . import progress
from .errors import RESOURCES, Unusable

KIND = header.AnySectionDataType
KIND_NAMES = {v: k for k, v in vars(KIND).items() if isinstance(v, int)}
MAGIC, HEADER_AT = b"LITERTLM", 32
HUB = "https://huggingface.co/"
PATIENCE = 20  # seconds without data, or for half a megabyte
BUSY = 429, 500, 502, 503, 504  # too many requests, or a server that is not there for a moment: worth another try
TAKES = f"; the tool takes a .litertlm file on this machine, or an address such as {HUB}OWNER/NAME/resolve/main/FILE.litertlm"


class Source:
    """The bytes of a local file, of an https address, or of a bytes object."""

    BLOCK = 1 << 19

    def __init__(self, where):
        self.blocks, self.address, self.near, self.name = {}, None, None, "the graph"
        if isinstance(where, (bytes, memoryview)):
            self.data, self.size = memoryview(where), len(where)
            return
        self.name = str(where)
        if self.name.startswith("https://"):
            self.address, self.size = file_address(self.name), None
            self.block(0)
            return
        try:
            with open(where, "rb") as f:
                self.stat = os.fstat(f.fileno())
                self.data = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        except FileNotFoundError:
            raise Unusable(f"there is no file {self.name}{'' if is_file_name(self.name) else TAKES}") from None
        except OSError as e:
            if any(e.errno == number for number, _, _ in RESOURCES):
                raise
            raise Unusable(f"{self.name} can not be read: {e.strerror}") from None
        except ValueError:
            raise Unusable(f"{self.name} is empty") from None
        self.size = len(self.data)

    def block(self, i):
        if i not in self.blocks:
            begin = i * self.BLOCK
            for attempt in range(6):
                request = urllib.request.Request(self.near or self.address, headers={"Range": f"bytes={begin}-{begin + self.BLOCK - 1}"})
                try:
                    with urllib.request.urlopen(request, timeout=PATIENCE) as reply:
                        if reply.status != 206:
                            raise Unusable(f"{self.name}: the server does not send parts of a file")
                        self.size = int(reply.headers["Content-Range"].rsplit("/", 1)[1])
                        self.near = reply.geturl()  # a server may send us on to where the file lies; the other parts come from there
                        data = in_time(reply)
                    if len(data) != min(self.BLOCK, self.size - begin):
                        raise OSError("a part of the file came incomplete")
                    self.blocks[i] = data
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 403 and self.near and attempt < 5:  # that place is given for some time only
                        self.near = None
                    elif e.code in BUSY and attempt < 5:
                        wait = pause(e.headers.get("retry-after"), attempt)
                        progress.say(f"reading   the server is busy ({e.code}); trying again in {wait} seconds ({attempt + 2} of 6)")
                        time.sleep(wait)
                    else:
                        raise Unusable(not_given(self.name, e)) from None
                except (OSError, http.client.HTTPException) as e:
                    why = "the server does not answer" if isinstance(getattr(e, "reason", e), TimeoutError) else str(e)
                    if attempt == 5:
                        raise Unusable(f"{self.name} can not be downloaded: {why}. Download the file and give the tool its path") from None
                    progress.say(f"reading   {why}; trying again ({attempt + 2} of 6)")
                    time.sleep(1 + attempt)
        return self.blocks[i]

    def read(self, at, count):
        """`count` bytes from position `at`."""
        if at < 0 or count < 0 or at + count > self.size:
            raise Unusable(f"{self.name} is damaged or cut off: it points to byte {at + count} of {self.size}")
        if self.address is None:
            return self.data[at : at + count]
        first, last = at // self.BLOCK, (at + max(count, 1) - 1) // self.BLOCK
        data = b"".join(self.block(i) for i in range(first, last + 1))
        begin = at - first * self.BLOCK
        return memoryview(data)[begin : begin + count]


def in_time(reply):
    """All that a reply holds. A server that gives a few bytes now and then would keep us waiting for hours, and never for long at a time."""
    end, data = time.monotonic() + PATIENCE, b""
    while piece := reply.read1(1 << 16):
        data += piece
        if time.monotonic() > end:
            raise TimeoutError
    return data


def is_file_name(name):
    return name.endswith(".litertlm") and "://" not in name


def file_address(name):
    """The address under which Hugging Face gives a file out. A browser shows /blob/ where the server wants /resolve/."""
    if not name.startswith(HUB) or "/resolve/" in name:
        return name
    if "/blob/" not in name:
        raise Unusable(f"{name} is the page of a model; give the address of one of its .litertlm files")
    return name.replace("/blob/", "/resolve/", 1)


def not_given(name, error):
    """Why a server does not give a file, and what to do about it."""
    if error.code == 404 or error.headers.get("X-Error-Code") == "RepoNotFound":
        return f"there is no public file {name}"
    if error.code not in (401, 403):
        return f"{name} can not be downloaded: {error.code} {error.reason}"
    how = "Download it"
    if name.startswith(HUB):
        owner, model, _, _, file = file_address(name)[len(HUB) :].split("?")[0].split("/", 4)
        how = f"Download it with `hf download {owner}/{model} {file}`"
    why = "wants a login" if error.headers.get("X-Error-Code") == "GatedRepo" else "is not given out: either the name is wrong, or it wants a login"
    return f"{name} {why}. {how} and give the tool the file"


def pause(asked, attempt):
    """How long to wait when a server has had too many requests: what it asks for, but not more than five minutes at a time."""
    return min(int(asked), 300) if asked and asked.isdigit() else 5 * 2**attempt


class Table:
    """One table of a FlatBuffer. Fields are asked for by their number in the schema."""

    def __init__(self, source, base, at):
        self.source, self.base, self.position = source, base, at  # `base`: where the FlatBuffer begins in the source
        back = struct.unpack("<i", source.read(at, 4))[0]
        size = struct.unpack("<H", source.read(at - back, 2))[0]
        self.fields = struct.unpack(f"<{size // 2 - 2}H", source.read(at - back + 4, size - 4))

    @classmethod
    def root(cls, source, base):
        return cls(source, base, base + struct.unpack("<I", source.read(base, 4))[0])

    def _field(self, i):
        return self.position + self.fields[i] if i < len(self.fields) and self.fields[i] else None

    def _target(self, i):
        at = self._field(i)
        return None if at is None else at + struct.unpack("<I", self.source.read(at, 4))[0]

    def number(self, i, kind="i", default=0):
        at = self._field(i)
        return default if at is None else struct.unpack("<" + kind, self.source.read(at, struct.calcsize(kind)))[0]

    def table(self, i):
        at = self._target(i)
        return None if at is None else Table(self.source, self.base, at)

    def vector(self, i):
        """(position of the first element, number of elements)"""
        at = self._target(i)
        return (None, 0) if at is None else (at + 4, struct.unpack("<I", self.source.read(at, 4))[0])

    def numbers(self, i, kind="<i4"):
        at, count = self.vector(i)
        return np.frombuffer(self.source.read(at, count * np.dtype(kind).itemsize), kind) if count else np.zeros(0, kind)

    def tables(self, i):
        at, count = self.vector(i)
        return [Table(self.source, self.base, at + 4 * k + int(offset)) for k, offset in enumerate(self.numbers(i, "<u4"))] if count else []

    def text(self, i):
        return bytes(self.numbers(i, "u1")).decode("utf-8", "replace")


NUMBERS = {"UInt8": "B", "Int8": "b", "UInt16": "H", "Int16": "h", "UInt32": "I", "Int32": "i", "Float32": "f", "Bool": "?", "UInt64": "Q", "Int64": "q", "Double": "d"}
VALUES = {v: k for k, v in vars(header.VData).items() if isinstance(v, int)}


def notes(pairs):
    """{key: value} of the notes in a header. A value that is no text is given as (type, number)."""
    out = {}
    for p in pairs:
        kind, value = VALUES.get(p.number(1, "B"), "unknown"), p.table(2)
        if value is None or kind not in ("StringValue", *NUMBERS):
            raise Unusable(f"the header has the note {p.text(0)} of a kind that this tool does not know")
        if p.text(0) in out and p.text(0) != "sha256":  # check_hashes speaks of that one
            raise Unusable(f"The header repeats the note {p.text(0)}.")
        out[p.text(0)] = value.text(0) if kind == "StringValue" else (kind, value.number(0, NUMBERS[kind]))
    return out


class Section:
    """A part of the file: `kind` as the format names it, `items` the notes the header has about it."""

    def __init__(self, table):
        self.number = table.number(3, "B")
        self.kind = KIND_NAMES.get(self.number, "unknown")
        self.begin, self.end = table.number(1, "Q"), table.number(2, "Q")
        pairs = table.tables(0)
        self.items = notes(pairs)
        self.duplicate_hash = sum(p.text(0) == "sha256" for p in pairs) > 1
        self.model_type = str(self.items.get("model_type", "")).lower()


class Container:
    PIECE = 1 << 26  # bytes that are hashed at once

    def __init__(self, where):
        self.source = source = Source(where)
        if source.size < HEADER_AT or bytes(source.read(0, 8)) != MAGIC:
            raise Unusable(f"{source.name} does not hold a LiteRT-LM model: its first bytes are not those of a .litertlm file")
        self.version = struct.unpack("<3I", source.read(8, 12))
        root = Table.root(source, HEADER_AT)
        system, table = root.table(0), root.table(1)
        self.system = notes(system.tables(0)) if system is not None else {}
        self.sections = [Section(x) for x in table.tables(0)] if table is not None else []
        end = max((s.end for s in self.sections), default=0)
        if end > source.size:
            raise Unusable(f"{source.name} is cut off: it has {source.size} bytes, and its header speaks of {end}")

    def data(self, section):
        return self.source.read(section.begin, section.end - section.begin)

    def weights_of(self, model_type):
        """The section with the weights of a model that keeps them outside its graph."""
        found = [s for s in self.sections if s.kind == "TFLiteWeights" and s.model_type == model_type]
        if len(found) != 1:
            raise Unusable(f"{self.source.name} has {len(found)} sections of weights for {model_type or 'its model'}")
        return found[0]

    def check_hashes(self):
        """Compares every section with the sha256 that the header names for it. Returns how many sections have one."""
        checked = 0
        for number, section in enumerate(self.sections, 1):
            if "sha256" in section.items:
                want = section.items["sha256"]
                if section.duplicate_hash or not isinstance(want, str) or not re.fullmatch("[0-9a-fA-F]{64}", want):
                    reason = "repeats sha256" if section.duplicate_hash else "needs 64 hex digits for sha256"
                    raise Unusable(f"{self.source.name} is damaged: section {number} ({section.kind}) {reason}.")
                digest = hashlib.sha256()
                for at in range(section.begin, section.end, self.PIECE):
                    piece = self.source.read(at, min(self.PIECE, section.end - at))
                    digest.update(piece)
                    # A whole bank of experts can occupy tens of gigabytes.
                    # Let go of the mapped pages as soon as they are hashed.
                    if isinstance(piece.obj, mmap.mmap) and hasattr(mmap, "MADV_DONTNEED"):
                        start = at - at % mmap.PAGESIZE
                        piece.obj.madvise(mmap.MADV_DONTNEED, start, at + len(piece) - start)
                if digest.hexdigest() != want.lower():
                    raise Unusable(f"{self.source.name} is damaged: section {number} ({section.kind}) does not have the sha256 that its header names. Get the file again.")
                checked += 1
        return checked

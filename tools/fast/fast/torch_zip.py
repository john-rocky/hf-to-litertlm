"""Read contiguous tensors in a PyTorch zip. Interpret data records only.

No unpickler, imports by name, object constructors or calls from the archive.
The central directory and data.pkl are bounded before reading any storage.
"""
import io
import math
import pickletools
import re
import struct
import tempfile
import zipfile
import zlib
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .errors import Refused, Unusable
from .look_ahead_download import BLOCK, NoRanges, reader

FILE = "pytorch_model.bin"
LIMIT = 2 << 20
TYPES = {"Half": ("F16", 2), "BFloat16": ("BF16", 2), "Float": ("F32", 4),
         "Long": ("I64", 8), "Int": ("I32", 4), "Bool": ("BOOL", 1)}
REBUILD = {"torch._utils _rebuild_tensor_v2", "torch._utils _rebuild_tensor"}
ORDERED = "collections OrderedDict"
STORAGE = {"torch " + name + "Storage": kind for name, kind in TYPES.items()}


def require(ok, why="invalid tensor metadata"):
    if not ok:
        raise Refused(f"Cannot read {FILE}. The archive has {why}.")


@dataclass(frozen=True)
class Symbol:
    name: str


@dataclass(frozen=True)
class Storage:
    key: str
    kind: str
    width: int
    count: int


@dataclass(frozen=True)
class Tensor:
    data: Storage
    offset: int
    shape: tuple


def symbol(name):
    require(name in STORAGE or name in REBUILD or name == ORDERED, "an unsupported pickle global")
    return Symbol(name)


def storage(fields):
    require(type(fields) is tuple and len(fields) == 5)
    tag, name, key, device, count = fields
    require(tag == "storage" and type(name) is Symbol and name.name in STORAGE)
    require(type(key) is str and re.fullmatch("[0-9]{1,16}", key))
    require(type(device) is str and re.fullmatch("cpu|cuda(:[0-9]+)?", device))
    require(type(count) is int and 0 < count <= 2**35)
    return Storage(key, *STORAGE[name.name], count)


def record(name, fields):
    require(type(name) is Symbol and type(fields) is tuple)
    if name.name == ORDERED:
        require(not fields)
        return {}
    require(name.name in REBUILD and len(fields) == (6 if name.name.endswith("_v2") else 4))
    data, at, shape, strides = fields[:4]
    require(type(data) is Storage and type(at) is int and at >= 0)
    require(type(shape) is tuple and type(strides) is tuple and 1 <= len(shape) == len(strides) <= 2)
    require(all(type(i) is int and i > 0 for i in (*shape, *strides)))
    require(strides == ((shape[1], 1) if len(shape) == 2 else (1,)), "a non-contiguous tensor")
    require(at + math.prod(shape) <= data.count, "a tensor outside its storage")
    if len(fields) == 6:
        require(type(fields[4]) is bool and type(fields[5]) is dict and not fields[5])
    return Tensor(data, at, shape)


def metadata(data):
    """A small stack of values. Every opcode and every symbol needs a rule."""
    stack, marks, memo, frame = [], [], {}, None

    def take(n):
        require(0 <= n <= len(stack))
        values = tuple(stack[len(stack)-n:])
        del stack[len(stack)-n:]
        return values

    for index, (code, arg, pos) in enumerate(pickletools.genops(data)):
        op = code.name
        require(index < 50000 and len(stack) < 4096 and len(marks) < 64)
        require(frame is None or pos <= frame, "a frame that ends inside an entry")
        frame = None if pos == frame else frame
        if op in ("PROTO", "FRAME"):
            require(arg <= (5 if op == "PROTO" else len(data) - pos - 9))
            if op == "FRAME":
                require(frame is None, "a frame inside another one")
                frame = pos + 9 + arg
        elif op == "GLOBAL":
            stack.append(symbol(arg))
        elif op == "STACK_GLOBAL":
            module, name = take(2)
            require(type(module) is type(name) is str)
            stack.append(symbol(module + " " + name))
        elif op in ("BINUNICODE", "SHORT_BINUNICODE", "BININT", "BININT1", "BININT2", "LONG1"):
            require(len(arg) <= 1024 if isinstance(arg, str) else abs(arg) <= 2**40)
            stack.append(arg)
        elif op in ("NEWTRUE", "NEWFALSE"):
            stack.append(op == "NEWTRUE")
        elif op in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
            key = len(memo) if op == "MEMOIZE" else arg
            require(key not in memo and stack)
            memo[key] = stack[-1]
        elif op in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif op == "MARK":
            marks.append(len(stack))
        elif op == "EMPTY_DICT":
            stack.append({})
        elif op == "EMPTY_TUPLE":
            stack.append(())
        elif op in ("TUPLE1", "TUPLE2", "TUPLE3", "TUPLE"):
            stack.append(take(len(stack) - marks.pop() if op == "TUPLE" else int(op[-1])))
        elif op in ("SETITEM", "SETITEMS"):
            items = take(2 if op == "SETITEM" else len(stack) - marks.pop())
            require(type(stack[-1]) is dict and len(items) % 2 == 0)
            for i in range(0, len(items), 2):
                key = items[i]
                require(type(key) is str and key not in stack[-1], "duplicate or invalid names")
                stack[-1][key] = items[i+1]
        elif op == "BINPERSID":
            stack.append(storage(stack.pop()))
        elif op == "REDUCE":
            stack.append(record(*take(2)))
        elif op == "BUILD":
            # Ordered state dictionaries can carry module version numbers.
            extra = stack.pop()
            require(type(stack[-1]) is dict and type(extra) is dict and set(extra) == {"_metadata"})
            require(type(extra["_metadata"]) is dict)
        elif op == "STOP":
            require(pos + 1 == len(data) and frame in (None, len(data)) and not marks and len(stack) == 1)
            result = stack.pop()
            require(type(result) is dict and result and all(type(t) is Tensor for t in result.values()))
            return result
        else:
            require(False, f"an unsupported pickle opcode {op}")
    require(False)


class Directory(io.RawIOBase):
    """Seek on the server. Limit reads by the zip parser, including ZIP64."""
    def __init__(self, read, size):
        self.fetch, self.size, self.at = read, size, 0
        self.left = 4 * LIMIT

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.size)[whence] + offset
        if self.at < 0:
            raise OSError("negative position")
        return self.at

    def tell(self):
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n < 0 else min(n, self.size - self.at)
        if n <= 0:
            return b""
        self.left -= n
        require(self.left >= 0 and n <= LIMIT, "oversized zip metadata")
        self.at += n
        return bytes(self.fetch(self.at - n, n))


def header(read, size):
    if size < 22 or read(0, 4) != b"PK\x03\x04":
        raise Refused("The old non-zip PyTorch format is unsupported. Use a zip checkpoint or safetensors.")
    with zipfile.ZipFile(Directory(read, size)) as z:
        entries = z.infolist()
        require(len(entries) <= 1024 and len(set(z.namelist())) == len(entries), "duplicate or excessive zip entries")
        roots = [f[:-8] for f in z.namelist() if f.endswith("/data.pkl")]
        require(len(roots) == 1 and re.fullmatch(r"[\w.-]+/", roots[0]), "no unique data.pkl")
        root = roots[0]
        for entry in entries:
            require(entry.compress_type == zipfile.ZIP_STORED and entry.file_size == entry.compress_size
                    and not entry.flag_bits & 1 and entry.filename.startswith(root), "compressed, encrypted or misplaced entries")
        require(z.getinfo(root + "data.pkl").file_size <= LIMIT, "oversized data.pkl")
        if root + "byteorder" in z.namelist():
            require(z.getinfo(root + "byteorder").file_size == 6 and z.read(root + "byteorder") == b"little", "unsupported byte order")
        if root + "version" in z.namelist():  # PyTorch itself reads 1 to 10, and the tensors lie in the same way in all of them
            told = z.read(root + "version").strip() if z.getinfo(root + "version").file_size <= 16 else b""
            require(told.isdigit() and 1 <= int(told) <= 10, "an unknown version of the archive")
        tensors = metadata(z.read(root + "data.pkl"))
        files, locations = {}, {}
        for tensor in tensors.values():
            data = tensor.data
            if data.key in files:
                require(files[data.key][0] == data, "conflicting storage sizes or types")
                continue
            entry = z.getinfo(root + "data/" + data.key)
            require(entry.file_size == data.count * data.width, "a wrong storage size")
            # zipfile checks the local name, flags and overlap before any payload read.
            with z.open(entry):
                start = z.fp.tell()
            require(start + entry.file_size <= z.start_dir)
            files[data.key] = data, start, entry.CRC
        for name, t in tensors.items():
            locations[name] = t.data.kind, t.shape, files[t.data.key][1] + t.offset * t.data.width
        return locations, files


def read_checked(read, size, path, base, remote=False):
    from .drafter import Checkpoint

    try:
        tensors, files = header(read, size)
        found = Checkpoint(path.parent, base, {k: (path, *v) for k, v in tensors.items()})
        # The same offsets work locally and in a private sparse copy of remote storage.
        with ExitStack() as stack:
            out = stack.enter_context(path.open("xb")) if remote else None
            for data, at, checksum in files.values():
                if out:
                    out.seek(at)
                crc, length = 0, data.width * data.count
                for offset in range(0, length, BLOCK):
                    count = min(BLOCK, length - offset)
                    block = read(at + offset, count)
                    require(len(block) == count, "short storage")
                    crc = zlib.crc32(block, crc)
                    if out:
                        out.write(block)
                require(crc == checksum, "a storage checksum mismatch")
        return found
    except (Refused, Unusable, NoRanges):
        raise
    except (OSError, EOFError, ValueError, TypeError, IndexError, KeyError, struct.error, OverflowError, zipfile.BadZipFile, NotImplementedError):
        raise Refused(f"Cannot read {FILE}. Check the zip directory and tensor records.") from None


def checkpoint(source, base, tell):
    local = source.folder / FILE
    remote = not local.is_file()
    size = source.sizes.get(FILE) if remote else local.stat().st_size
    if type(size) is not int or size < 1:
        raise Unusable(f"Check the size of {FILE}.")
    with ExitStack() as stack:
        try:
            read = reader(stack, source, FILE, size)
            if remote:
                tell(f"EAGLE 3 tensor storage from a {size:,} byte zip")
                temp = tempfile.TemporaryDirectory()
                found = read_checked(read, size, Path(temp.name, FILE), base, True)
                found.temporary = temp
                source.read = []
                source.extract = dict(file=FILE, bytes=size)
                return found
            return read_checked(read, size, local, base)
        except NoRanges:
            raise Unusable(f"The server does not support ranges. Download {FILE} beside config.json first.") from None

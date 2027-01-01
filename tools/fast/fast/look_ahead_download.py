"""Copy the look-ahead tensors and the token rows used for comparison into one private safetensors file."""
import hashlib
import io
import json
import math
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import read_hf
from .errors import Refused, Unusable
from .refetch import damaged, retry

TABLES = ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight")
BLOCK = 16 << 20
GAP = 64 << 10


def table_rows(vocab):
    return np.unique(np.linspace(0, vocab - 1, 64).astype(int)).tolist()


def wanted(name):
    return name in TABLES or (name.startswith("mtp.") and not name.endswith("rotary_emb.inv_freq"))


class NoRanges(Exception):
    """The mirror only serves whole files."""


def http_range(url, start, count, size):
    # HfFileSystem's buffered read consumes the entire response even when the server ignores Range.
    from huggingface_hub.constants import HF_HUB_DOWNLOAD_TIMEOUT
    from huggingface_hub.utils import build_hf_headers, http_stream_backoff

    span = f"{start}-{start + count - 1}"
    headers = build_hf_headers() | {"Range": f"bytes={span}", "Accept-Encoding": "identity"}
    with http_stream_backoff("GET", url, headers=headers, timeout=HF_HUB_DOWNLOAD_TIMEOUT) as reply:
        if reply.status_code == 416:
            raise Unusable("The server refused the byte range (416). Check the shard size and revision.")
        if reply.status_code in (200, 501):
            raise NoRanges
        reply.raise_for_status()
        if reply.status_code != 206 or reply.headers.get("Content-Range") != f"bytes {span}/{size}":
            raise Unusable("The server returned the wrong Content-Range. Check the shard size and revision.")
        data = bytearray()
        for chunk in reply.iter_raw():
            if len(data) + len(chunk) > count:
                raise Unusable("Try another mirror because the server sent too many bytes.")
            data.extend(chunk)
        return data


def reader(stack, source, file, size):
    """Use the Hub URL for streaming HTTP and seek directly on ordinary files."""
    try:
        opened = stack.enter_context(source.open_weight(file))
        url = opened.url() if hasattr(opened, "url") else None
    except (io.UnsupportedOperation, NotImplementedError):
        raise NoRanges from None
    except Exception:
        raise Unusable(f"Check access to {source.name} and retry the download of {file}.") from None

    def read(start, count):
        if start < 0 or count <= 0 or start + count > size:
            raise damaged(file, "has a byte range outside the file", source)
        try:
            if url:
                data = http_range(url, start, count, size)
            else:
                try:
                    opened.seek(start)
                except (OSError, ValueError):
                    raise NoRanges from None
                data = opened.read(count)
        except (io.UnsupportedOperation, NotImplementedError):
            raise NoRanges from None
        except Unusable as why:
            raise Unusable(f"{why} {retry(file, source)}") from None
        except NoRanges:
            raise
        except Exception:
            raise damaged(file, "could not be read because the connection broke", source) from None
        if len(data) == size and count < size:
            raise NoRanges
        if len(data) != count:
            raise damaged(file, f"got the wrong number of bytes from the server ({len(data):,} of {count:,})", source)
        return data

    return read


def groups(pieces):
    """Join nearby tensors. Keep distant table rows separate and bound each read."""
    group, previous_table = [], False
    for start, end, table in pieces:
        while start < end:
            stop = min(end, start + BLOCK)
            if group and (table or previous_table or start - group[-1][1] > GAP or stop - group[0][0] > BLOCK):
                yield group
                group = []
            group.append((start, stop))
            start, previous_table = stop, table
    if group:
        yield group


def check_shard(file, header, listed):
    read_hf.check_index(file, header, listed)
    for name, shard in listed.items():
        if shard == file and wanted(name) and name not in header:
            raise Refused(f"{name} is missing from {file} where the index lists it.")


def plan(source, missing, listed, shape, rows, stack):
    head, shards, offset = {}, [], 0
    for file, size in missing.items():
        read = reader(stack, source, file, size)
        header = read_hf.tensor_header(file, size, read, remote=True, source=source)
        check_shard(file, header, listed)
        pieces = []
        for name, (kind, dims, start) in sorted(header.items(), key=lambda item: item[1][2]):
            if not wanted(name):
                continue
            if kind not in read_hf.NUMBERS:
                raise Refused(f"Choose a checkpoint in BF16, F16 or F32 because {file} stores {name} as {kind}.")
            width = read_hf.ELEMENT_BYTES[kind]
            if name in TABLES:
                if tuple(dims) != shape:
                    raise Refused(f"Choose a checkpoint with a token table of shape {shape} because {name} has shape {dims}.")
                stride = width * shape[1]
                pieces.extend((start + i * stride, start + (i + 1) * stride, True) for i in rows)
                dims = [len(rows), shape[1]]
            else:
                pieces.append((start, start + width * math.prod(dims), False))
            end = offset + width * math.prod(dims)
            head[name] = dict(dtype=kind, shape=dims, data_offsets=[offset, end])
            offset = end
        shards.append((read, pieces))
    if not head or (not listed and not any(k.startswith("mtp.") for k in head)):
        raise Refused("Choose a checkpoint with a look-ahead layer and a shared token table.")
    text = json.dumps(head, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text, offset, shards


def copy_ranges(out, read, pieces):
    for group in groups(pieces):
        first = group[0][0]
        data = memoryview(read(first, group[-1][1] - first))
        for start, end in group:
            out.write(data[start - first:end - first])


def write(path, source, missing, listed, shape, rows, tell):
    with ExitStack() as stack:
        header, payload, shards = plan(source, missing, listed, shape, rows, stack)
        size = payload + len(header)
        total = sum(missing.values())
        free = shutil.disk_usage(path.parent).free
        if size > free:
            unit = "byte" if free == 1 else "bytes"
            raise Unusable(f"The extract needs {size:,} bytes and this disk has {free:,} {unit} free. Free space or set HF_HOME to another disk.")
        transfer = sum(group[-1][1] - group[0][0] for _, pieces in shards for group in groups(pieces))
        tell(f"the look-ahead layer, {size / 1e9:.4g} GB of {total / 1e9:.4g} GB, {transfer:,} payload bytes to transfer, {size:,} bytes to store")
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temporary = Path(folder, "partial")
            with temporary.open("wb") as out:
                out.write(header)
                for read, pieces in shards:
                    copy_ranges(out, read, pieces)
            read_hf.read_header(temporary)
            temporary.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(source, missing, listed, shape, tell):
    from huggingface_hub.constants import HF_HOME
    from huggingface_hub.utils import WeakFileLock

    rows = table_rows(shape[0])
    key = [source.name, source.revision, missing, listed, shape, rows]
    folder = Path(HF_HOME, "fast", "look-ahead", hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest())
    path = folder / "look-ahead.safetensors"
    folder.mkdir(parents=True, exist_ok=True)
    with WeakFileLock(folder / "download.lock"):
        stamp = path.with_suffix(".sha256")
        cached = path.is_file() and stamp.is_file() and stamp.read_bytes() == digest(path).encode()
        if not cached:
            write(path, source, missing, listed, shape, rows, tell)
            stamp.write_bytes(digest(path).encode())
        tensors = read_hf.read_tensors(folder, [path.name], listed={})
        expected = {k for k, v in listed.items() if v in missing and wanted(k)}
        if not tensors or (listed and set(tensors) != expected):
            raise Unusable(f"Remove {path} and retry because its tensors disagree with the index.")
        # The digest covers the raw tensor bytes in the order reported, without the header.
        with path.open("rb") as f:
            f.seek(min(entry[3] for entry in tensors.values()))
            payload = hashlib.file_digest(f, "sha256").hexdigest()
        source.extract = dict(path=str(path), cached=cached, shards=list(missing), tensors=list(tensors), sha256=payload, file_sha256=stamp.read_text())
        if set(TABLES).intersection(tensors):
            source.extract["table_rows"] = rows
        return tensors

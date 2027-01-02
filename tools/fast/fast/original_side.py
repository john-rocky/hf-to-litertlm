"""What the original model answers is the same for every file made from it. `choose` lets `model` keep it in a folder, so that it is asked once."""
import hashlib
import json
import os
import re
import secrets
from contextvars import ContextVar
from pathlib import Path

from .new_file import whole_or_none
from .publish import is_still

written = ContextVar("original_files", default=None)
folder = ContextVar("original_side", default=None)


def stamp(path):
    """The size and the time of the last change. An earlier version wrote the device and inode numbers in front, which can change by themselves."""
    s = path.lstat()
    return [s.st_size, s.st_mtime_ns]


def write_key(stream):
    """The first line of a log is a random word, and the record of the run holds it too."""
    key = secrets.token_hex(16)
    stream.write(json.dumps(key).encode() + b"\n")
    return key


def read_key(stream):
    """None where this is no log. An earlier version wrote the numbers of the log itself."""
    try:
        key = json.loads(stream.readline())
    except ValueError:
        return None
    if isinstance(key, list):
        return key if len(key) == 2 and key[1] == os.fstat(stream.fileno()).st_ino else None
    return key if isinstance(key, str) and re.fullmatch("[0-9a-f]{32}", key) else None


def key_of(place):
    log = place / ".written"
    if log.is_symlink() or not log.is_file():
        return None
    with log.open("rb") as stream:
        return read_key(stream)


def start_log(place):
    with (place / ".written").open("xb") as stream:
        return write_key(stream)


def remember(place, path, temporary):
    """Record the identity before the move. A killed child may never write a report."""
    saved = stamp(temporary)
    if not place:
        return saved
    log = place / ".written"
    if log.is_file() and not log.is_symlink():
        with log.open("r+b") as stream:
            if read_key(stream):
                entry = [str(path.relative_to(place)), saved]
                stream.seek(0, os.SEEK_END)
                stream.write(b"\n" + json.dumps(entry).encode())
    return saved


def discard(place, key):
    """The caller knows that `place` is a folder of this run."""
    log = place / ".written"
    if not key or key_of(place) != key:
        return
    before = log.lstat()
    layers, sources = {}, []
    with log.open("rb") as stream:
        stream.readline()
        for line in stream:
            try:
                name, *_, saved = json.loads(line)  # an earlier version wrote the number of the folder in between
            except (TypeError, ValueError):
                continue  # a stop may have cut a line short
            if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
                continue
            path = place / name
            folder = path.parent
            if folder != place and not layers.setdefault(folder, folder.parent == place and holds_layers(folder)):
                continue
            if not path.is_symlink() and path.is_file() and stamp(path) == saved[-2:]:
                if folder != place and path.name == "source":
                    sources.append(path)  # it tells whose folder this is
                else:
                    path.unlink()
    if is_still(before, log):
        log.unlink()
    for path in sources:
        path.unlink(missing_ok=True)
        if path.parent.is_dir() and not any(path.parent.iterdir()):
            path.parent.rmdir()


def holds_layers(folder):
    """The file `source` in a folder of saved layers holds the name of the folder (saved_layers.py)."""
    source = folder / "source"
    return (folder.suffix == ".layers" and not folder.is_symlink() and folder.is_dir() and not source.is_symlink() and source.is_file()
            and source.read_bytes() == folder.stem.encode())


def answered(read, texts, spans):
    """The answers of read(texts, spans), one list a text, where spans belong to the last texts. It reads only what no earlier file has asked."""
    if not (place := folder.get()):
        return read(texts, spans)
    place.mkdir(exist_ok=True)
    first = len(texts) - len(spans)
    asked = [[[int(t) for t in tokens], [int(n) for n in spans[i - first]] if i >= first else None] for i, tokens in enumerate(texts)]
    paths = [place / (hashlib.sha256(json.dumps(words).encode()).hexdigest() + ".json") for words in asked]
    missing = {path: i for i, path in enumerate(paths) if not path.is_file()}
    if missing:
        at = sorted(missing.values())
        found = read([texts[i] for i in at], [spans[i - first] for i in at if i >= first])
        for i, answer in zip(at, found, strict=True):
            with whole_or_none(paths[i]) as stream:
                json.dump(answer, stream)
                stream.flush()
                saved = remember(place, paths[i], Path(stream.name))
                if (files := written.get()) is not None:
                    files[paths[i].name] = saved
    return [json.loads(path.read_text()) for path in paths]

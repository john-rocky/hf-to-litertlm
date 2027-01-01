"""What the original model answers is the same for every file made from it. `choose` lets `model` keep it in a folder, so that it is asked once."""
import hashlib
import json
import os
from contextvars import ContextVar
from pathlib import Path

from .new_file import whole_or_none
from .publish import is_still

written = ContextVar("original_files", default=None)
folder = ContextVar("original_side", default=None)


def stamp(path):
    s = path.lstat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def start_log(place):
    log = place / ".written"
    with log.open("xb") as stream:
        key = stamp(log)[:2]
        stream.write(json.dumps(key).encode() + b"\n")
    return key


def remember(place, path, temporary):
    """Record the identity before the move. A killed child may never write a report."""
    saved = stamp(temporary)
    if not place:
        return saved
    log = place / ".written"
    if log.is_file() and not log.is_symlink():
        with log.open("r+b") as stream:
            s = os.fstat(stream.fileno())
            if stream.readline() == json.dumps([s.st_dev, s.st_ino]).encode() + b"\n":
                entry = [str(path.relative_to(place)), stamp(path.parent)[:2], saved]
                stream.seek(0, os.SEEK_END)
                stream.write(b"\n" + json.dumps(entry).encode())
    return saved


def discard(place, key):
    log = place / ".written"
    if log.is_symlink() or not log.is_file() or stamp(log)[:2] != key:
        return
    before = log.lstat()
    layers = {}
    with log.open("rb") as stream:
        if stream.readline() != json.dumps(key).encode() + b"\n":
            return
        for line in stream:
            try:
                name, parent, saved = json.loads(line)
            except (TypeError, ValueError):
                continue  # a stop may have cut a line short
            if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
                continue
            path = place / name
            folder = path.parent
            if folder != place and (folder.parent != place or folder.suffix != ".layers"):
                continue
            if folder.is_symlink() or not folder.is_dir() or stamp(folder)[:2] != parent:
                continue
            if folder != place and path.name == "source":
                layers[folder] = parent
            if not path.is_symlink() and path.is_file() and stamp(path) == saved:
                path.unlink()
    if is_still(before, log):
        log.unlink()
    for folder, parent in layers.items():
        if stamp(folder)[:2] == parent and not any(folder.iterdir()):
            folder.rmdir()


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

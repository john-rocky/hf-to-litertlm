"""The tuning child records what it creates while it holds the round's lock."""
import hashlib
import json
import os
from pathlib import Path

from .errors import Unusable

MARKER = "learn.json"


def record(marker, **entry):
    marker.seek(0, os.SEEK_END)
    marker.write("\n" + json.dumps(entry))
    marker.flush()
    os.fsync(marker.fileno())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def made(path, *targets, position=None, finished=False):
    """Record a file or folder before it can move, including its intended names."""
    if not (place := os.environ.get("FAST_TUNE_ROUND")):
        return
    folder, path = Path(place), Path(path)
    if not path.is_relative_to(folder):
        return
    info = path.lstat()
    names = [str(Path(p).relative_to(folder)) for p in (path, *targets)]
    with (folder / MARKER).open("r+", encoding="utf-8") as marker:
        content = {"sha256": digest(path)} if finished else {}
        record(marker, names=names, id=[info.st_dev, info.st_ino], position=position, **content)


def inventory(folder):
    """Read whole entries only. A stop can cut the last one short."""
    entries, contents = {}, {}
    with (folder / MARKER).open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if "names" in entry:
                for name in entry["names"]:
                    path = folder / name
                    if path.parent != folder and path.parent not in entries or path.is_symlink() or not path.exists():
                        continue
                    info = path.lstat()
                    if entry["id"] == [info.st_dev, info.st_ino]:
                        if "sha256" in entry:
                            contents[path] = entry["sha256"]
                        entries[path] = entry.get("position")
            else:
                entries.update(entry)
    for path, expected in contents.items():  # a later try can reuse an inode
        if digest(path) != expected:
            raise Unusable(f"{path} changed after tuning. It stays in place.")
    return entries

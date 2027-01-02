"""The tuning child records what it creates while it holds the round's lock."""
import hashlib
import json
import os
from pathlib import Path

from .errors import Unusable

MARKER = "learn.json"


class Unknown(Unusable):
    """Something in the folder of a round that the round did not write. That says nothing about the tuning, so nothing may be decided by it."""


def not_ours(path):
    return Unknown(f"{path} is not what this tuning wrote there. It stays in place. Move it away and repeat the same command.")


def round_id(folder):
    """The id of the round in this folder, or None. It is a random word, and in a record of an earlier version the numbers of the folder and of learn.json."""
    path = folder / MARKER
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        try:
            return json.loads(stream.readline())["id"] or None
        except (ValueError, KeyError, TypeError):
            return None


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
    # A folder needs no number: only files with a line of their own are removed from it. The number of a file stays while the round runs.
    number = None if path.is_dir() else path.lstat().st_ino
    names = [str(Path(p).relative_to(folder)) for p in (path, *targets)]
    with (folder / MARKER).open("r+", encoding="utf-8") as marker:
        content = {"sha256": digest(path)} if finished else {}
        record(marker, names=names, id=number, position=position, **content)


def is_made(path, number):
    """An earlier version wrote the device too, which can change, and both numbers of a folder. A folder with the name of a private one is enough there:
    only files with a line of their own are removed from it."""
    info = path.lstat()
    if path.is_dir():
        return number is None or number == [info.st_dev, info.st_ino] or isinstance(number, list) and path.name.startswith((".tune-", "tmp"))
    return info.st_ino == (number[-1] if isinstance(number, list) else number)


def was_copied(header, stream):
    """Lines are only added to learn.json, so it keeps its number. With another one the whole folder is a copy, and every file in it has a new number."""
    number = header["id"][1][1] if isinstance(header["id"], list) else header.get("file")
    return number is not None and number != os.fstat(stream.fileno()).st_ino


def inventory(folder):
    """Read whole entries only. A stop can cut the last one short. A file is known by its number, and in a copied folder by its content, or by its name alone
    where no content was recorded: the log and the saved state still change after their line is written."""
    entries, contents, sums, last = {}, {}, {}, {}

    def content(path):
        if path not in sums:
            sums[path] = digest(path)
        return sums[path]

    with (folder / MARKER).open(encoding="utf-8") as stream:
        copied = was_copied(json.loads(next(stream)), stream)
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
                    last[path] = entry
                    if is_made(path, entry["id"]) or "sha256" in entry and path.is_file() and content(path) == entry["sha256"]:
                        entries[path], contents[path] = entry.get("position"), entry.get("sha256")
            else:
                entries.update(entry)
    for path, entry in last.items() if copied else ():
        if path not in entries and "sha256" not in entry and path.is_file():
            entries[path] = entry.get("position")
    for path, expected in contents.items():  # a later try can reuse an inode
        if expected and content(path) != expected:
            raise not_ours(path)
    return entries

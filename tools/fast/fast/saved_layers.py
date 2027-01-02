"""Restart text rounding at the next visit. Publish the hidden states last, by a single rename."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from .optional_torch import torch

from . import by_inputs
from .errors import Unusable
from .original_side import remember, stamp
from .publish import exclusive_move, is_still, private_folder, staging_directory


def identity(a, original, pieces, head_only):
    """Match the command, tokens, local checkpoint and tool without another pass over the weight bytes."""
    folder = Path(original.weights["embed"].path).parent
    files = []
    for path in sorted(folder.iterdir()):
        if path.suffix == ".safetensors" or path.name in ("config.json", "model.safetensors.index.json"):
            stat = path.stat()
            files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    data = [a.origin, a.scales, pieces, head_only, files, torch.__version__, getattr(a, "auto_output", False)]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Saved:
    """Only numeric arrays and JSON. An unfinished visit can always be written again."""

    def __init__(self, a, original, pieces, head_only):
        self.state, self.start, self.counts = None, 0, []
        self.taken = {}
        self.original = original
        self.key = identity(a, original, pieces, head_only)
        self.shared = shared = getattr(a, "original_side", None)
        self.path = shared / (self.key + ".layers") if shared else Path(str(a.new) + ".layers")
        mark = self.path / "source"
        self.file = self.path / "state"
        if not self.path.exists():
            with private_folder(self.path.parent) as folder:
                ready = Path(folder) / "layers"
                ready.mkdir(mode=0o700)
                with (ready / "source").open("x") as stream:
                    stream.write(self.key)
                exclusive_move(ready, self.path)
            remember(shared, mark, mark)
        elif self.path.is_symlink() or mark.is_symlink() or not mark.is_file() or mark.read_text() != self.key:
            raise Unusable(f"{self.path} already exists and does not match this run. Choose another output name.")
        if os.name == "posix":
            import fcntl

            self.lock = mark.open("rb")
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.lock.close()
                raise Unusable(f"Another run is writing {self.path}.") from None
        self.mark = mark.lstat()
        self.record = self.path / "files.json"
        if self.record.is_symlink():
            raise Unusable(f"Remove the link at {self.record} before continuing.")
        self.previous = self.record.lstat() if self.record.exists() else None
        self.files = {}
        self.source = stamp(mark)
        if self.previous:
            try:
                record = json.loads(self.record.read_text())
                if not isinstance(record["files"], dict):
                    raise ValueError
                self.files = {name: [saved[-2:] for saved in found] for name, found in record["files"].items()}
                if record["source"][-2:] != self.source:
                    self.start_again(record["source"][-2])
            except (ValueError, KeyError, TypeError):
                raise Unusable(f"The record of saved layers changed in {self.path}.") from None
        if self.file.exists():
            self.check(self.file)
            try:
                with np.load(self.file, allow_pickle=False) as data:
                    self.start = int(data["start"])
                    if not 0 < self.start <= original.config.layers + int(a.output_bits == 4):
                        raise ValueError("invalid visit number")
                    self.counts = data["counts"].tolist()
                    self.taken = json.loads(str(data["taken"])) if "taken" in data else {}
                    keys = data["keys"].tolist()
                    if keys:
                        self.state = [{k: torch.from_numpy(data[f"{i}.{k}"]) for k in keys} for i in range(len(pieces))]
                    else:
                        self.state = []
            except (ValueError, KeyError, OSError, EOFError, BadZipFile) as why:
                raise Unusable(f"Cannot resume from {self.path} ({why}).") from None
            print(f"resume    {self.start} visits already finished in {self.path}", flush=True)

    def start_again(self, size):
        """A copied work folder can have lost the times of its files. In the cache of a run, whose folder has a name of this run, the files of the
        recorded names and sizes go, and they are made again."""
        paths = [path for name in self.files if os.path.lexists(path := self.path / name)]
        known = all(path.parent == self.path and not path.is_symlink() and path.is_file() and path.stat().st_size in {size for size, _ in self.files[path.name]}
                    for path in paths)
        if not self.shared or size != self.source[0] or not known:
            raise ValueError
        for path in [*paths, self.record]:
            path.unlink()
        self.previous, self.files = None, {}
        remember(self.shared, self.path / "source", self.path / "source")
        print(f"look at   The files in {self.path} have other times than in their record, as in a copy of the folder. They are made again.", flush=True)

    def check(self, path):
        current = stamp(path)
        if path.is_symlink() or current not in self.files.get(path.name, ()):
            raise Unusable(f"{path} does not belong to these saved layers, so it stays in place.")
        return current

    @contextmanager
    def output(self, target):
        with staging_directory(target) as (folder, install):
            temporary = Path(folder) / "array"
            with temporary.open("xb") as out:
                yield out
            old = []
            if os.path.lexists(target):
                old.append(self.check(target))
            # A stop on either side of the move leaves a known file.
            self.files[target.name] = [*old, remember(self.shared, target, temporary)]
            with staging_directory(self.record) as (place, save):
                data = Path(place) / "files"
                data.write_text(json.dumps({"source": self.source, "files": self.files}))
                remember(self.shared, self.record, data)
                if self.previous is None:
                    save(data)
                elif is_still(self.previous, self.record):
                    os.replace(data, self.record)
                else:
                    raise Unusable(f"The record of saved layers changed in {self.path}.")
            self.previous = self.record.lstat()
            if old:
                self.check(target)
                os.replace(temporary, target)
            else:
                install(temporary)

    def commit(self, layer, reading):
        state = reading.state if layer + 1 < self.original.config.layers + int(reading.head) else []
        arrays = {f"{i}.{k}": row.numpy() for i, piece in enumerate(state) for k, row in piece.items()}
        with self.output(self.file) as out:
            np.savez(out, start=layer+1, counts=reading.counts, taken=json.dumps(self.taken), keys=list(state[0]) if state else [], **arrays)

    def write(self, name, data):
        with self.output(self.path / name) as out:
            np.save(out, data, allow_pickle=False)

    def read(self, name):
        self.check(self.path / name)
        return np.load(self.path / name, mmap_mode="c", allow_pickle=False)

    def matrix(self, name, block):
        floors = {at: found for at, *found in self.read(name + ".floors").tolist()}
        return by_inputs.Kept(self.read(name + ".codes"), self.read(name + ".scales"), block, floors)

    def tables(self, names):
        from .expert_weights import Table

        cache, made = {}, {}
        for name in names:
            bank = self.original.weights[name]
            keys = [name + "_codes", name + "_scales"]
            if not self.original.config.mixture.gate and name.endswith("_up"):
                keys.append(name.removesuffix("up") + "gate_scales")
            cache[bank] = [self.read(key) for key in keys]
            for i, (key, array) in enumerate(zip(keys, cache[bank])):
                made[key] = Table(cache, bank, 16 if i else 4, array.shape[1] if i else bank.each[1], i, count=len(array) // bank.each[0])
        return made

    def remove(self):
        try:
            for name in self.files:
                path = self.path / name
                if path.parent != self.path or not path.is_file():
                    continue
                try:
                    self.check(path)
                except Unusable:
                    continue
                path.unlink()
            if self.previous and is_still(self.previous, self.record):
                self.record.unlink()
            mark = self.path / "source"
            if is_still(self.mark, mark):
                mark.unlink()
            self.path.rmdir()
        except OSError:
            print(f"Files left in {self.path} could not be removed safely.", flush=True)
        finally:
            if os.name == "posix":
                self.lock.close()

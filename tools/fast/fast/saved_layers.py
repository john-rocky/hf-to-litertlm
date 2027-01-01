"""Restart text rounding at the next visit. Publish the hidden states last, by a single rename."""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from .optional_torch import torch

from . import by_inputs
from .errors import Unusable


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
        self.path = Path(str(a.new) + ".layers")
        self.state, self.start, self.counts = None, 0, []
        self.original = original
        self.key = identity(a, original, pieces, head_only)
        mark = self.path / "source"
        self.file = self.path / "state"
        if not self.path.exists():
            self.path.mkdir(mode=0o700)
            mark.write_text(self.key)
        elif self.path.is_symlink() or not mark.is_file() or mark.read_text() != self.key:
            raise Unusable(f"{self.path} already exists and does not match this run. Choose another output name.")
        if os.name == "posix":
            import fcntl

            self.lock = mark.open("rb")
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.lock.close()
                raise Unusable(f"Another run is writing {self.path}.") from None
        if self.file.exists():
            try:
                with np.load(self.file, allow_pickle=False) as data:
                    self.start = int(data["start"])
                    if not 0 < self.start <= original.config.layers + int(a.output_bits == 4):
                        raise ValueError("invalid visit number")
                    self.counts = data["counts"].tolist()
                    keys = data["keys"].tolist()
                    if keys:
                        self.state = [{k: torch.from_numpy(data[f"{i}.{k}"]) for k in keys} for i in range(len(pieces))]
                    else:
                        self.state = []
            except (ValueError, KeyError, OSError, EOFError, BadZipFile) as why:
                raise Unusable(f"Cannot resume from {self.path} ({why}).") from None
            print(f"resume    {self.start} visits already finished in {self.path}", flush=True)

    @contextmanager
    def output(self, target):
        with tempfile.NamedTemporaryFile(dir=self.path, delete=False) as out:
            try:
                yield out
                out.close()
                os.replace(out.name, target)
            finally:
                out.close()
                Path(out.name).unlink(missing_ok=True)

    def commit(self, layer, reading):
        state = reading.state if layer + 1 < self.original.config.layers + int(reading.head) else []
        arrays = {f"{i}.{k}": row.numpy() for i, piece in enumerate(state) for k, row in piece.items()}
        with self.output(self.file) as out:
            np.savez(out, start=layer+1, counts=reading.counts, keys=list(state[0]) if state else [], **arrays)

    def write(self, name, data):
        with self.output(self.path / name) as out:
            np.save(out, data, allow_pickle=False)

    def read(self, name):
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
        names = {"source", "state", "head.sample", *(f"{i}.peaks" for i in range(self.original.config.layers))}
        for k in self.original.weights:
            names.update(k + suffix for suffix in (".codes", ".scales", ".floors", ".sum", ".rows", "_codes", "_scales"))
            if k.endswith(".expert_up"):
                names.add(k.removesuffix("up") + "gate_scales")
        for item in self.path.iterdir():
            if item.name in names:
                item.unlink()
        if os.name == "posix":
            self.lock.close()
        if not any(self.path.iterdir()):
            self.path.rmdir()

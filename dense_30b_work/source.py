"""Read checkpoint shards in order of use.

Download and verify each needed shard. Delete fetched shards after their last use.
Read a complete local checkpoint in place."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fetch
from common import LAYER, Tensors


def order(layers):
    """embedding; layer 0 .. N-1; norm and head."""
    return [["model.embed_tokens.weight"], *[[f"model.layers.{i}.{k}.weight" for k in LAYER] for i in range(layers)],
            ["model.norm.weight", "lm_head.weight"]]


def by_shard(folder, layers):
    """Group layers by shard so fewer shards are open at once."""
    where = json.loads((Path(folder) / "model.safetensors.index.json").read_text())["weight_map"]
    names = [sorted({where[f"model.layers.{i}.{k}.weight"] for k in LAYER}) for i in range(layers)]
    return sorted(range(layers), key=lambda i: (names[i][-1], names[i][0], i))


class Source(Tensors):
    def __init__(self, model, folder, shards, groups, ahead=2):
        folder = Path(folder)
        self.map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        self.files, self.model = {}, model
        self.whole = all((folder / n).exists() for n in set(self.map.values()))
        self.dir = folder if self.whole else Path(shards)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.want = {} if self.whole else json.loads((folder.parent / "source_manifest.json").read_text())["files"]
        self.last = {self.map[k]: i for i, g in enumerate(groups) for k in g}
        self.names = list(dict.fromkeys(self.map[k] for g in groups for k in g))
        self.jobs, self.pool, self.ahead = {}, ThreadPoolExecutor(ahead + 1), ahead

    def _fetch(self, name):
        if name not in self.jobs:
            self.jobs[name] = self.pool.submit(fetch.get, self.model, name, self.want[name], self.dir)
        return self.jobs[name]

    def _open(self, name):
        if name not in self.files and not self.whole:
            at = self.names.index(name)
            job = self._fetch(name)
            for n in self.names[at + 1:at + 1 + self.ahead]:
                self._fetch(n)
            job.result()
        return super()._open(name)

    def done(self, group):
        if self.whole:
            return
        for n, last in self.last.items():
            if last == group:
                if n in self.files:
                    os.close(self.files.pop(n)[0])
                (self.dir / n).unlink(missing_ok=True)

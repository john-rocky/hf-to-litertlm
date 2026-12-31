"""Make a random full-size DFlash 2 checkpoint for testing a Dory file.

    python tests/random_pass_drafter.py DORY_CONFIG DRAFT_CONFIG NEW_FOLDER
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast import drafter, passes


def write(language, settings, folder):
    c = passes.settings(json.loads(language.read_text()), 4096, 2)
    folder.mkdir()
    (folder / "config.json").write_bytes(settings.read_bytes())
    shapes = drafter.read_settings(folder, c).shapes()
    index, offset = {}, 0
    for name, shape in shapes.items():
        end = offset + 2 * math.prod(shape)
        index[drafter.tensor(name)] = dict(dtype="F16", shape=list(shape), data_offsets=[offset, end])
        offset = end
    header = json.dumps(index).encode()
    header += b" " * (-len(header) % 8)
    rng = np.random.default_rng(112)
    with (folder / "model.safetensors").open("xb") as f:
        f.write(len(header).to_bytes(8, "little") + header)
        for shape in shapes.values():
            x = rng.standard_normal(shape, dtype="f4") * .02
            if len(shape) == 1:
                x += 1
            if len(shape) == 3:
                x[:, 0] += 1
            f.write(x.astype("<f2"))
        print(f"{len(index)} tensors, {f.tell():,} bytes")


if __name__ == "__main__":
    write(*map(Path, sys.argv[1:]))

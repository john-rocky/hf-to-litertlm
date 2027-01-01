"""The plain decoder with the rounded numbers of a file, for tests that ask whether a graph computes what its numbers say."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast.check_expert_weights import tables_by_layer
from fast.check_file import File, tables
from fast.check_run import look_up
from fast.expert_weights import Bank
from fast.product_places import product_rows
from fast.read_hf import read_model


class Held:
    """The numbers of a file in place of those of the original."""
    def __init__(self, source, numbers):
        self.name, self.shape, self.numbers = source.name, numbers.shape, numbers
        self.path, self.offset = getattr(source, "path", None), getattr(source, "offset", 0)

    def rows(self, start, count):
        return self.numbers[start:start + count]


def with_numbers_of(folder, path, context=256):
    """The model in `folder`, but with every matrix as `path` holds it. A checkpoint could not always hold these numbers: where a cache is
    compressed, rounding came after the expansion of keys and values had gone into the queries and the output."""
    model, file = read_model(folder, context), File(path)
    if getattr(model.config, "hybrid", None):
        from fast.hybrid_proof import opened, stored, unpack

        matrices = stored(opened(path), model.weights | model.vectors)
        for name, weight in model.weights.items():
            model.weights[name] = Held(weight, unpack(matrices[name]))
        return model
    held = {"embed": look_up(tables(file)[0], np.arange(model.config.vocab))}
    for name, stack, first, rows in product_rows(file.decoder, model, model.config):
        held[name] = np.concatenate([m.floats(0, m.rows) for m in stack])[first:first + rows]
    for name, numbers in held.items():
        model.weights[name] = Held(model.weights[name], numbers)
    for i, bank in tables_by_layer(file.decoder, "decode").items():
        for part in ("gate", "up", "down"):
            name = f"{i}.expert_{part}"
            if name in model.weights:
                model.weights[name] = Bank(Held(w, bank[part].floats(e)) for e, w in enumerate(model.weights[name].weights))
    return model

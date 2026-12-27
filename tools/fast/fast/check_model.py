"""The lines kernels, logits, control and limits for a file that was made from an original model, where there is no older file.

The measure for the logits is the plain decoder of reference.py, which gives what the transformers library gives, with the ROUNDED
numbers that stand in the file. So the rounding plays no part, and the same narrow limit holds as between two files. The angle of a head
(position times frequency) is made as the graph makes it too, in 32 bits: with 64 bits a right file with 32,768 slots was refused. That these
numbers are the original's is shown by the line weights (see check_rounding.py). A process of its own runs it:

    python -m fast.check_model FILE FOLDER CONTEXT THREADS        prints one line of the test after the other as JSON"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .check import tell_lines
from .check_file import File, layers, tables
from .check_logits import Comparison, slots_first
from .check_rounding import product_places, stored_by_place
from .check_run import look_up, multiply
from .reference import decoder


class Measure:
    """What the reference says about one token: the scores of the next one, and its own rows of the cache."""

    def __init__(self, scores, rows):
        self.answers, self.rows = {"logits": scores.astype("f4")}, rows


class AgainstTheOriginal(Comparison):
    def __init__(self, file, original, threads):
        super().__init__(file, file, threads)
        self.original = original

    def run(self):
        logits, control = super().run()
        return logits._replace(details=logits.details | {"angles_of_the_plain_decoder": "32 bits, as in the graph"}), control

    def _read(self):
        """The reference reads the text at once, and behind it the token that the graph gets in the last slot. No token sees a later one,
        so that one changes nothing for the others."""
        c, size, programs = self.original.config, self.size, self.programs[self.new]
        ends = {at + programs[name].count - 1 for at, name in self.places if "logits" in programs[name].outputs}
        ends = sorted({0, size // 2, size - 1} | ends)
        positions = np.array([*range(size), *([self.last] if self.last >= size else [])])
        tokens, n = np.take(self.text.tokens, positions, mode="wrap"), len(positions)
        empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")
        with ThreadPoolExecutor(self.threads) as pool:
            numbers = Numbers(self.new, self.original, pool, [*ends, *range(size, n)])
            *caches, scores = decoder(
                c, numbers, numbers.vectors(tokens), positions, np.arange(n), np.tri(n, dtype="?"), lambda layer, q: empty.copy(), lambda layer: empty.copy(), in_32_bits=True
            )
        rows = {}
        for layer, pair in enumerate(caches):
            for part, x in zip("kv", pair):
                name = f"kv_cache_{part}_{layer}"
                shape = slots_first(np.empty(programs["decode"].port(name)[1], "?"), programs["decode"].slots).shape[1:]
                rows[name] = x.swapaxes(0, 1).astype("f4").reshape(n, *shape)
        self.text.cache = {name: x[:size] for name, x in rows.items()}
        at_places = zip([*ends, *range(size, n)], scores)
        self.measure = {int(positions[at]): Measure(row, {name: x[at : at + 1] for name, x in rows.items()}) for at, row in at_places}


class Numbers:
    """weight(name) for the reference: the matrices of the file, and the gains of the original, which the file holds to the last bit."""

    def __init__(self, file, original, pool, wanted):
        self.original, self.pool, self.wanted = original, pool, wanted
        self.table, self.parts, stored = tables(file)[0], {}, stored_by_place(file.decoder, "decode")
        for layer, parts, place in product_places(layers(file.decoder), "back" in original.weights):
            first = 0
            for part in parts:
                name = part if layer is None else f"{layer}.{part}"
                rows = original.weights[name].shape[0]
                self.parts[name] = stored[place], first, rows
                first += rows
        self.input, self.products = None, {}

    def vectors(self, tokens):
        return look_up(self.table, tokens)

    def __call__(self, name):
        if name in self.parts:
            return Part(self, name)
        if name.endswith("_bias"):
            return np.float32(0)  # the products hold it already
        return np.frombuffer(self.original.vectors[name].codes(0, 1), "<f4")

    def product(self, m, x):
        """x with a whole matrix of the file. q, k and v ask one after the other for the same x, and may lie in one matrix."""
        if self.input is not x:
            self.input, self.products = x, {}
        if m.identity not in self.products:
            self.products[m.identity] = multiply(m, x.astype("f4"), self.pool)
        return self.products[m.identity]


class Part:
    """Some rows of the matrices that lie at one place of the graph, such as q in a matrix that holds q, k and v."""

    def __init__(self, numbers, name):
        self.numbers, (self.stack, self.first, self.rows) = numbers, numbers.parts[name]
        self.only = numbers.wanted if name == "head" else None  # the reference asks for the scores behind every token

    def times(self, x):
        x, found, begin = x if self.only is None else x[self.only], [], 0
        for m in self.stack:
            low, high = max(self.first, begin), min(self.first + self.rows, begin + m.rows)
            if low < high:
                found.append(self.numbers.product(m, x)[:, low - begin : high - begin])
            begin += m.rows
        return np.concatenate(found, -1)


def main(path, folder, context, threads):
    from . import spread
    from .read_hf import read_model

    file, original = File(path), read_model(Path(folder), int(context))
    if file.spread:
        original, _ = spread.turned(original)
    tell_lines(lambda: AgainstTheOriginal(file, original, int(threads)), alone=True)


if __name__ == "__main__":
    from .check_stopped import guarded

    guarded(main, sys.argv[1:])

"""Reduce vocabulary scores without holding a whole head or a text by vocabulary array."""
import numpy as np

from . import tiles
from .check_stopped import NotFinished


class Scores:
    """Save inputs at the last projection. All texts can then share one read of each row."""

    def __init__(self, targets=None, span=None, *, suppress_eos=False):
        self.suppress_eos = suppress_eos
        self.targets = None if targets is None else np.asarray(targets, dtype=int)
        self.span = span

    def times(self, x):
        self.x = np.asarray(x if self.span is None else x[self.span], "f4")
        self.high = np.full(len(self.x), -np.inf, "f4")
        self.best = np.zeros(len(self.x), int)
        self.valid = np.ones(len(self.x), bool)
        if self.targets is not None:
            self.total = np.zeros(len(self.x), "f8")
            self.actual = np.full(len(self.x), np.nan, "f4")
        return 0.

    def add(self, first, w, scale, size, products=None, bias=None, cap=0.):
        with np.errstate(over="ignore", invalid="ignore"):
            for start in range(0, len(self.x), size):
                part = slice(start, start + size)
                x = self.x[part]
                values = x @ w.T
                if products:
                    products.add("head", first, w, x, values)
                if bias is not None:
                    values += bias
                values *= scale
                self.valid[part] &= np.isfinite(values).all(1)
                if cap:
                    values = cap * np.tanh(values / cap)
                if self.suppress_eos and first <= 1 < first + len(w):
                    values[:, 1-first] = -np.inf
                high = self.high[part]
                peak = values.max(1)
                if self.targets is None:
                    # Earlier rows win ties, including ties across tiles.
                    np.copyto(self.best[part], first + values.argmax(1), where=peak > high)
                else:
                    indices = self.targets[part] - first
                    take = np.flatnonzero((indices >= 0) & (indices < len(w)))
                    self.actual[part][take] = values[take, indices[take]]
                    # Rescale the old sum to the new origin before adding this block.
                    peak = np.maximum(peak, high)
                    self.total[part] *= np.exp(high.astype("f8") - peak)
                    values -= peak[:, None]
                    self.total[part] += np.exp(values, out=values).sum(1, dtype="f8")
                np.maximum(high, peak, out=high)

    def result(self):
        if self.targets is None:
            return np.where(self.valid, self.best, -1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.valid, self.actual.astype("f8") - self.high - np.log(self.total), np.nan)


def score(readers, read, vocab, scale, pool=None, products=None, bias=None, cap=0.):
    """read(start, count) returns exactly those rows of the output matrix."""
    tile = tiles.current.get()
    step = tile.rows(readers[0].x.shape[-1])
    for first in range(0, vocab, step):
        n = min(step, vocab - first)
        w = np.asarray(read(first, n), "f4")
        if w.shape != (n, readers[0].x.shape[-1]):
            raise NotFinished(f"Missing output weights in rows {first} to {first + n - 1}.")
        b = None if bias is None else bias[first:first + n].reshape(-1)

        def one(reader):
            # Products judges the whole agreement passage (at most 217 rows) against one noise floor.
            reader.add(first, w, scale, 256 if products else tile.tokens, products, b, cap)

        if pool is None or len(readers) == 1:
            for reader in readers:
                one(reader)
        else:
            list(pool.map(one, readers))
        del w
    return [reader.result() for reader in readers]

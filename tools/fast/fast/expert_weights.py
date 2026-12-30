"""Read expert matrices from a checkpoint and round one bank into graph constants."""
from collections import deque

import numpy as np

from .errors import Refused, Unusable
from .quantize import LEAST_BLOCK_SCALE
from .quantize import LARGEST_BLOCK_SCALE, RUN, as_stored, block_scales, row_scales, signed_codes
from .record import Matrix
from .squared_relu import SQUARE


class Bank:
    """One matrix per expert. The checkpoint may give them separate names or offsets in a single tensor."""

    def __init__(self, weights):
        self.weights = tuple(weights)
        first = self.weights[0]
        self.experts, self.each = len(self.weights), first.shape
        self.shape = self.experts * self.each[0], self.each[1]
        self.order = sorted(range(self.experts), key=lambda e: (self.weights[e].path, self.weights[e].offset))

    def expert(self, e):
        return read_expert(self.weights[e])


def read_expert(weight, start=0, count=None):
    """One disk read, whether a bank supplies the weight or a worker got it on its own."""
    try:
        return weight.rows(start, weight.shape[0] if count is None else count)
    except (OSError, ValueError):
        raise Unusable(f"Download {weight.path.name} again because the checkpoint cannot read {weight.name} from it.") from None


class Table(Matrix):
    """One graph constant. Its rows are in row, expert order, with no scales of their own."""

    inside = True
    scale_bits = 0

    def __init__(self, cache, bank, bits, width, index, dual=False, count=None):
        self.cache, self.bank, self.bits, self.index = cache, bank, bits, index
        count = count or bank.experts + cache.inside
        self.shape = bank.each[0] * count, width
        self.tensor_shape = bank.each[0], count, 1, width
        self.dual = dual
        self.identity = id(bank), index, dual

    def codes(self, start, count):
        if not count:
            return b""
        data = self.cache.get(self.bank, self.dual)[self.index]
        return memoryview(data)[start:start + count].cast("B")

    def scales(self, start, count):
        return b""


class Tables:
    """Packed arrays for the last bank requested, shared by its codes and scales."""

    def __init__(self, mixture, pool, threads, progress=None):
        self.progress, self.names = progress, {}
        self.bits, self.block = mixture.bits, mixture.block
        self.gate = getattr(mixture, "gate", True)
        self.square = getattr(mixture, "square", SQUARE)
        self.inside = getattr(mixture, "inside", 0)
        self.dense = {}
        self.pool, self.threads = pool, threads
        self.bank = self.found = None

    def pair(self, bank, dual=False):
        width = bank.each[1]
        blocks = width // (self.block or width)
        return Table(self, bank, self.bits, width, 0, dual), Table(self, bank, 16, blocks, 1, dual)

    def tables(self, name, bank, dense=None):
        if self.progress:
            self.names[bank] = name
        if self.inside:
            down = name.endswith(".expert_down")
            rows, width = bank.each
            expected = (rows, width * self.inside) if down else (rows * self.inside, width)
            if dense is None or dense.shape != expected:
                raise Refused(f"Give {name} a dense matrix of size {expected} to split among its last {self.inside} experts.")
            self.dense[bank] = dense, down
        dual = not self.gate and name.endswith(".expert_up")
        codes, scales = self.pair(bank, dual)
        result = {name + "_codes": codes, name + "_scales": scales}
        if dual:
            result[name.removesuffix("up") + "gate_scales"] = Table(self, bank, 16, scales.shape[1], 2, True)
        return result

    def get(self, bank, dual=False):
        if (bank, dual) == self.bank:
            return self.found
        self.clear()
        rows, width = bank.each
        stride = bank.experts + self.inside
        codes = np.empty((rows * stride, width * self.bits // 8), "i1")
        scales = np.empty((rows * stride, width // (self.block or width)), "<f2")
        order = bank.order
        if self.inside:
            dense, down = self.dense[bank]
            weights = (*bank.weights, dense)
            order = sorted(range(len(weights)), key=lambda e: (weights[e].path, weights[e].offset))
        pending = deque()
        if self.progress:
            self.progress.part(self.names[bank])
            done = 0
            self.progress.place(done, stride, "experts done")
        try:
            for e in order:
                # Read on this thread so scheduling cannot reorder disk seeks.
                if len(pending) == self.threads:
                    pending.popleft().result()
                    if self.progress:
                        done += 1
                        self.progress.place(done, stride, "experts done")
                if e == bank.experts:
                    self.round_dense(bank, dense, down, codes, scales, dual)
                    if self.progress:
                        done += self.inside
                        self.progress.place(done, stride, "experts done")
                    continue
                pending.append(self.pool.submit(self.round_expert, bank.weights[e].name, bank.expert(e), codes[e::stride], scales[e::stride], dual))
            while pending:
                pending.popleft().result()
                if self.progress:
                    done += 1
                    self.progress.place(done, stride, "experts done")
        finally:
            # A failed expert must not leave jobs writing into a discarded bank.
            for work in pending:
                work.cancel()
                if not work.cancelled():
                    # Preserve the first failure if a second expert also failed.
                    work.exception()
        self.bank = bank, dual
        self.found = self.square.split(codes, scales) if dual else (codes, scales)
        return self.found

    def clear(self):
        self.bank = self.found = None

    def round_dense(self, bank, weight, down, codes, scales, dual):
        # Read whole rows in one pass. Even for down, keep at most one expert's worth of floats.
        first, stride = bank.experts, bank.experts + self.inside
        rows, width = bank.each
        if not down:
            for j in range(self.inside):
                part = slice(first + j, None, stride)
                self.round_expert(weight.name, read_expert(weight, j * rows, rows), codes[part], scales[part], dual)
            return
        step = max(1, rows // self.inside)
        for start in range(0, rows, step):
            count = min(rows - start, step)
            data = read_expert(weight, start, count)
            for j in range(self.inside):
                part = slice(start * stride + first + j, (start + count) * stride, stride)
                self.round_expert(weight.name, data[:, j * width:(j + 1) * width], codes[part], scales[part])
            del data

    def round_expert(self, name, weight, codes, scales, dual=False):
        minimum = self.square.minimum if dual else LEAST_BLOCK_SCALE
        step = max(1, RUN // weight.shape[1])
        for start in range(0, len(weight), step):
            part = slice(start, start + step)
            w = weight[part]
            if not np.isfinite(w).all():
                raise Unusable(f"{name} holds values that are not finite numbers.")
            if self.bits == 4:
                with np.errstate(over="ignore", invalid="ignore"):
                    scale = block_scales(w, self.block, "error", minimum)
            else:
                scale = as_stored(row_scales(w.reshape(-1, self.block or w.shape[1]))).reshape(len(w), -1)
                scale = np.maximum(scale, minimum)
            if scale.max() > (self.square.maximum if dual else LARGEST_BLOCK_SCALE):
                raise Refused(f"{name} holds values too large for 16 bit scales.")
            stored = scale.astype("<f2")
            scales[part] = stored
            codes[part] = signed_codes(w, stored.astype("<f4"), self.bits, self.block)

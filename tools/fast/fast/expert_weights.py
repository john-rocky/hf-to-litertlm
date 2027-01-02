"""Read expert matrices from a checkpoint and round one bank into graph constants."""
import os
from collections import deque
from tempfile import TemporaryFile

import numpy as np

from . import tiles
from .errors import Refused, Unusable
from .quantize import LEAST_BLOCK_SCALE
from .quantize import LARGEST_BLOCK_SCALE, RUN, as_stored, block_scales, calibrated_rows, row_scales, signed_codes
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
        count = count or cache.stride(bank)
        self.shape = bank.each[0] * count, width
        self.tensor_shape = bank.each[0], count, 1, width
        self.dual = dual
        self.identity = id(bank), index, dual

    def codes(self, start, count):
        if not count:
            return b""
        data = self.cache.get(self.bank, self.dual)[self.index]
        if isinstance(self.cache, Tables) and self.cache.scratch:
            # Do not keep the pages of a large mapping resident during a sequential write.
            row = data.strides[0]
            if count * row > self.cache.limit:
                return memoryview(data)[start:start + count].cast("B")
            self.cache.scratch.seek(data.offset + start * row)
            piece = self.cache.scratch.read(count * row)
            if len(piece) != count * row:
                raise Unusable("The temporary expert table ended early.")
            return piece
        return memoryview(data)[start:start + count].cast("B")

    def scales(self, start, count):
        return b""


class Tables:
    """Packed arrays for the last bank requested, shared by its codes and scales."""

    def __init__(self, mixture, pool, threads, progress=None):
        self.progress, self.names, self.energy = progress, {}, {}
        self.bits, self.block = mixture.bits, mixture.block
        self.gate = getattr(mixture, "gate", True)
        self.square = getattr(mixture, "square", SQUARE)
        self.inside = getattr(mixture, "inside", 0)
        self.dense, self.mixture = {}, mixture
        self.pool, self.threads = pool, threads
        self.bank = self.found = self.scratch = None
        self.limit = tiles.current.get().bytes

    def block_for(self, bank):
        if not getattr(self.mixture, "blocks", ()):
            return self.block
        return self.mixture.block_for(int(self.names[bank].partition(".")[0]))

    def stride(self, bank):
        return getattr(self.mixture, "padded", bank.experts) + self.inside

    def pair(self, bank, dual=False):
        width = bank.each[1]
        blocks = width // (self.block_for(bank) or width)
        return Table(self, bank, self.bits, width, 0, dual), Table(self, bank, 16, blocks, 1, dual)

    def tables(self, name, bank, dense=None):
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
        stride = self.stride(bank)
        block = self.block_for(bank)
        columns = width * self.bits // 8, width // (block or width)
        total = rows * stride
        step = max(1, self.limit // (columns[0] + (6 if dual else 2) * columns[1]))
        if step >= stride:
            step -= step % stride
        if self.progress:
            self.progress.part(self.names[bank])
            self.progress.place(0, total, "rows done")
        if total <= step:
            self.found = self.piece(bank, dual, block, columns, 0, total)
            if self.progress:
                self.progress.place(total, total, "rows done")
        else:
            # Keep checkpoint reads in one pass. Scales may be requested long after their codes.
            with TemporaryFile() as file:
                sizes = (columns[0],) + (2 * columns[1],) * (2 if dual else 1)
                offsets = [sum(sizes[:i]) * total for i in range(len(sizes))]
                for start in range(0, total, step):
                    count = min(step, total - start)
                    arrays = self.piece(bank, dual, block, columns, start, count)
                    for data, at, size in zip(arrays, offsets, sizes, strict=True):
                        file.seek(at + size * start)
                        data.tofile(file)
                    del arrays, data
                    if self.progress:
                        self.progress.place(start + count, total, "rows done")
                file.flush()
                self.found = tuple(np.memmap(file, "i1" if not i else "<f2", "r", offset=at,
                                             shape=(total, columns[bool(i)])) for i, at in enumerate(offsets))
                # Keep a reader while the mappings themselves can outlive this cache.
                self.scratch = os.fdopen(os.dup(file.fileno()), "rb")
        self.bank = bank, dual
        return self.found

    def clear(self):
        if self.scratch:
            self.scratch.close()
        self.scratch = self.bank = self.found = None

    def piece(self, bank, dual, block, columns, start, count):
        """A flat interval can begin and end between two experts of the same row."""
        stride = self.stride(bank)
        routed = stride - self.inside
        codes = np.empty((count, columns[0]), "i1")
        scales = np.empty((count, columns[1]), "<f2")
        pending = deque()

        def run(e):
            offset = (e - start) % stride
            return (start + offset) // stride, slice(offset, None, stride)

        for e in range(bank.experts, routed):
            _, part = run(e)
            codes[part] = 0
            scales[part] = 1
        try:
            for e in bank.order:
                first, part = run(e)
                n = len(codes[part])
                if not n:
                    continue
                if len(pending) == self.threads:
                    pending.popleft().result()
                w = bank.weights[e]
                x = bank.expert(e) if n == bank.each[0] else read_expert(w, first, n)
                pending.append(self.pool.submit(self.round_expert, w.name, x, codes[part], scales[part], block, dual))
                del x
            if self.inside:
                dense, down = self.dense[bank]
                rows, width = bank.each
                step = max(1, min(rows // self.inside, self.limit // (4 * dense.shape[1])))
                if down:
                    for low in range(start // stride, (start + count - 1) // stride + 1, step):
                        high = min(low + step, (start + count - 1) // stride + 1)
                        data = read_expert(dense, low, high - low)
                        for j in range(self.inside):
                            first, part = run(routed + j)
                            a, b = max(first, low), min(first + len(codes[part]), high)
                            if a < b:
                                take = slice(a - first, b - first)
                                x = data[a-low:b-low, j*width:(j+1)*width]
                                self.round_expert(dense.name, x, codes[part][take], scales[part][take], block)
                else:
                    for j in range(self.inside):
                        first, part = run(routed + j)
                        if n := len(codes[part]):
                            x = read_expert(dense, j * rows + first, n)
                            self.round_expert(dense.name, x, codes[part], scales[part], block, dual)
            while pending:
                pending.popleft().result()
        finally:
            for work in pending:
                if not work.cancel():
                    work.exception()
        return self.square.split(codes, scales) if dual else (codes, scales)

    def round_expert(self, name, weight, codes, scales, block, dual=False):
        minimum = self.square.minimum if dual else LEAST_BLOCK_SCALE
        step = max(1, min(RUN, self.limit // 4) // weight.shape[1])
        for start in range(0, len(weight), step):
            part = slice(start, start + step)
            w = weight[part]
            if not np.isfinite(w).all():
                raise Unusable(f"{name} holds values that are not finite numbers.")
            if self.bits == 4:
                with np.errstate(over="ignore", invalid="ignore"):
                    scale = block_scales(w, block, "error", minimum)
            elif name in self.energy:
                scale = calibrated_rows(w, self.energy[name], half=True)
            else:
                scale = as_stored(row_scales(w.reshape(-1, block or w.shape[1]))).reshape(len(w), -1)
                scale = np.maximum(scale, minimum)
            if scale.max() > (self.square.maximum if dual else LARGEST_BLOCK_SCALE):
                raise Refused(f"{name} holds values too large for 16 bit scales.")
            stored = scale.astype("<f2")
            scales[part] = stored
            codes[part] = signed_codes(w, stored.astype("<f4"), self.bits, block)

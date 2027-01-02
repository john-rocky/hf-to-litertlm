"""Interleave independently rounded experts in the order used by the graph."""
import numpy as np

from . import tiles
from .errors import Unusable


class Columns:
    """Small tables stay in memory. Write larger ones directly into reserved scratch space."""

    def __init__(self, file, rows, stride, columns, dtype):
        self.shape = rows * stride, columns
        self.dtype = np.dtype(dtype)
        self.stride, self.file, self.start = stride, file, file.tell() if file else 0
        self.pending = set(range(stride))
        size = self.shape[0] * columns * self.dtype.itemsize
        self.data = np.empty(self.shape, dtype) if not file or size <= tiles.current.get().bytes else None
        if file:
            file.seek(self.start + size)

    def put(self, expert, values):
        if expert not in self.pending or values.shape != (self.shape[0] // self.stride, self.shape[1]):
            raise Unusable(f"Invalid or repeated rows for expert {expert}.")
        self.pending.remove(expert)
        if self.data is not None:
            self.data[expert::self.stride] = values
            return
        size = self.shape[1] * self.dtype.itemsize
        end = self.file.tell()
        for i, row in enumerate(np.ascontiguousarray(values, self.dtype)):
            self.file.seek(self.start + (i * self.stride + expert) * size)
            if self.file.write(row) != size:
                raise Unusable("A short write interrupted the expert table.")
        self.file.seek(end)

    def finish(self):
        if self.pending:
            raise Unusable(f"The table has no rows for expert {min(self.pending)}.")
        if self.file is None:
            return self.data
        if self.data is not None:
            self.file.seek(self.start)
            self.data.tofile(self.file)
            self.data = None
        self.file.seek(self.start + self.shape[0] * self.shape[1] * self.dtype.itemsize)
        return self.start, self.shape, self.dtype

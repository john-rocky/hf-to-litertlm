"""Read the vision decoder's expert columns directly for the independent weight and answer checks."""
import numpy as np

from .check_expert_weights import CheckpointMatrix, Sources
from .check_sources import NUMBERS, Tensor
from .errors import Refused
from .read_hf import Weight


class Columns(CheckpointMatrix):
    def read(self, files, row=None):
        data = np.memmap(self.path, NUMBERS[self.kind], mode="r", offset=self.start, shape=self.stored)
        block = data.T[self.first:self.first + self.shape[0]]
        if row is not None:
            block = block[row:row+1]
        return Tensor(block, self.kind, block.shape, 1.)


class CheckedWeight(Weight):
    def __init__(self, source, name):
        super().__init__(source.path, name, source.kind, source.shape, source.start)
        self.source = source

    def rows(self, start, count):
        return self.source.read(None).floats(start, start + count)


class VisionSources(Sources):
    def __init__(self, c, layer, entries):
        super().__init__(dict(hidden_size=c.hidden), mixture=c.mixture)
        base = f"model.layers.{layer}.mlp.experts."
        # Infer orientation from both projections, even if one of them is square.
        self.columns = True
        for part, shape in (("down", (c.hidden, c.mixture.width)), ("gate_up", (2*c.mixture.width, c.hidden))):
            entry = entries.get(base + part + "_proj")
            if entry and shape[0] != shape[1]:
                self.columns = tuple(entry[3][1:]) == shape[::-1]
                break

    def add(self, name, suffix, entry):
        packed = {"gate_up_proj": ("gate", "up"), "gate_proj": ("gate",), "up_proj": ("up",), "down_proj": ("down",)}
        if suffix not in packed:
            return super().add(name, suffix, entry)
        if self.layout == "individual":
            raise Refused(f"The original mixes expert layouts at {name}.")
        self.layout = "joined"
        path, offset, kind, shape = entry
        parts = packed[suffix]
        rows, width = self.sizes[parts[0]]
        stored = (rows * len(parts), width)
        if self.columns:
            stored = stored[::-1]
        if tuple(shape) != (self.n, *stored) or kind not in NUMBERS:
            raise Refused(f"Check the dimensions and number type of {name}.")
        size = np.dtype(NUMBERS[kind]).itemsize * rows * width
        for j, part in enumerate(parts):
            if self.parts[part]:
                raise Refused(f"The original gives {part} twice at {name}.")
            for expert in range(self.n):
                start = offset + expert * size * len(parts)
                if self.columns:
                    source = Columns(path, start, kind, rows, width)
                    source.stored, source.first = stored, j * rows
                else:
                    source = CheckpointMatrix(path, start + j * size, kind, rows, width)
                self.parts[part][expert] = source
        return True

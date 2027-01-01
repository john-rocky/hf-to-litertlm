"""Decode rows of original tensors for the independent weight checks."""
import numpy as np

from . import fp8

NUMBERS = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}


class Tensor:
    """A tensor of the original, times the factor that the weights of the file carry for it. `more`: what is added to its numbers."""

    def __init__(self, data, kind, shape, factor, more=0.0, offset=0):
        self.scales, self.offset = kind if isinstance(kind, fp8.Scales) else None, offset
        self.data, self.brain, self.factor, self.more = data.view(fp8.dtype(kind, NUMBERS)).reshape(shape[0], -1), kind == "BF16", np.float32(factor), np.float32(more)

    def floats(self, start, stop):
        x = self.data[start:stop]
        if self.scales:
            x = self.scales.decode(x, self.offset + start * x.shape[1])
        x = (np.ascontiguousarray(x).astype("<u4") << 16).view("<f4") if self.brain else x.astype("<f4")
        x[np.abs(x) < np.finfo("f4").tiny] = 0  # a GPU does the same, and a CPU is slow with such numbers
        x = x if self.factor == 1 else x * self.factor
        return x + self.more if self.more else x

    def cut(self, run):
        """Two tensors: the rows that take turns in this one, `run` of the first and then `run` of the second."""
        rows = self.data.reshape(-1, 2, run, self.data.shape[1])
        parts = [Tensor.__new__(Tensor) for _ in range(2)]
        for n, part in enumerate(parts):
            part.__dict__ = self.__dict__ | {"data": rows[:, n].reshape(-1, self.data.shape[1])}
        return parts


def mapped_tensor(files, entry, factor=1., more=0.):
    path, offset, kind, shape = entry
    if path not in files:
        files[path] = np.memmap(path, "u1", "r")
    stop = offset + int(np.prod(shape)) * np.dtype(fp8.dtype(kind, NUMBERS)).itemsize
    return Tensor(files[path][offset:stop], kind, shape, factor, more, offset)


class SelectedRows:
    """Index the mapped projection a batch at a time."""

    def __init__(self, data, indices):
        self.data, self.indices = data, indices
        self.shape = len(indices), data.shape[1]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, rows):
        return self.data[self.indices[rows]]


def delta_projections(found, layer, name, tensor, settings):
    from copy import copy
    from .errors import Refused

    keys = settings["linear_num_key_heads"]
    heads = settings["linear_num_value_heads"]
    key, value = settings["linear_key_head_dim"], heads * settings["linear_value_head_dim"] // keys
    if name == "linear_attn.in_proj_qkvz":
        q, k, v, z = np.split(np.arange(2 * keys * (key + value)).reshape(keys, -1), [key, 2 * key, 2 * key + value], axis=1)
        parts = {"channels": np.concatenate([x.ravel() for x in (q, k, v)]), "z": z.ravel()}
    else:
        b, a = np.arange(2 * heads).reshape(keys, 2, -1).transpose(1, 0, 2)
        parts = {"b": b.ravel(), "a": a.ravel()}
    if tensor.data.shape != (sum(map(len, parts.values())), settings["hidden_size"]):
        raise Refused(f"Check the shape of {name} in layer {layer}.")
    for role, indices in parts.items():
        if (layer, role) in found:
            raise Refused(f"Layer {layer} has two projections for {role}.")
        piece = copy(tensor)
        piece.data = SelectedRows(tensor.data, indices)
        found[layer, role] = piece

"""Pick a form of a joined file by the length of the input."""

from bisect import bisect_left
import math

import numpy as np

from .model import Error, Model, fixed, shape
from .runtime import CpuRunner, NUMPY_TYPES, input_values

__all__ = ["Buckets", "pad_and_run"]


def _bucket_table(source, lengths):
    entries = list(source.signatures)
    if lengths is None:
        try:
            lengths = [float(key) for key in entries]
        except ValueError as exc:
            raise Error("Supply one length for each signature in file order") from exc
    lengths = [float(value) for value in lengths]
    if (len(entries) != len(lengths) or len(set(lengths)) != len(lengths)
            or any(not math.isfinite(number) or number <= 0 for number in lengths)):
        raise Error("Supply one positive length for each signature in file order, each only once")
    numeric_keys = {f"{length:g}" for length in lengths}
    if set(entries) == numeric_keys:
        entries = [f"{length:g}" for length in lengths]
    return zip(*sorted(zip(lengths, entries)))


class Buckets:
    def __init__(self, path, lengths=None):
        self.model = Model(path)
        self.lengths, self.signatures = _bucket_table(self.model, lengths)

    def pick(self, length):
        index = bisect_left(self.lengths, length)
        if not math.isfinite(length) or length < 0 or index == len(self.lengths):
            raise Error("Supply a length between zero and that of the longest form")
        return self.signatures[index]


def pad_and_run(buckets, length, inputs, *, input_name, length_name, axis=-1):
    """Zero-pad one input and pass its real axis length in the model's length input."""
    key = buckets.pick(length)
    source = buckets.model
    signature = source.signatures[key]
    graph = source.model.subgraphs[signature.graph]
    if input_name == length_name or any(label not in signature.inputs for label in (input_name, length_name)):
        raise Error("Choose distinct data and length inputs from the selected signature")
    if input_name not in inputs:
        raise Error(f"Supply the data input {input_name!r}")
    value = np.asarray(inputs[input_name])
    tensor = graph.tensors[signature.inputs[input_name]]
    lengths = graph.tensors[signature.inputs[length_name]]
    if not fixed(tensor) or not fixed(lengths) or len(shape(tensor)) != value.ndim or not -value.ndim <= axis < value.ndim:
        raise Error("Supply a fixed-shape data and length input and a valid padding axis")
    axis %= value.ndim
    actual = value.shape[axis]
    padding = shape(tensor)[axis] - actual
    if padding < 0:
        raise Error("Pick a longer form that fits the unpadded input")
    dtype = NUMPY_TYPES.get(lengths.type)
    if dtype is None or dtype.kind not in "iuf" or math.prod(shape(lengths)) != 1:
        raise Error("Export the real length input as a numeric scalar or a one-element tensor")
    widths = [(0, padding) if i == axis else (0, 0) for i in range(value.ndim)]
    real = np.full(shape(lengths), actual, dtype=dtype)
    if int(real.item()) != actual:
        raise Error("Export the real length with a dtype that can represent it")
    values = {**inputs, input_name: np.pad(value, widths), length_name: real}
    return CpuRunner(source, signature).call(input_values(source, signature, values))

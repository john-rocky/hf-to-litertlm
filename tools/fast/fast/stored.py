"""The weights of an old file as Matrix objects: where their numbers lie, and how they are stored. Nothing is read before it is asked for."""
import numpy as np

from .errors import Refused, Unusable
from .old_graph import BITS
from .record import Matrix

BLOCKWISE = 2  # the number of this kind of quantisation in the schema


class Stored(Matrix):
    """Rows of a tensor. `runs` lists them as (first row, number of rows), one behind the other; None takes the whole tensor.

    A joined matrix does not always hold all rows of q, then those of k, then those of v. Some files join them key head by key head."""

    def _take(self, runs, rows):
        self.runs = ((0, rows),) if runs is None else tuple(runs)
        if any(first < 0 or first + count > rows for first, count in self.runs):
            raise Unusable(f"the weight {self.tensor.name} has {rows} rows, and the graph takes more from it")
        return sum(count for _, count in self.runs)

    @property
    def identity(self):
        """Two weights with the same identity are the same numbers in the file."""
        return self.at, self.runs, self.shape, self.bits, self.block, self.scale_bits, getattr(self, "scales_at", None)

    def same_binding(self, other):
        """Signatures may store separate copies of the scales for shared codes."""
        if (self.at, self.runs, self.shape, self.bits, self.block, self.scale_bits) != (
                other.at, other.runs, other.shape, other.bits, other.block, other.scale_bits):
            return False
        return not self.scale_bits or self.scales(0, self.shape[0]) == other.scales(0, other.shape[0])

    def _pieces(self, at, size, start, count):
        """`count` rows of `size` bytes from the row `start` on, as they lie in the file."""
        for first, rows in self.runs:
            take = min(rows - start, count)
            if take > 0:
                yield self.source.read(at + (first + start) * size, take * size)
                count, start = count - take, 0
            else:
                start -= rows

    def _rows(self, at, size, start, count):
        pieces = list(self._pieces(at, size, start, count))
        return pieces[0] if len(pieces) == 1 else b"".join(map(bytes, pieces))


class StoredMatrix(Stored):
    def __init__(self, graph, tensor, runs=None):
        self.tensor, self.source = tensor, graph.model.source
        whole = tensor.shape if len(tensor.shape) == 2 else (1, int(np.prod(tensor.shape)))
        self.shape = self._take(runs, whole[0]), whole[1]
        if tensor.type not in ("FLOAT32", "FLOAT16", "INT8", "INT4", "INT2"):
            raise Refused(f"The weights are stored as {tensor.type}; this tool takes 2 bits, 4 bits, 8 bits and floating point numbers.")
        self.bits = BITS[tensor.type]
        self.at, count, self.section = tensor.place
        if count * 8 != whole[0] * whole[1] * self.bits or whole[1] * self.bits % 8:
            raise Unusable(f"the weight {tensor.name} has {count} bytes, which does not fit its size {list(whole)}")
        if tensor.type in ("FLOAT32", "FLOAT16"):
            self.block = self.scale_bits = 0
            return
        self._scales(graph, whole)

    def _scales(self, graph, whole):
        q = self.tensor.quantization
        if q is None:
            raise Unusable(f"the weight {self.tensor.name} has no scales")
        if self.bits == 2:
            if len(self.tensor.shape) != 2 or q.number(4, "B") not in (0, BLOCKWISE) or q.number(6):
                raise Refused("INT2 needs a matrix with scales for whole rows or blocks.")
            if q.vector(3)[1] not in (0, whole[0]) or np.any(q.numbers(3, "<i8")):
                raise Refused("INT2 needs zero points of zero.")
            self.zeros = bool(q.vector(3)[1])
        if q.number(4, "B") == BLOCKWISE:
            details = q.table(5)
            if self.bits == 2 and (details is None or not 0 <= details.number(0) < len(graph.tensors)):
                raise Refused("The block scales of an INT2 matrix are missing.")
            scale, self.block = graph.tensors[details.number(0)], details.number(2)
            if self.bits == 2:
                if details.number(1) != -1 or self.block != 128 or q.vector(2)[1] or self.zeros:
                    raise Refused("INT2 blocks need 128 columns and no zero points.")
                if scale.shape != (whole[0], whole[1] // 128) or scale.table.number(5, "?") or not scale.place:
                    raise Refused("INT2 block scales must be a constant table of shape [rows, columns / 128].")
                self.external_scales = bool(scale.table.number(10, "I"))
            if details.number(1) > 0 or details.vector(3)[1] or self.block < 1 or whole[1] % self.block:
                raise Refused("The weights have blocks of a kind that this tool does not know.")
            if scale.type not in ("FLOAT16", "FLOAT32"):
                raise Refused(f"The scales of the weights are stored as {scale.type}, which this tool does not know.")
            self.scale_bits, (self.scales_at, count, _) = BITS[scale.type], scale.place
            if count * 8 != whole[0] * (whole[1] // self.block) * self.scale_bits:
                raise Unusable(f"the weight {self.tensor.name} has too few or too many scales")
            return
        self.block, self.scale_bits = 0, 32
        self.scales_at, count = q.vector(2)
        if count != whole[0] or q.number(6) != 0:
            raise Refused(f"The weights have {count} scales for {whole[0]} rows; this tool takes one scale a row, or blocks.")
        if q.vector(3)[1] and np.any(q.numbers(3, "<i8")):
            raise Refused("The weights have zero points, which this tool does not know.")

    def _check(self, start, count):
        if start < 0 or count < 0 or start + count > self.shape[0]:
            raise IndexError("rows outside the matrix")

    def codes(self, start, count):
        self._check(start, count)
        return self._rows(self.at, self.shape[1] * self.bits // 8, start, count)

    def scales(self, start, count):
        self._check(start, count)
        if not self.scale_bits:
            return b""
        return self._rows(self.scales_at, (self.shape[1] // self.block if self.block else 1) * self.scale_bits // 8, start, count)


class StoredFilter(StoredMatrix):
    """Four time rows of signed bytes. Each scale belongs to one channel across the four rows."""

    def _scales(self, graph, whole):
        t = self.tensor
        q = t.quantization
        if (t.type != "INT8" or len(t.shape) != 4 or t.shape[:3] not in ((1, 1, 4), (1, 4, 1))
                or not q or q.number(4, "B") or q.number(6) != 3 or q.vector(2)[1] != t.shape[-1]
                or q.vector(3)[1] not in (0, t.shape[-1]) or np.any(q.numbers(3, "<i8"))):
            raise Refused("The convolution filter needs four rows of signed bytes with one scale per channel and zero points of zero.")
        scales = q.numbers(2, "<f4")
        if not (np.isfinite(scales) & (scales > 0)).all():
            raise Refused("The scales of the convolution filter must be positive finite numbers.")
        self.block, self.scale_bits = 4, 32
        self.scales_at, _ = q.vector(2)

    def floats(self):
        channels = np.frombuffer(self.scales(0, 1), "<f4")
        return (np.frombuffer(self.codes(0, 1), "i1").reshape(4, -1) * channels).ravel()


class StoredFade(Stored):
    """What each head keeps, written before each of its three writes. Only the first one fades."""

    bits, block, scale_bits = 32, 0, 0

    def __init__(self, graph, tensor):
        self.tensor, (self.at, size, self.section) = tensor, tensor.place
        if tensor.type != "FLOAT32" or tensor.shape[-1] != 3:
            raise Refused(f"{tensor.name} needs three 32-bit floats per head.")
        steps = tensor.values().reshape(-1, 3)
        if not np.isfinite(steps).all() or not (steps[:, 0] > 0).all():
            raise Refused(f"{tensor.name} needs a positive finite fade for each head.")
        if steps[:, 1:].view("u1").any():
            raise Refused("A head must fade only on the first of its three writes.")
        self.numbers = steps[:, 0].copy()
        self.runs, self.shape = ((0, size // 4),), (1, len(steps))

    def floats(self):
        return self.numbers

    def codes(self, start, count):
        return self.numbers.astype("<f4").tobytes() if count else b""


class StoredRow(Stored):
    """A row of 32-bit numbers: the gain of a norm or a bias. `runs` counts its numbers, as if each were a row."""

    bits, block, scale_bits = 32, 0, 0

    def __init__(self, graph, tensor, runs=None):
        self.tensor, self.source = tensor, graph.model.source
        whole = int(np.prod(tensor.shape))
        self.at, size, self.section = tensor.place
        if tensor.type != "FLOAT32":
            raise Refused(f"The gains and biases of the model are stored as {tensor.type}; this tool takes 32-bit numbers.")
        if size != 4 * whole:
            raise Unusable(f"the weight {tensor.name} has {size} bytes for {whole} numbers")
        self.shape = 1, self._take(runs, whole)

    def codes(self, start, count):
        if (start, count) not in ((0, 0), (0, 1), (1, 0)):
            raise IndexError("rows outside the matrix")
        return self._rows(self.at, 4, 0, self.shape[1]) if count else b""

    def scales(self, start, count):
        return b""


def row_parts(flow, steps):
    """Recognize parallel products joined on their last axis. Keep the order of the join."""
    if len(steps) < 2 or len({s.inputs[0] for s in steps}) != 1:
        return
    by_output = {s.outputs[0]: s for s in steps}
    if any(s.kind != "FULLY_CONNECTED" or s.inputs[1] not in flow.fixed or any(x is not None for x in s.inputs[2:])
           or s.operator.option(0, "b") or len(flow.readers[s.outputs[0]]) != 1 for s in steps):
        return
    join = flow.readers[steps[0].outputs[0]][0]
    if join.kind != "CONCATENATION" or set(join.inputs) != set(by_output) or len(join.inputs) != len(steps):
        return
    if join.operator.option(0) not in (-1, len(flow.tensors[join.outputs[0]].shape) - 1) or join.operator.option(1, "b"):
        return
    return tuple(by_output[x] for x in join.inputs)


class FirstRows(Matrix):
    """The first rows of a stored matrix as a matrix of their own."""

    def __init__(self, stored, count):
        self.stored, self.shape = stored, (count, stored.shape[1])
        self.bits, self.block, self.scale_bits = stored.bits, stored.block, stored.scale_bits
        self.identity = stored.identity, count

    def _check(self, start, count):
        if start < 0 or count < 0 or start + count > self.shape[0]:
            raise IndexError("rows outside the matrix")

    def codes(self, start, count):
        self._check(start, count)
        return self.stored.codes(start, count)

    def scales(self, start, count):
        self._check(start, count)
        return self.stored.scales(start, count)


class JoinedRows(Matrix):
    """A down projection stored as consecutive groups of output rows."""

    def __init__(self, graph, tensors):
        self.pieces = tuple(StoredMatrix(graph, t) for t in tensors)
        first = self.pieces[0]
        self.bits, self.block, self.scale_bits = first.bits, first.block, first.scale_bits
        layout = {(x.shape[1], x.bits, x.block, x.scale_bits) for x in self.pieces}
        self.at = tuple(x.at for x in self.pieces)
        if len(layout) != 1 or len(set(self.at)) != len(self.at) or any(x.section != first.section for x in self.pieces):
            raise Refused("The parts of a down projection need distinct rows in one format inside the decoder.")
        self.source, self.section = first.source, first.section
        self.shape = sum(x.shape[0] for x in self.pieces), first.shape[1]
        self.runs = ((0, self.shape[0]),)
        self.identity = tuple(x.identity for x in self.pieces)

    def _read(self, method, start, count):
        if start < 0 or count < 0 or start + count > self.shape[0]:
            raise IndexError("rows outside the joined matrix")
        result = []
        for x in self.pieces:
            take = min(count, x.shape[0] - start)
            if take > 0:
                result.append(getattr(x, method)(start, take))
                count -= take
            start = max(0, start - x.shape[0])
        return b"".join(result)

    def codes(self, start, count):
        return self._read("codes", start, count)

    def scales(self, start, count):
        return self._read("scales", start, count)

    def stand_ins(self, parts, name):
        at = 0
        for x in self.pieces:
            if x.at in parts:
                raise Refused("Two projections use the same group of output rows.")
            parts[x.at] = [(0, name, at, x.shape[0])]
            at += x.shape[0]

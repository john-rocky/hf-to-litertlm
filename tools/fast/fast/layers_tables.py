"""Move a shared projection between its own matrix and the last slots of an expert table.

The table order is row, expert, column. Up and gate split by rows, down by columns.
For squared ReLU, up has one set of codes and two tables of scales.
"""
import numpy as np

from .errors import Refused
from .record import Matrix
from .squared_relu import Folded, SQUARE


def rows(table, start, count):
    """A run of complete rows including all expert slots, as bytes."""
    stride = table.tensor.shape[1]
    return np.frombuffer(table.codes(start * stride, count * stride), "u1").reshape(count, stride, -1)


def common(name, scales, square=SQUARE):
    # At the lower limit the packed search may already have raised a scale.
    if not ((scales > square.minimum) & (scales <= square.maximum)).all():
        raise Refused(f"The scales of {name} in --layers-from may change with --form experts.with_dense.")


class Moved(Matrix):
    """Copy the routed slots and optionally append the shared pieces."""

    inside = True
    scale_bits = 0

    def __init__(self, table, want, shared, down, factor, rescale=1.):
        self.rescale = rescale
        self.table, self.shared, self.down, self.factor = table, shared, down, factor
        self.shape, self.bits, self.tensor_shape = want.shape, want.bits, want.tensor_shape
        self.n = want.cache.mixture.padded if shared else self.tensor_shape[1]

    def scales(self, start, count):
        return b""

    def codes(self, start, count):
        if not count:
            return b""
        height, stride = self.tensor_shape[:2]
        first, skip = divmod(start, stride)
        length = (skip + count + stride - 1) // stride
        data = rows(self.table, first, length)[:, :self.n]
        if self.rescale != 1:
            scaled = data.view("<f2").astype("f4") * self.rescale
            if not ((scaled >= 2.**-14) & (scaled <= np.finfo("f2").max)).all():
                raise Refused("The expert scales of --layers-from cannot fit this graph.")
            data = scaled.astype("<f2").view("u1")
        if self.shared:
            name, matrix = self.shared
            read = matrix.scales if self.bits == 16 else matrix.codes
            pieces = stride - self.n
            if self.down:
                extra = np.frombuffer(read(first, length), "u1").reshape(length, pieces, -1)
            else:
                extra = np.stack([np.frombuffer(read(i * height + first, length), "u1").reshape(length, -1) for i in range(pieces)], axis=1)
            if self.factor != 1:
                scales = extra.view("<f2")
                common(name, scales)
                extra = (scales * self.factor).view("u1")
            data = np.concatenate((data, extra), axis=1)
        return data.reshape(length * stride, -1)[skip:skip + count].tobytes()


class Separate(Matrix):
    """The last slots as a matrix again. Read only a few MiB of routed rows at a time."""

    bits, scale_bits = 4, 16

    def __init__(self, name, want, mixture, codes, scales, gate, source):
        self.name, self.shape, self.block = name, want.shape, want.block
        self.n, self.down = mixture.padded, name.endswith(".down")
        self.data, self.steps, self.gate = codes, scales, gate
        self.square = source

    def read(self, table, start, count):
        height, stride = table.tensor.shape[:2]
        step = max(1, (4 << 20) * 8 // (stride * table.shape[1] * table.bits))
        while count:
            piece, first = divmod(start, height)
            size = min(step, height - first, count)
            data = rows(table, first, size)
            part = data[:, self.n:] if self.down else data[:, self.n + piece]
            if table is self.steps and self.gate:
                scales = part.view("<f2") / self.square.up
                common(self.name, scales, self.square)
                if not np.array_equal(scales * self.square.gate, rows(self.gate, first, size)[:, self.n + piece].view("<f2")):
                    raise Refused(f"The two scales of {self.name} in --layers-from disagree.")
                part = scales
            yield part.tobytes()
            count, start = count - size, start + size

    def codes(self, start, count):
        return b"".join(self.read(self.data, start, count))

    def scales(self, start, count):
        return b"".join(self.read(self.steps, start, count))


def take_tables(old, original, wanted, matrices):
    c = original.config
    m = c.mixture
    if not old.experts or old.config.expert_layers != c.expert_layers:
        raise Refused("The expert layers of --layers-from differ from this model.")
    source = None if m.gate else old.config.mixture.square
    if isinstance(source, Folded):
        source = source.separate(old.config.mixture.total * source.weight, float(np.float32(m.total)))
    for layer in c.expert_layers:
        before = old.experts.parts["decode"][layer].inside
        after = m.inside
        prefix = f"{layer}.expert_"
        # The model writer binds the router as a product, with its own quantization.
        matrices[prefix + "router"].inside = False
        for role in (("gate", "up", "down") if m.gate else ("up", "down")):
            name = f"{layer}.{role}"
            codes, scales = (prefix + role + ending for ending in ("_codes", "_scales"))
            dual = not m.gate and role == "up"
            gate = prefix + "gate_scales" if dual else None
            shared = None
            for key in [codes, scales] + ([gate] if dual else []):
                table, want = matrices.get(key), wanted[key]
                h, _, _, width = want.tensor_shape
                if not table or table.bits != want.bits or table.tensor.shape != (h, m.padded + before, 1, width):
                    raise Refused(f"The shape, bits or block of {key} in --layers-from do not match this model.")
                table.tensor_shape = table.tensor.shape
            if before != after:
                dense = matrices.get(name) if after else wanted[name]
                if (before and after or not dense or dense.shape != original.weights[name].shape or dense.bits != 4
                        or dense.scale_bits != 16 or dense.block != m.block or c.shared_width != (before or after) * m.width):
                    raise Refused(f"The block or scale precision of {name} changes with --form experts.with_dense.")
                if after:
                    shared = name, dense
                else:
                    matrices[name] = Separate(name, dense, m, matrices[codes], matrices[scales], matrices.get(gate), source)
            factors = {codes: (1, 1), scales: (1, 1)}
            if dual:
                factors.update({scales: (SQUARE.up, source.up), gate: (SQUARE.gate, source.gate)})
            for key, (factor, previous) in factors.items():
                if before != after or factor != previous:
                    matrices[key] = Moved(matrices[key], wanted[key], shared, role == "down", factor, factor / previous)
    return source

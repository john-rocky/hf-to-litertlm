"""Rounds the matrices of an original model to 8 or 4 bits, a run of rows at a time.

8 bits   one scale a row: the largest value of the row / 127
4 bits   one scale for every 32 columns of a row: the largest value of the block / 7, or the smaller scale that a search finds, because
         cutting off the few largest values often costs less than coarser steps for all the others

Every step is taken in 32 bits, so the same weights give the same bytes. 8 bits give the bytes of LiteRT's own quantizer, and so do 4 bits
with its own search, which is here as "clip" for the comparison with files that were made by it. A row does not depend on its neighbours:
it is the same number for number whether a matrix is read whole, in runs, or joined with another one.
"""
from itertools import batched

import numpy as np

from . import tiles
from .errors import Refused, Unusable
from .record import Matrix
from .squared_relu import SQUARE

LEAST = np.float32(1e-9)  # in place of zero where something is divided by it
LEAST_BLOCK_SCALE = np.float32(2.0**-14)  # of a row too: the smallest 16 bit number with full precision. A GPU raises a smaller one, and zero is an error in a runtime
LEAST_COMMON_SCALE = SQUARE.minimum
LARGEST_COMMON_SCALE = SQUARE.maximum
LARGEST_BLOCK_SCALE = 65280.0  # a matrix that needs a larger one is refused
RUN = 1 << 19  # weights that one thread takes at a time: few enough to stay in the cache of a processor

# The search for a scale: which parts of the largest value / 7 are tried, and how often the best of them is improved afterwards.
PARTS = (1.0, 0.94, 0.88, 0.82, 0.76, 0.7)
IMPROVEMENTS = 2

# The search of LiteRT's own quantizer: STEPS is what the rounding noise is reckoned with, SEARCHES how often the clip is improved.
STEPS = 8
SEARCHES = 10


def to_bfloat16(x):
    """32 bit numbers rounded to the 8 leading bits that bfloat16 keeps, ties to the even one."""
    bits = x.view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view("<f4")


def as_stored(scale):
    """Scales as a runtime will use them. A CPU keeps only the 8 leading bits of a scale, so the search weighs just such scales."""
    return np.maximum(to_bfloat16(scale), LEAST_BLOCK_SCALE)


def block_codes(x, scale):
    codes = np.rint(x / scale)
    return np.clip(codes, -8, 7, out=codes)


def squared_error(x, scale):
    error = block_codes(x, scale)
    error *= scale
    error -= x
    error *= error
    return error.sum(1, keepdims=True)


def search_scale(x, plain, stored=as_stored):
    """The scale of every block that leaves the least squared error. x is [blocks, columns], plain [blocks, 1].

    Parts of the plain scale are tried first. Then the codes of the best one are kept, and the scale that fits these codes best,
    sum(codes * x) / sum(codes * codes), takes its place wherever that lowers the error.
    """
    best = stored(plain * np.float32(PARTS[0]))
    least = squared_error(x, best)

    def keep_better(scale):
        nonlocal best, least
        error = squared_error(x, scale)
        better = error < least
        best, least = np.where(better, scale, best), np.where(better, error, least)

    for part in PARTS[1:]:
        keep_better(stored(plain * np.float32(part)))
    for _ in range(IMPROVEMENTS):
        codes = block_codes(x, best)
        size = (codes * codes).sum(1, keepdims=True)
        fitted = (codes * x).sum(1, keepdims=True) / np.maximum(size, np.float32(1))
        keep_better(stored(np.where(size > 0, fitted, best)))
    return best


def better_clip(x, clip):
    """One step from a clip towards the one with the least squared error. x is [blocks, columns], clip [blocks, 1].

    Values beyond the clip lose what lies beyond it; all values lose what rounding takes, which grows with the clip.
    """
    noise = np.float32(1 / (12 * STEPS**2))
    above, below = np.greater_equal(x, clip), np.less_equal(x, -clip)
    beyond = np.sum(x, axis=1, where=above, keepdims=True) - np.sum(x, axis=1, where=below, keepdims=True)
    count = np.count_nonzero(above, axis=1, keepdims=True).astype("<f4") + np.count_nonzero(below, axis=1, keepdims=True).astype("<f4")
    return beyond / (count * (1 - noise) + noise * x.shape[1])


def search_clip(x):
    """The clip of every block. A block whose clip no longer moves is done; it would stay the same in every further step."""
    clip, moving = np.ones((len(x), 1), "<f4"), np.arange(len(x))
    for _ in range(SEARCHES):
        new = better_clip(x, clip[moving])
        moved = (new != clip[moving])[:, 0]
        clip[moving] = new
        x, moving = x[moved], moving[moved]
        if not len(moving):
            break
    return clip


def row_scales(w, least=0.0):
    return np.maximum(np.abs(w).max(1, keepdims=True) / np.float32(127), np.float32(least or LEAST / 127))


def calibrated_rows(w, energy, *, half=False):
    """Choose a nearby INT8 scale by the squared input of each column. Keep every code within half a step."""
    base = row_scales(w, LEAST_BLOCK_SCALE)
    best = as_stored(base) if half else base
    if half and best.max() > LARGEST_BLOCK_SCALE:
        return best

    def loss(scale):
        codes = np.rint(w / scale).clip(-127, 127)
        error = (codes * scale - w) ** 2
        if half:
            # The CPU uses the same codes with bfloat16 scales.
            error += (codes * as_stored(scale) - w) ** 2
        return np.sum(error * energy, axis=1, keepdims=True)

    least = loss(best)
    for factor in (1 - 1 / 512, 1 + 1 / 512):
        scale = np.maximum(base * factor, LEAST_BLOCK_SCALE)
        if half:
            scale = np.minimum(scale, LARGEST_BLOCK_SCALE).astype("f2").astype("f4")
        cost = loss(scale)
        better = cost < least
        best, least = np.where(better, scale, best), np.minimum(cost, least)
    return best


def unpacked_codes(w, scale, bits, block):
    x = (w.reshape(len(w), -1, block) / scale[:, :, None]).reshape(w.shape) if block else w / scale
    low, high = (-8, 7) if bits == 4 else (-127, 127)
    return np.clip(np.rint(x, out=x), low, high, out=x)


def signed_codes(w, scale, bits, block):
    x = unpacked_codes(w, scale, bits, block).astype("i1")
    return (x[:, 0::2] & 15) | (x[:, 1::2] << 4) if bits == 4 else x


def block_scales(w, block, search, least=0.0, half=False):
    """Use "error" for the lowest squared error among tried scales, and "bounded" to keep that choice only if it passes the half-step test.
    Use "clip" for the runtime's clipping search. With None, floor the largest absolute block value, divide by seven, and convert to the stored scale."""
    x = w.reshape(-1, block or w.shape[1])
    stored = lambda scale: np.maximum(as_stored(scale) if block or half else scale, np.float32(least))
    largest = np.maximum(np.abs(x).max(1, keepdims=True), LEAST)
    if search == "clip":
        largest = np.minimum(largest, search_clip(x))
    plain = largest / np.float32(7)
    scale = search_scale(x, plain, stored) if search == "error" else stored(plain)
    if search == "bounded":
        # The ordinary search can trade a clipped outlier for less error elsewhere.
        # Keep its choice wherever even the outlier is within half a step.
        best = search_scale(x, plain, stored)
        fits = (x.max(1, keepdims=True) <= 7.5 * best) & (x.min(1, keepdims=True) >= -8.5 * best)
        scale = np.where(fits, best, scale)
    return scale.reshape(len(w), -1)


def weights_per_scale(scales, name):
    """How many weights of this matrix share one scale, 0 = the whole row. `mixed` leaves 32 to the two matrices in front of the
    activation: with one scale a row in these two as well, MiniCPM5-2B read texts that the rounding had not seen clearly worse."""
    role = name.rpartition(".")[2]
    if isinstance(scales, dict):  # of blocks.py
        return scales["z" if role in ("a", "b") else role]
    if scales == "mixed":
        return 32 if role in ("gate", "up") else 0
    return 0 if scales == "row" else int(scales)


def check_width(columns, block, advice="Use --rounding text without --scales to fit each width, or use --bits 8."):
    if block and columns % block:
        raise Refused(f"A matrix has {columns} columns, and {block} weights cannot share a scale there. {advice}")
    if columns % 2:
        raise Refused(f"A matrix has {columns} columns. 4 bits need an even width. Use --bits 8.")


def floor_count(w, scales, bits, least):
    """Count a nonempty row once even when several blocks in it need the minimum scale."""
    if not (scales == least).any():
        return 0, len(w)
    largest = np.abs(w.reshape(len(w), scales.shape[1], -1)).max(2)
    small = (largest > 0) & (largest < np.float32(least) * (7 if bits == 4 else 127))
    return np.count_nonzero((small & (scales == least)).any(1)), np.count_nonzero(largest.any(1))


def finite_rows(weights, start, count):
    w = weights.rows(start, count)
    if not np.isfinite(w).all():
        raise Unusable(f"{weights.name} holds values that are not finite numbers. Check the original model.")
    return w


class Rounded(Matrix):
    """A matrix whose numbers are rounded when they are asked for. The scales are kept, the weights are read again for the codes.

    `weights` has a shape and a method rows(start, count) that returns 32 bit numbers. No scale is below `least`: LEAST_BLOCK_SCALE for the
    matrices of a file, 0 for one whose scales are multiplied before they are stored.
    """

    def __init__(self, weights, bits, pool, block=0, search=None, least=0.0):
        self.weights, self.shape, self.bits, self.block, self.search, self.least = weights, weights.shape, bits, block, search, least
        self.scale_bits = 16 if block else 32
        self.pool, self.found, self.energy = pool, None, None
        self.floor_counts = {}
        if bits == 4:
            check_width(self.shape[1], block)
        elif bits != 8 or block:
            raise ValueError("8 bits go with one scale a row")

    def run_size(self):
        return max(1, min(RUN, tiles.current.get().bytes // 4) // self.shape[1])

    def runs(self, start, count):
        step = self.run_size()
        return ((a, min(step, start + count - a)) for a in range(start, start + count, step))

    def fill_runs(self, fill, runs):
        # Executor.map queues every job before yielding the first result.
        for batch in batched(runs, 128):
            for _ in self.pool.map(fill, batch):
                pass

    def find_scales(self, run):
        # The 8-bit row maximum preserves infinities and NaNs for the scale check below.
        w = finite_rows(self.weights, *run) if self.bits == 4 else self.weights.rows(*run)
        return self.scales_for(run, w)

    def scales_for(self, run, w):
        """Check and store the scales in the same precision used for the codes."""
        if self.bits == 4:
            scales = block_scales(w, self.block, self.search, self.least)
        elif self.energy is not None:
            scales = calibrated_rows(w, self.energy)
        else:
            scales = row_scales(w, self.least)
        if self.least:
            self.floor_counts[run] = floor_count(w, scales, self.bits, self.least)
        if not np.isfinite(scales).all():
            raise Unusable(f"{self.weights.name} holds values that are not finite numbers.")
        if self.block and scales.max() > LARGEST_BLOCK_SCALE:
            raise Refused(f"{self.weights.name} holds values too large for 16 bit scales. Use --bits 8.")
        return scales.astype("<f2") if self.block else scales

    def scales(self, start, count):
        if self.found is None:
            rows, width = self.shape
            result = np.empty((rows, width // (self.block or width)), "<f2" if self.block else "<f4")

            def fill(run):
                first, size = run
                result[first:first + size] = self.find_scales(run)

            self.fill_runs(fill, self.runs(0, rows))
            self.found = result
        return self.found[start : start + count].tobytes()

    def round_run(self, run):
        start, count = run
        w, scale = self.weights.rows(start, count), self.found[start : start + count].astype("<f4")
        return signed_codes(w, scale, self.bits, self.block).tobytes()

    def codes(self, start, count):
        self.scales(0, 0)
        if not count:
            return b""
        if count <= self.run_size():
            return self.round_run((start, count))
        width = self.shape[1] * self.bits // 8
        data = bytearray(count * width)

        def fill(run):
            first, size = run
            at = (first - start) * width
            memoryview(data)[at:at + size * width] = self.round_run(run)

        self.fill_runs(fill, self.runs(start, count))
        return data


class Kept(Matrix):
    """A matrix that keeps its 32-bit numbers, such as b and a when stored apart from z."""

    bits, scale_bits = 32, 0

    def __init__(self, weights):
        self.weights, self.shape = weights, weights.shape

    def codes(self, start, count):
        x = self.weights.rows(start, count)
        if not np.isfinite(x).all():
            raise Unusable(f"{self.weights.name} holds values that are not finite numbers.")
        return x.tobytes()

    def scales(self, start, count):
        return b""


KEPT = "a", "b", "shared_gate", "expert_bias"
FINE = "head_gate", "expert_router", "bigram", "trigram", "out2", "out3", "erase1", "f1", "g1"


def rounded(weights, bits, pool, search="error", scales="32", table=8, output=4, eight=frozenset(), joined_gates=False, mixture=None):
    """{name: Matrix} for {name: weights}, using the requested size of scale, and the bits of the token table and of the output matrix.
    The names in `eight` keep 8 bits.

    Two names for the same weights get the same Matrix as long as they have the same bits: a tied table is stored once.
    """
    made = {}
    for name, w in weights.items():
        role = name.rpartition(".")[2]
        # Rounding the projection can change which experts win after the correction.
        router = role == "expert_router" and mixture and mixture.shares == "corrected"
        if router or role in KEPT and not (joined_gates and role in ("a", "b")):
            yield name, Kept(w)
            continue
        small = bits == 4 and name != "back" and role not in FINE and name not in eight and (name != "embed" or table == 4) and (name != "head" or output == 4)
        key = id(w), small
        made[key] = made.get(key) or Rounded(w, 4 if small else 8, pool, weights_per_scale(scales, role) if small else 0, search if small else None, LEAST_BLOCK_SCALE)
        yield name, made[key]


class GatedRouter(Matrix):
    """Keep the routed rows as rounded. Only the float gate needs new codes."""

    bits = 8

    def __init__(self, router, gate=None):
        n, h = router.shape
        extra = -n % 4
        self.shape = n + extra + (4 if gate else 0), h
        self.router = router
        self.data = bytes(extra * h)
        self.steps = np.ones(extra, "<f4").tobytes()
        if gate:
            row = np.frombuffer(gate.codes(0, 1), "<f4").reshape(1, h)
            scale = row_scales(row)
            self.data += signed_codes(row, scale, 8, 0).tobytes() + bytes(3 * h)
            self.steps += scale.tobytes() + np.ones(3, "<f4").tobytes()

    def rows(self, read, start, count, tail):
        # Stream the routed rows as usual, even when a write straddles the gate.
        n = self.router.shape[0]
        if start + count <= n:
            return read(start, count)
        width = len(tail) // (self.shape[0] - n)
        routed = read(start, n - start) if start < n else b""
        return bytes(routed) + tail[max(start - n, 0) * width:(start + count - n) * width]

    def codes(self, start, count):
        return self.rows(self.router.codes, start, count, self.data)

    def scales(self, start, count):
        return self.rows(self.router.scales, start, count, self.steps)

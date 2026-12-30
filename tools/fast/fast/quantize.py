"""Rounds the matrices of an original model to 8 or 4 bits, a run of rows at a time.

8 bits   one scale a row: the largest value of the row / 127
4 bits   one scale for every 32 columns of a row: the largest value of the block / 7, or the smaller scale that a search finds, because
         cutting off the few largest values often costs less than coarser steps for all the others

Every step is taken in 32 bits, so the same weights give the same bytes. 8 bits give the bytes of LiteRT's own quantizer, and so do 4 bits
with its own search, which is here as "clip" for the comparison with files that were made by it. A row does not depend on its neighbours:
it is the same number for number whether a matrix is read whole, in runs, or joined with another one.
"""
import numpy as np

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


def signed_codes(w, scale, bits, block):
    x = (w.reshape(len(w), -1, block) / scale[:, :, None]).reshape(w.shape) if block else w / scale
    low, high = (-8, 7) if bits == 4 else (-127, 127)
    x = np.clip(np.rint(x, out=x), low, high, out=x).astype("i1")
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
        return scales[role]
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
        self.pool, self.found = pool, None
        self.floor_counts = {}
        if bits == 4:
            check_width(self.shape[1], block)
        elif bits != 8 or block:
            raise ValueError("8 bits go with one scale a row")

    def runs(self, start, count):
        step = max(1, RUN // self.shape[1])
        return [(a, min(step, start + count - a)) for a in range(start, start + count, step)]

    def find_scales(self, run):
        # The 8-bit row maximum preserves infinities and NaNs for the scale check below.
        w = finite_rows(self.weights, *run) if self.bits == 4 else self.weights.rows(*run)
        scales = block_scales(w, self.block, self.search, self.least) if self.bits == 4 else row_scales(w, self.least)
        if self.least:
            self.floor_counts[run] = floor_count(w, scales, self.bits, self.least)
        if not np.isfinite(scales).all():
            raise Unusable(f"{self.weights.name} holds values that are not finite numbers.")
        if self.block and scales.max() > LARGEST_BLOCK_SCALE:
            raise Refused(f"{self.weights.name} holds values too large for 16 bit scales. Use --bits 8.")
        return scales.astype("<f2") if self.block else scales

    def scales(self, start, count):
        if self.found is None:
            self.found = np.concatenate(list(self.pool.map(self.find_scales, self.runs(0, self.shape[0]))))
        return self.found[start : start + count].tobytes()

    def round_run(self, run):
        start, count = run
        w, scale = self.weights.rows(start, count), self.found[start : start + count].astype("<f4")
        return signed_codes(w, scale, self.bits, self.block).tobytes()

    def codes(self, start, count):
        self.scales(0, 0)
        return b"".join(self.pool.map(self.round_run, self.runs(start, count)))


class Kept(Matrix):
    """A matrix that keeps its 32-bit numbers. In a layer with linear attention these are `a` and `b`, one row for each head: they decide how fast a
    head forgets and how much it takes in, and are so small that nothing is gained by rounding them."""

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
FINE = "head_gate", "expert_router"



def rounded(weights, bits, pool, search="error", scales="32", table=8, output=4, eight=frozenset()):
    """{name: Matrix} for {name: weights}, using the requested size of scale, and the bits of the token table and of the output matrix.
    The names in `eight` keep 8 bits.

    Two names for the same weights get the same Matrix as long as they have the same bits: a tied table is stored once.
    """
    made = {}
    for name, w in weights.items():
        if name.rpartition(".")[2] in KEPT:
            yield name, Kept(w)
            continue
        small = bits == 4 and name != "back" and name.rpartition(".")[2] not in FINE and name not in eight and (name != "embed" or table == 4) and (name != "head" or output == 4)
        key = id(w), small
        made[key] = made.get(key) or Rounded(w, 4 if small else 8, pool, weights_per_scale(scales, name) if small else 0, search if small else None, LEAST_BLOCK_SCALE)
        yield name, made[key]

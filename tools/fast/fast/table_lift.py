"""Move a processor lookup into a half-precision decoder with one exact reciprocal."""
from math import frexp

import numpy as np

from . import embedder
from .errors import Refused
from .fields import open_graph
from .lift import LINE, Lifts
from .precision import LARGEST
from .sixteen_product import half

PREFIX = "token_lift_"
LIMIT = 14  # The reciprocal must itself be a normal half.
ROUNDINGS, SMALLEST = 2.**-10, 2.**-24  # two halves, each off by 2^-11 at most, and the step of the halves near zero


def codes(table, start, count):
    raw = np.frombuffer(table.codes(start, count), "i1")
    if table.bits == 4:
        raw = np.stack(((raw << 4) >> 4, raw >> 4), axis=1)
    return raw.reshape(count, -1, table.block or table.shape[1])


def scales(table, start, count):
    return np.frombuffer(table.scales(start, count), f"<f{table.scale_bits // 8}").reshape(count, -1)


def least_scale(table):
    """Only blocks containing a nonzero code constrain the power."""
    s = scales(table, 0, table.shape[0])
    if not np.isfinite(s).all() or (s < 0).any():
        raise Refused("The token table has a negative or nonfinite scale.")
    rows = np.flatnonzero((s < LINE).any(1))
    least = LINE
    for row in rows:
        live = (s[row] < LINE) & codes(table, int(row), 1)[0].any(1)
        if live.any():
            least = min(least, float(s[row, live].min()))
    return least


def raised(values, power):
    # Only empty blocks can exceed this bound, as checked against the codes below.
    return np.minimum(np.ldexp(values.astype("f4"), power), LARGEST).astype(values.dtype)


def exact(table, power, gain):
    """Check all codes, in strips. A GPU rounds a scale to a half before it multiplies, in every lookup.
    Where a plain lookup would keep the scale, the lifted one must give the very same halves. A row below
    that range may differ from its true vector by one rounding of the scale and one of the product.
    Fold the embedding gain only if that changes no value."""
    undo = 2.**-power
    both = gain * undo
    fold = gain != 1 and LINE <= abs(both) <= LARGEST and abs(gain) <= LARGEST and float(np.float32(both)) == both
    step = max(1, (1 << 20) // table.shape[1])
    for start in range(0, table.shape[0], step):
        n = min(step, table.shape[0] - start)
        s = scales(table, start, n).astype("f4")[..., None]
        high = np.ldexp(s, power)
        # A normal scale, with room for even the most negative code, proves the whole strip.
        # Every nonzero product stays normal, so the power changes only its exponent at rounding.
        if not fold and s.min() >= LINE and high.max() <= LARGEST / (1 << (table.bits - 1)):
            continue
        x = codes(table, start, n).astype("f4")
        if (np.max(np.abs(x), axis=2, keepdims=True) * high.astype("f8") > LARGEST).any():
            raise Refused(f"Raising the token table by 2^{power} would put a vector above 65,504 in magnitude.")
        true = x.astype("f8") * s
        plain = half(x * half(s))
        lookup = x * half(np.minimum(high, LARGEST))
        if np.abs(lookup).max() > LARGEST:
            raise Refused(f"Raising the token table by 2^{power} would exceed 65,504 after rounding the scale.")
        lookup = half(lookup)
        undone = half(lookup * undo)
        wrong = np.where(s >= LINE, undone != plain, np.abs(undone - true) > ROUNDINGS * np.abs(true) + SMALLEST)
        if wrong.any():
            row, block, col = np.unravel_index(wrong.argmax(), wrong.shape)
            raise Refused(f"In row {start + row}, block {block}, code {int(x[row, block, col])}, the raised lookup in 16 bits is further from the "
                          "true vector than two roundings.")
        if fold:
            with np.errstate(over="ignore"):
                want = half(undone * np.float32(np.float16(gain)))
                got = half(lookup * np.float32(np.float16(both)))
            fold = np.isfinite(want).all() and np.array_equal(want, got)
    return bool(fold)


def plan(container, table, head, gain):
    section = next(s for s in container.sections if s.kind == "TFLiteModel" and s.model_type == embedder.EMBEDDER)
    measured = Lifts(open_graph(container, section), measure_lookup=table.at)
    rows, least = measured.rows, measured.least
    if not rows:
        return (), None
    label = f"{rows:,} {'row' if rows == 1 else 'rows'} with nonzero codes and a scale below the GPU rewrite's 2^-14 cutoff"
    try:
        if measured.changes or least is None:
            raise Refused("The separate embedder needs a change outside its token table.")
        if table.at == head.at or embedder.equal(table, head):
            raise Refused("The token table and output matrix would share a buffer. Raising just the lookup scales would change the scores.")
        if not least or least < LINE * LINE:
            raise Refused("One normal 16-bit reciprocal can lift at most 2^14, so the smallest active scale must be at least 2^-28.")
        power = -13 - frexp(least)[1]
        fold = exact(table, power, gain)
    except Refused as why:
        raise Refused(f"The token table has {label}. {why} Omit --form {embedder.FORM} to keep the separate token lookup.") from None
    how = " together with the embedding factor" if fold else ""
    return (power, fold), f"{embedder.FORM}: the token table has {label}. Multiply its scales by 2^{power} and undo it after lookup{how}."

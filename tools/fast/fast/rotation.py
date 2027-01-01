"""How a graph turns its heads: the row of frequencies behind it, whether that row follows from one base, and tables of cosine and sine.

A graph makes cosine and sine from the position, or it looks them up in tables with a row for every position. The numbers of a table
are rounded to 32 bits, so two things are shown about it apart: that it holds the cosine and sine of the frequencies as well as
32 bits can (`agrees`), and, in the proof, that the graph is right to the last digit with exactly these numbers.
"""
import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .errors import Refused
from .graph import frequencies

LOOKUPS = {"GATHER": 0, "EMBEDDING_LOOKUP": 1}  # which input is the table
COMPARES = {"LESS", "LESS_EQUAL", "GREATER", "GREATER_EQUAL"}
OF_DRAFTS = "draft.turns"  # the table of a draft model, which turns by frequencies of its own
ROUNDED = 4e-7  # how far cosine and sine may lie from the formula: some last digits of 32 bits


class Tables(NamedTuple):
    """`cosine` and `sine`: [positions, pairs]; `sources`: the constants of the graph that hold them, twice the same for a joined one."""

    cosine: np.ndarray
    sine: np.ndarray
    sources: tuple


def factors_of(flow, positions):
    """The values of `positions` that the keys are multiplied by on their way into the cache: cosine and sine, as numbers of the Flow."""
    matrices, found = {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED"}, set()
    for x, name in flow.outputs.items():
        if name.startswith("kv_cache_k_"):
            way, sources, _ = flow.backward([x], matrices)
            behind = {s.index for m in sources for s in flow.forward(m.outputs, matrices)[0]}
            found.update(y for s in way if s.kind == "MUL" and s.index in behind for y in positions.intersection(s.inputs))
    return sorted(found)


def before_sizes(flow, values):
    """Where these values come from, if they only got another size on the way: some code adds an axis to cosine and sine in every layer."""
    found = set()
    for x in values:
        while (made := flow.maker.get(x)) and made.kind in ("RESHAPE", "EXPAND_DIMS", "SQUEEZE"):
            x = made.inputs[0]
        found.add(x)
    return sorted(found)


def in_pieces(flow, factors):
    """Whether cosine and sine come from comparisons. 16 bits can not hold a position beyond 2,048, so some graphs take it as a block and a place in
    this block, and turn by both."""
    return any(s.kind in COMPARES for s in flow.backward(factors)[0])


def candidates(row, width):
    """Bases that a row of frequencies may come from, the roundest number first."""
    half = len(row)
    for estimate in (float(row[i]) ** (-width / (2.0 * i)) for i in (half - 1, half // 2, 1)):
        yield from (round(estimate, -k) for k in range(int(math.log10(max(estimate, 1))), -1, -1))
        yield from sorted(range(math.floor(estimate) - 32, math.ceil(estimate) + 33), key=lambda n: abs(n - estimate))


def partial(row):
    """Where the last frequencies are zero, the head still pairs across its full width. Return the base and the fraction that turns."""
    return _partial(tuple(row))


@lru_cache(maxsize=64)
def _partial(row):
    # Every layer and prompt can carry a separate copy of the same frequencies.
    n = int(np.count_nonzero(row))
    if 1 < n < len(row) and n % 4 == 0 and not any(row[n:]) and min(row[:n]) > 0:
        for base in candidates(row[:n], 2 * len(row)):
            if base > 1 and np.array_equal(frequencies(base, 2 * len(row))[:n], row[:n]):
                return float(base), n / len(row)
        # A composite can use its own 32-bit max_timescale to make the row.
        # A large round base may lose digits before exponentiation.
        for base in candidates(row[:n], 2 * len(row)):
            if 1 < base <= np.finfo("f4").max:
                rounded = float(np.float32(base))
                if np.array_equal(frequencies(rounded, 2 * len(row))[:n], row[:n]):
                    return rounded, n / len(row)
    return None


def base_of(row, width):
    """The base of a row of rotary frequencies, and whether the row follows from it to the last bit.

    Where it does not, the base is the one that fits all of the row best if that fits as well as 32 bits can, and else, as for a model
    with a stretched context, the one that its highest frequencies speak of."""
    if min(row) <= 0:
        if found := partial(row):
            return found[0], False
        raise Refused("The frequencies of the rotation have zeros or negative numbers that this tool does not know.")
    for base in candidates(row, width):
        if base > 1 and np.array_equal(frequencies(base, width), row):
            return float(base), True
    x = 2.0 * np.arange(1, len(row)) / width
    best = math.exp(-(x @ np.log(np.asarray(row[1:], np.float64))) / (x @ x))
    best = round(best) if best > 1000 else best
    if np.allclose(frequencies(best, width), row, rtol=1e-6, atol=0):
        return float(best), False
    first = float(row[1]) ** (-width / 2.0)
    return float(round(first, -max(int(math.log10(first)) - 3, 0))), False


def waves(row, rows, gain=1.0, rounded=False):
    """Cosine and sine of position * frequency for the positions 0 to rows - 1. `rounded` takes the product in 32 bits."""
    angle = np.outer(np.arange(rows), np.asarray(row, np.float32).astype(np.float64))
    if rounded:
        angle = angle.astype(np.float32).astype(np.float64)
    return np.cos(angle) * gain, np.sin(angle) * gain


def agrees(tables, row, gain):
    """Whether tables of cosine and sine come from these frequencies, with the angle in 64 or in 32 bits."""
    for rounded in (False, True):
        if all(np.abs(a - b).max() <= ROUNDED * gain for a, b in zip(tables, waves(row, len(tables[0]), gain, rounded))):
            return True
    return False


def both_of(table):
    """Cosine and sine from one table: a row holds both one after the other, or cosine, sine, minus sine, 1, 0, 0, 0, as the graph writer
    makes it for heads that are turned as one joined row."""
    if table.shape[1] % 3 == 1 and np.all(table[:, -4:] == [1, 0, 0, 0]):
        cosine, sine, minus = np.split(table[:, :-4], 3, axis=1)
        if np.array_equal(minus, -sine):
            return [np.tile(cosine, 2), np.tile(sine, 2)]  # the same for both halves of a head
    return np.split(table, 2, axis=1)


def angles(flow, values):
    """What the graph takes the cosine and the sine of on the way to `values`; empty where it does not compute them."""
    return {x for s in flow.backward(values)[0] if s.kind in ("COS", "SIN") for x in s.inputs}


def prefix(flow, cut, join, pairs, kind):
    """The number of columns kept from one wave. Check every row of the constant, including the last token of a prompt."""
    x, start, size = cut.inputs
    first, tail = join.inputs
    shape = flow.tensors[x].shape
    if first != cut.outputs[0] or join.operator.option(0) not in (-1, len(shape) - 1) or not {start, size, tail} <= flow.fixed:
        raise Refused("The graph does not put a constant after the first columns of the rotation.")
    part = flow.tensors[first].shape
    sizes = flow.values(size)
    if (not part or shape != (*part[:-1], pairs) or not 0 < part[-1] < pairs
            or not np.array_equal(flow.values(start), np.zeros(len(shape)))
            or sizes.shape != (len(shape),) or not np.array_equal(np.where(sizes == -1, shape, sizes), part)):
        raise Refused("The graph does not keep the first columns of the rotation at every position.")
    if flow.tensors[tail].shape != (*shape[:-1], pairs - part[-1]) or not np.all(flow.values(tail) == (1 if kind == "COS" else 0)):
        raise Refused("The graph does not fill the remaining columns with ones for cosine and zeros for sine.")
    return part[-1]


def kept_columns(flow, steps, pairs):
    """Replacing both tails by 1 and 0 leaves the pairs in place, at angle zero."""
    waves = {s.outputs[0]: s.kind for s in steps if s.kind in ("COS", "SIN")}
    cut_waves, widths = set(), set()
    for join in steps:
        if join.kind != "CONCATENATION" or len(join.inputs) != 2 or not flow.fixed.intersection(join.inputs):
            continue
        for cut in map(flow.maker.get, join.inputs):
            if cut and cut.kind == "SLICE" and cut.inputs[0] in waves:
                x = cut.inputs[0]
                cut_waves.add(x)
                widths.add(prefix(flow, cut, join, pairs, waves[x]))
    if not widths:
        return pairs
    if cut_waves != waves.keys() or len(widths) != 1 or set(waves.values()) != {"COS", "SIN"}:
        raise Refused("The graph does not keep the same columns of cosine and sine for the rotation of the heads.")
    return widths.pop()


def computed_row(flow, factors, head_dim):
    """Frequencies that actually turn the pairs, including zeros for columns replaced after COS and SIN."""
    steps = flow.backward(factors)[0]
    inputs = {x for s in steps if s.kind in ("COS", "SIN") for x in s.inputs}
    fixed = [x for x in flow.backward(inputs)[2] if x in flow.fixed and flow.tensors[x].type == "FLOAT32" and 1 < flow.size(x) <= head_dim // 2]
    rows = {tuple(flow.values(x).reshape(-1).tolist()) for x in fixed if flow.values(x).any()}  # a row of zeros turns nothing
    if len(rows) != 1:
        raise Refused("The rotation of the heads does not come from one row of frequencies, which is the only kind this tool knows.")
    row = rows.pop()
    n = kept_columns(flow, steps, len(row))
    return row[:n] + (0.0,) * (len(row) - n)


def looked_up(flow, values):
    """The Tables in which the graph looks up `values`; None where it computes them."""
    found = {}
    for s in flow.backward(values)[0]:
        table = s.inputs[LOOKUPS[s.kind]] if s.kind in LOOKUPS else None
        if table in flow.fixed and flow.tensors[table].type == "FLOAT32" and len(flow.tensors[table].shape) == 2 and flow.tensors[table].name != OF_DRAFTS:
            found.setdefault(flow.tensors[table].place[0], table)  # each body of a composite names the table anew
    if not found:
        return None
    sources, tables = list(found.values()), [flow.values(x).astype(np.float64) for x in found.values()]
    if len(tables) == 1 and tables[0].shape[1] % 2 == 0:
        sources, tables = sources * 2, both_of(tables[0])
    if len(tables) != 2 or tables[0].shape != tables[1].shape or len(tables[0]) < 2:
        raise Refused("The graph looks up the rotation of the heads in tables of a kind that this tool does not know.")
    if not np.any(tables[0][0]):  # at position 0 the sine is 0
        sources, tables = sources[::-1], tables[::-1]
    return Tables(*tables, tuple(sources))


def given(flow, factors):
    """Whether cosine and sine come from operators in front of the layers that are taken as they are (front.py): from more than the position, or from a
    table of angles, which is how a graph writes down where the pieces of a picture at a fixed place stand."""
    values = flow.backward(factors)[2]
    ahead = {s.kind for s in flow.backward(angles(flow, factors))[0]}
    return bool({flow.inputs.get(n) for n in ("tokens", "embeddings")} & values) or bool(ahead & LOOKUPS.keys())


def of_its_own(tables):
    """Whether tables hold the cosine and sine of angles that are no position times a frequency: these would grow by the same angle from each row
    to the next. A picture at a fixed place has such angles, with a time, a row and a column for each of its pieces."""
    cosine, sine = tables.cosine, tables.sine
    angles = np.abs(cosine * cosine + sine * sine - 1).max() < 2e-6 and np.all(cosine[0] == 1) and np.all(sine[0] == 0)
    return bool(angles and np.abs(cosine[:-1] * cosine[1] - sine[:-1] * sine[1] - cosine[1:]).max() > 0.02)


def to_the_last_digit(tables, row, gain):
    """(frequencies, whether the angles were taken in 64 bits). A frequency that is computed back from a table can lie one last digit beside
    the right one: of it and its two neighbours the one is right whose cosine and sine are the numbers of the table in the most rows."""
    found = {}
    for exact in (True, False):
        near = [row + k * np.spacing(row) for k in (0, -1, 1)]
        same = np.array([sum((a.astype("f4") == b.astype("f4")).sum(0) for a, b in zip(tables, waves(x, len(tables[0]), gain, not exact))) for x in near])
        found[exact] = same.max(0).sum(), np.choose(same.argmax(0), near)
    exact = bool(found[True][0] >= found[False][0])
    return found[exact][1], exact


def pairs_of(tables, width):
    """Cosine and sine for the pairs of the first `width` numbers of a head: [positions, width / 2] each. A row can hold them twice, once for
    each half of a head, and the two have to be the same then: only the first one is compared with the frequencies."""
    half = width // 2
    for t in (tables.cosine, tables.sine):
        if t.shape[1] > half and not np.array_equal(t[:, :half], t[:, half:width]):
            raise Refused("The graph turns the two halves of a head by different numbers: a table of cosine and sine holds other ones for the second half.")
    return tables.cosine[:, :half], tables.sine[:, :half]


def read_tables(tables, width):
    """(frequencies, gain, whether the angles were taken in 64 bits) of tables of cosine and sine for the first `width` numbers of a head."""
    cosine, sine = pairs_of(tables, width)
    gain = float(cosine[0, 0])
    if not gain > 0:
        raise Refused("The graph has a table for the rotation of the heads that does not begin at position 0.")
    if gain != 1:
        gain = float(np.sqrt(np.mean(cosine * cosine + sine * sine)))  # a single number tells it to 32 bits only
    row, step = np.arctan2(sine[1], cosine[1]), 1
    while step * 8 < len(cosine):  # a later row gives more digits, and the row before says how many whole turns lie behind it
        step *= 8
        phase = np.arctan2(sine[step], cosine[step])
        row = (phase + 2 * np.pi * np.round((row * step - phase) / (2 * np.pi))) / step
    if row.min() > 0:
        for base in candidates(row, width):
            if base > 1 and np.allclose(frequencies(base, width), row, rtol=1e-3, atol=1e-7) and agrees((cosine, sine), frequencies(base, width), gain):
                return tuple(frequencies(base, width).tolist()), gain, to_the_last_digit((cosine, sine), frequencies(base, width), gain)[1]
    row, exact = to_the_last_digit((cosine, sine), row.astype(np.float32), gain)
    if not agrees((cosine, sine), row, gain):
        raise Refused("The graph has a table for the rotation of the heads that is not made of cosine and sine.")
    return tuple(row.tolist()), gain, exact


def in_config(layers, head_dim):
    """How these layers turn their heads, in the fields of Config: by theta, by a row of frequencies of their own, or some by each. Of two kinds
    that both follow from a base, the one that turns more of a head goes by theta: a GPU has one operator for whole heads."""
    kinds = {}
    for x in layers:
        kinds.setdefault((x.frequencies, x.rope_gain), []).append(x.layer)
    out, own, turned = {}, [], 0
    for (row, gain), who in sorted(kinds.items(), key=lambda kind: -len(kind[0][0])):
        theta, exact = base_of(np.array(row, "<f4"), 2 * len(row))
        if exact and gain == 1.0 and "theta" not in out:
            out["theta"], turned = theta, 2 * len(row)
        else:
            own.append((row, gain, who, theta))
    if len(own) > 1:
        many = "more than two rows of frequencies" if len(kinds) > 2 else "two rows of frequencies, and neither follows from a base to the last digit"
        raise Refused(f"The layers turn their heads by {many}, which this tool does not write.")
    if own:
        row, gain, who, theta = own[0]
        out = {"theta": theta, **out, "frequencies": row, "rope_gain": gain}
        turned = turned or 2 * len(row)
        if len(kinds) > 1:
            out["frequency_layers"] = tuple(who)
    return out if turned == head_dim else {**out, "turned": turned}


def waves_of_slots(c, front):
    """Cosine and sine for every slot of the cache, [C, n / 2]: a GPU takes the last row, without a word, for a position behind the end of
    a table. A cache length that is a prime only holds the place of the length that a user asks for. The runtime then puts that one
    into every shape where the prime stands, but leaves the bytes of a constant as they are; so there is one row more, and another
    number of rows than the cache has."""
    if c.given_rotation:
        return front.table
    angle = np.outer(np.arange(c.cache + c.cache % 2), np.float32(c.frequencies).astype("f8"))
    if not c.exact_angles:
        angle = angle.astype("f4").astype("f8")  # rounded as the runtime rounds it
    return np.cos(angle) * c.rope_gain, np.sin(angle) * c.rope_gain

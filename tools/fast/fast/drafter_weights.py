"""The weights of a draft model as the new file holds them: rounded, and in the coordinates of the language model.

A draft model reads the hidden state of the language model and uses its output matrix where it has none. Where that state is spread, h' = h R (spread.py), the
state of the draft model is spread by the same R:

    draft.embed              Spark's own input table is spread like the language model's table, which the other block drafts share
    draft.fc                 reads the results of some layers of the language model side by side, each of them spread. It makes a row in the draft model's own coordinates
    draft.lifts              multiplies the taps by the factors taken out of draft.fc
    draft.mask               the vector of the rows that hold no token yet, where it is another one than in the language model's table
    draft.kv                 the keys and values of all its layers for a token of the text, out of that row: first the keys of all layers, then the values
    q, k, v, head_gate,      W' = W diag(gain / mean) R, as in the language model itself. The norms in front keep one number, the mean.
    gate, up                 Spark's head_gate keeps its small matrix in float.
    o, down                  W' = R^T W
    draft.back               The output matrix holds the gain of the language model's last norm, or none where it is the token table too. So the last norm of the draft model is followed by
                             B = R^T diag(own gain / that gain) R, written as mean (1 + B'), because the mean alone would take most of the 8 bits
    draft.w1, draft.w2       are multiplied with each other alone. Both are spread, which changes nothing in their product, and the rounding loses less

A draft that is wrong costs time and changes no word of a reply, so 4 bits by the numbers alone are enough here. What stands in the way of all drafts has 8 bits.
"""
from copy import copy
from dataclasses import replace

import numpy as np

from . import spread
from .dflash2_settings import KERNELS
from .errors import Refused
from .quantize import LEAST_BLOCK_SCALE, RUN, Kept, Rounded
from .read_hf import Vector
from .record import Matrix

HALF = 16  # draft.fc holds 1/16 of its numbers: its sums can come close to 65,504, where 16 bits end. The norm behind it takes the factor out
DIGIT = 512  # the graphs hand a token on as two numbers, token // 512 and token % 512, which 16 bits hold exactly
SMALL = 32  # and a table of 8 bits holds each of these as two again
NORM_READERS = ("q", "k", "v", "gate", "up", *KERNELS)
APART = 8  # largest ratio of layer weights that can share a scale


class Numbers(Matrix):
    """One row of 32-bit numbers."""

    bits, scale_bits = 32, 0

    def __init__(self, x):
        self.x = np.asarray(x, "<f4").reshape(1, -1)
        self.shape = self.x.shape

    def codes(self, start, count):
        return self.x[start : start + count].tobytes()

    def scales(self, start, count):
        return b""


class Whole(Matrix):
    """Whole numbers from 0 to 127 in 8 bits, with the scale 1: a table gives them out as they are."""

    bits = 8

    def __init__(self, x):
        self.x, self.shape = x.astype("i1"), x.shape

    def codes(self, start, count):
        return self.x[start : start + count].tobytes()

    def scales(self, start, count):
        return np.ones(min(count, self.shape[0] - start), "<f4").tobytes()


class Taps(spread.Part):
    """draft.fc: each row stands for some results of the language model side by side."""

    def __init__(self, weight, groups, width, turned, lifts=None):
        super().__init__(weight, groups)
        self.width, self.turned, self.lifts = width, turned, lifts

    def rows(self, start, count):
        x = self.weight.rows(start, count) / np.float32(HALF)
        x = x if self.lifts is None else x / self.lifts
        return spread.spread(x.reshape(-1, self.width), self.groups).reshape(x.shape) if self.turned else x


class Below:
    """Matrices one below the other, each with a gain on its columns."""

    def __init__(self, parts, gain):
        self.parts, self.gain, self.name, self.path = parts, gain, parts[0].name, parts[0].path
        self.shape = sum(w.shape[0] for w in parts), parts[0].shape[1]

    def rows(self, start, count):
        found, at = [], 0
        for w in self.parts:
            a, b = max(start, at), min(start + count, at + w.shape[0])
            if a < b:
                found.append(w.rows(a - at, b - a) * self.gain)
            at += w.shape[0]
        return np.concatenate(found) if found else np.empty((0, self.shape[1]), "f4")


class Listed:
    """Some rows of a matrix. They lie far apart, so the matrix is read once."""

    def __init__(self, weight, rows):
        self.numbers, self.name, self.path = weight.rows(0, weight.shape[0])[rows], weight.name, weight.path
        self.shape = self.numbers.shape

    def rows(self, start, count):
        return self.numbers[start : start + count]


def with_lifts(checkpoint, turned):
    """Balance the columns of draft.fc before rounding each row to one scale.
    A spread mixes the columns of a layer, so they must share one factor."""
    d = checkpoint.drafter
    weight, width = checkpoint("fc"), d.config.hidden
    rows, step = weight.shape[0], max(1, RUN // weight.shape[1])
    squares = sum(np.square(weight.rows(at, min(step, rows - at)), dtype="f8").sum(0) for at in range(0, rows, step))
    size = np.sqrt(squares / rows).reshape(-1, width)
    layers = np.sqrt(np.square(size).mean(1))
    active = layers[layers > 0]
    if not np.isfinite(layers).all():
        raise Refused("The tap projection needs finite weights.")
    if not active.size or active.max() <= APART * active.min():
        return d
    size = np.broadcast_to(layers[:, None], size.shape) if turned else np.maximum(size, layers[:, None] / 64)
    half = np.finfo("f2")
    lifts = np.clip(8 * size, float(half.tiny), float(half.max))
    lifts[layers == 0] = 1
    return replace(d, lifts=lifts.astype("f4").ravel())


def by_mean(checkpoint, name):
    """(the gain of a norm divided by the mean of its sizes, that mean)"""
    x = checkpoint.row(name)
    mean = np.float32(np.abs(x).mean())
    if not mean > 0:
        raise Refused(f"The gain {name} of the draft model holds zeros alone, so nothing of the model is behind it.")
    return x / mean, mean


def matrices(checkpoint, pool, groups=1, turned=False, last_gain=None):
    """{name in the graph: Matrix}. `turned`: the hidden state of the language model is spread in its file, over `groups` groups of channels. `last_gain`: the gain of its last norm, divided
    by its mean, where the output matrix holds it."""
    d = checkpoint.drafter
    if d.kind == "eagle3":
        from .eagle_weights import rounded
        return rounded(checkpoint, pool, groups, turned)
    c, found = d.config, {}
    few = lambda w, least=LEAST_BLOCK_SCALE: Rounded(w, 4, pool, 0 if turned or w.shape[1] % 32 else 32, "error", least)  # 0 = one scale for a row
    fine = lambda w: Rounded(w, 8, pool, least=LEAST_BLOCK_SCALE)
    reads = lambda name, gain, about=groups: spread.Reads(checkpoint(name), about, gain, turned)
    writes = lambda name: spread.Writes(checkpoint(name), groups) if turned else checkpoint(name)
    fc = checkpoint("fc")
    if d.spark:
        found["draft.embed"] = few(reads("embed", None))
        gains = []
        for i in range(len(d.taps)):
            name = f"fc_norm.{i}"
            if turned:
                # RMS is rotation invariant. Move only the channel gains
                # across the rotation into this tap's columns of fc.
                gain, mean = by_mean(checkpoint, name)
                gains.append(gain)
                found["draft." + name] = Numbers(np.full(c.hidden, mean))
            else:
                found["draft." + name] = Vector(checkpoint(name))
        if turned:
            fc = spread.Reads(fc, groups, np.concatenate(gains), turned=False)
    found["draft.fc"] = fine(Taps(fc, groups, c.hidden, turned, d.lifts))
    if d.lifts is not None:
        found["draft.lifts"] = Numbers(d.lifts)
    gain, mean = by_mean(checkpoint, "context_norm")
    found["draft.context_norm"] = Numbers(np.full(c.hidden, mean))
    found["draft.kv"] = fine(Below([checkpoint(f"{i}.{role}") for role in "kv" for i in range(c.layers)], gain))
    if d.own_mask:  # in the units of the table in the file, whose rows go through the same factor
        row = checkpoint.table().rows(d.mask, 1)
        found["draft.mask"] = Numbers((spread.spread(row, groups) if turned else row) / np.float32(d.table_scale))
    if c.qkv_bias:
        found["draft.kv_bias"] = Numbers(np.concatenate([checkpoint.row(f"{i}.{role}_bias") for role in "kv" for i in range(c.layers)]))
    if not d.spark:
        found["draft.kn"] = Numbers(np.concatenate([np.tile(checkpoint.row(f"{i}.kn"), c.kv_heads) for i in range(c.layers)]))
    if d.kind == "dflash2":
        found.update(second(checkpoint, pool, groups, turned, last_gain))
        return scaled(d, found) if d.state != 1 or d.norms != 1 else found
    for i in range(c.layers):
        for norm, roles in (("in_norm", ("q", "k", "v")), ("post_norm", ("gate", "up"))):
            gain, mean = by_mean(checkpoint, f"{i}.{norm}")
            found[f"d{i}.{norm}"] = Numbers(np.full(c.hidden, mean))
            found |= {f"d{i}.{role}": few(reads(f"{i}.{role}", gain)) for role in roles}
            if d.spark and norm == "in_norm":
                found[f"d{i}.head_gate"] = Kept(reads(f"{i}.head_gate", gain))
        found |= {f"d{i}.{role}": few(writes(f"{i}.{role}"), 0) for role in ("o", "down")}
        if not d.spark:
            found |= {f"d{i}.{role}": Numbers(checkpoint.row(f"{i}.{role}")) for role in ("qn", "kn")}
        if c.sinks:
            found[f"d{i}.sinks"] = Numbers(checkpoint.row(f"{i}.sinks"))
        if c.qkv_bias:
            for role in "qkvo":
                bias = checkpoint.row(f"{i}.{role}_bias")
                found[f"d{i}.{role}_bias"] = Numbers(spread.spread(bias, groups) if turned and role == "o" else bias)
    if d.rank:
        found |= {f"draft.{name}": few(reads(name, None, 1)) for name in ("w1", "w2")}
    if d.own_head:
        gain, mean = by_mean(checkpoint, "last_norm")
        found["draft.head"], found["draft.last_norm"] = few(reads("head", gain)), Numbers(np.full(c.hidden, mean))
        if d.short:
            ids = checkpoint.tokens()
            found["draft.names"] = token_names(ids)
            if d.rank:  # behind the first draft the draft in front stands in the short list
                found["draft.w1s"] = few(spread.Reads(Listed(checkpoint("w1"), ids), 1, None, turned))
    elif not d.back:
        found["draft.last_norm"] = Vector(checkpoint("last_norm"))
    else:
        share = checkpoint.row("last_norm") / (1 if last_gain is None else last_gain)
        mean = np.float32(share.mean())
        if not (np.isfinite(share).all() and mean > 0):
            raise Refused("The last norm of the language model lets some channels through as zeros, and the draft model needs them.")
        found["draft.last_norm"] = Numbers(np.full(c.hidden, mean))
        found["draft.back"] = fine(spread.Back(share / mean - 1, groups, checkpoint("last_norm")))
    return scaled(d, found) if d.state != 1 else found


def token_names(ids):
    digits = np.stack([ids // DIGIT, ids % DIGIT], 1)
    return Whole(np.concatenate([digits // SMALL, digits % SMALL], 1))


def multipliers(d):
    """Only the projections added to a residual carry the state divisor."""
    if d.kind == "look_ahead":
        return {"look." + role: 1 / d.state for role in ("o", "down")}
    if d.kind == "eagle3":
        return {"draft.fc": 1 / d.state, "d0.o": d.inner / d.state, "d0.down": d.inner / d.state}
    roles = dict(o=d.inner / d.state, down=d.inner / d.state)
    if d.config.qkv_bias:
        roles["o_bias"] = 1 / d.state
    if d.kind == "dflash2":
        roles.update(in_norm=1 / d.norms, post_norm=1 / d.norms)
        roles.update(dict.fromkeys(NORM_READERS, d.norms))
    return {f"d{i}.{name}": factor for i in range(d.config.layers) for name, factor in roles.items()}


def active_scales(m):
    """Scales of rows or blocks with at least one nonzero code."""
    step = max(1, RUN // m.shape[1])
    for start in range(0, m.shape[0], step):
        count = min(step, m.shape[0] - start)
        scales = np.frombuffer(m.scales(start, count), f"<f{m.scale_bits // 8}")
        codes = np.frombuffer(m.codes(start, count), "u1").reshape(len(scales), -1)
        yield scales[codes.any(1)].astype("f4")


class Scaled(Matrix):
    """Round against the final scale, expressed in the original weight units."""

    def __init__(self, matrix, factor):
        if isinstance(matrix, Scaled):
            factor *= matrix.factor
            matrix = matrix.original
        if factor < 0:
            raise Refused("The draft scale factor must be nonnegative.")
        self.original, self.factor = matrix, factor
        self.shape, self.bits, self.block, self.scale_bits = matrix.shape, matrix.bits, matrix.block, matrix.scale_bits
        self.rounded = matrix
        if factor and isinstance(matrix, Rounded):
            matrix.scales(0, 0)
            least = float(LEAST_BLOCK_SCALE) / factor
            if matrix.found.min() < least:
                # Reuse the search and let round_run read the original weights with the new steps.
                self.rounded = copy(matrix)
                self.rounded.least = least
                self.rounded.found = np.maximum(matrix.found, least)

    def codes(self, start, count):
        if not self.factor:
            return bytes(count * self.shape[1] * self.bits // 8)
        return self.rounded.codes(start, count)

    def scales(self, start, count):
        dtype = f"<f{self.scale_bits // 8}"
        values = np.frombuffer(self.rounded.scales(start, count), dtype).astype("f4") * self.factor
        if np.any(values > np.finfo("f2").max):
            raise Refused("The draft factors would overflow a scale.")
        if not self.factor:
            values.fill(LEAST_BLOCK_SCALE)
        return values.astype(dtype).tobytes()


def scaled(d, matrices):
    found = matrices.copy()
    for name, factor in multipliers(d).items():
        m = matrices[name]
        if m.scale_bits:
            found[name] = Scaled(m, factor)
        elif factor != 1:
            found[name] = Numbers(np.frombuffer(m.codes(0, 1), "<f4") * factor)
    return found


class Rotation:
    """One of the two matrices where the models meet."""

    def __init__(self, numbers, like):
        self.numbers, self.shape, self.path, self.name = numbers, numbers.shape, like.path, "the turn between the two models"

    def rows(self, start, count):
        return self.numbers[start : start + count]


def second(checkpoint, pool, groups, turned, last_gain):
    """The convolutions see the gains of the norms. The choice sees the last gain too."""
    d, found = checkpoint.drafter, {}
    fine = lambda w: Rounded(w, 8, pool, least=LEAST_BLOCK_SCALE)
    for i in range(d.config.layers):
        prefix = f"{i}."
        for role in ("q", "k", "v", "o", "gate", "up", "down"):
            weight = checkpoint(prefix + role)
            found["d" + prefix + role] = Rounded(weight, 4, pool, 32 if weight.shape[1] % 32 == 0 else 16, "error")
        for role in ("in_norm", "post_norm", "qn", "kn"):
            found["d" + prefix + role] = Vector(checkpoint(prefix + role))
        for role in KERNELS:
            found["d" + prefix + role] = Rounded(checkpoint(prefix + role), 8, pool)
    found["draft.last_norm"] = Vector(checkpoint("last_norm"))
    for role in ("state", "pred", "succ"):
        found["draft." + role] = fine(checkpoint(role))
    if d.short:
        ids = checkpoint.tokens()
        found["draft.listed"] = fine(Listed(checkpoint("pred"), ids))
        found["draft.names"] = token_names(ids)
    if d.own_head:
        found["draft.head"] = Rounded(checkpoint("head"), 4, pool, 32 if d.config.hidden % 32 == 0 else 16, "error", LEAST_BLOCK_SCALE)
    if turned:
        like = checkpoint("last_norm")
        rotation = spread.spread(np.eye(d.config.hidden, dtype="f4"), groups)
        found["draft.unturn"] = fine(Rotation(rotation, like))
        if not d.own_head:
            # The shared head reads turned rows and may already multiply by the language model's last gain.
            turn = rotation.T if last_gain is None else rotation.T / last_gain
            found["draft.turn"] = fine(Rotation(turn, like))
    return found

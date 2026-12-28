"""The same model in other coordinates: one fixed rotation spreads every number of the hidden state over all of them.

In many models a few numbers of the hidden state are many times larger than the others, always the same ones. The weights that they meet
decide the scale of a whole row, so a row with one scale loses the fine steps for the rest. Behind the rotation hardly any number stands out.

    h' = h R, with R orthonormal                     the hidden state of the new model
    a norm                                           takes the mean square, which R leaves as it is; its gain becomes one number, the mean of its sizes
    q, k, v, gate, up and the output matrix          read a normed state:   W' = W diag(gain / mean) R
    a convolution, a linear attention, gates of heads  read it too, with every matrix behind the first norm
    o and down                                       write into the state:  W' = R^T W
    the token table                                  begins it:             W' = W R

Before the rounding the scores stay what they are, and the graph gets no operator more, with one exception. Where one matrix is both the token table and the
output matrix, the gain of the last norm stands between the two. There the graph multiplies once more in front of the output matrix:
n + B n, with the small matrix B = R^T diag(gain / mean - 1) R, named `back`.

R is an orthonormal cosine transform behind a row of fixed signs. Where the norms run over groups of channels (K2 Horizon), every group is turned by itself.
It does not fit a model with a norm behind the attention or the feed-forward part, because no matrix stands behind that gain, nor one that takes a mean away.
"""
import hashlib
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from threading import Lock

import numpy as np

from .errors import Refused
from .record import Matrix

KIND = "cosines 1"  # goes into the header of a file: a reader that knows no other must refuse another
FRONT = dict.fromkeys(("q", "k", "v", "head_gate", "channel_gate", "abc", "channels", "z", "a", "b"), "in_norm") | {"gate": "post_norm", "up": "post_norm"}  # what reads which norm
BEHIND = "o", "down"
COLUMNS = 4096  # so many columns of a matrix that writes into the state are turned at once


@lru_cache(maxsize=4)
def _wave(width, groups):
    """(signs of all channels, the factors of the cosine transform of one group)"""
    bits = np.unpackbits(np.frombuffer(hashlib.shake_256(KIND.encode()).digest(width // 8 + 1), "u1"))[:width]
    n = width // groups
    angles = np.pi * np.arange(n // 2 + 1) / (2 * n)
    factors = np.sqrt(2 / n) * (np.cos(angles) - 1j * np.sin(angles))
    factors[0] = np.sqrt(1 / n)
    return (1 - 2 * bits.astype("f4")), factors.astype("c8")


def spread(x, groups=1):
    """x R for the rows of x, in 32-bit numbers. The cosine transform of a group goes through one Fourier transform of its length."""
    signs, factors = _wave(x.shape[-1], groups)
    n = x.shape[-1] // groups
    y = (np.asarray(x, "f4") * signs).reshape(-1, n)
    turned = np.fft.rfft(np.concatenate([y[:, ::2], y[:, 1::2][:, ::-1]], 1), axis=1) * factors
    out = np.empty_like(y)
    out[:, : n // 2 + 1] = turned.real
    out[:, n // 2 + 1 :] = -turned.imag[:, 1 : (n + 1) // 2][:, ::-1]
    return out.reshape(x.shape)


def spread_sums(h, groups=1):
    """R^T H R for the sums of x x^T: what they are for the inputs x R."""
    return spread(spread(h, groups).T, groups)


class Row(Matrix):
    """What a gain is behind the rotation: the same number for every channel."""

    bits, scale_bits = 32, 0

    def __init__(self, width, number):
        self.shape, self.number = (1, width), np.float32(number)

    def codes(self, start, count):
        return np.full((count, self.shape[1]), self.number, "<f4").tobytes()

    def scales(self, start, count):
        return b""


class Part:
    """Weights of the original in the new coordinates. They are computed when they are asked for."""

    def __init__(self, weight, groups):
        self.weight, self.groups, self.shape, self.name, self.path = weight, groups, weight.shape, weight.name, weight.path

    def pass_over(self):
        self.weight.pass_over()


class Reads(Part):
    """Rows that read the state, or that begin it: `gain` is None there. With turned=False only the gain is in them."""

    def __init__(self, weight, groups, gain=None, turned=True):
        super().__init__(weight, groups)
        self.gain, self.turned = gain, turned

    def rows(self, start, count):
        x = self.weight.rows(start, count)
        x = x if self.gain is None else x * self.gain
        return spread(x, self.groups) if self.turned else x


class Writes(Part):
    """Rows of a matrix that writes into the state: each of them mixes all rows of the original, so a whole matrix is made when the first are
    asked for. The last two made are kept, because their rows are asked for one after the other."""

    lock, kept = Lock(), OrderedDict()

    @classmethod
    @contextmanager
    def in_use(cls):
        """Nothing that was made in here stays."""
        try:
            yield
        finally:
            with cls.lock:
                cls.kept.clear()

    def rows(self, start, count):
        with self.lock:
            made = self.kept.get(id(self))
            if made is None or made[0] is not self:
                made = self.kept[id(self)] = self, self.whole()
            self.kept.move_to_end(id(self))
            while len(self.kept) > 2:
                self.kept.popitem(last=False)
        return made[1][start : start + count].copy()

    def whole(self):
        x = self.weight.rows(0, self.shape[0])
        out = np.empty(x.shape, "f4")
        for a in range(0, self.shape[1], COLUMNS):
            out[:, a : a + COLUMNS] = spread(x[:, a : a + COLUMNS].T, self.groups).T
        return out


class Back(Part):
    """R^T diag(gain) R, a matrix that the original does not have."""

    def __init__(self, gain, groups, like):
        self.numbers = spread_sums(np.diag(np.asarray(gain, "f4")), groups)
        self.shape, self.name, self.path = self.numbers.shape, "the gain of the last norm", like.path

    def rows(self, start, count):
        return self.numbers[start : start + count]


def fits(config):
    """A sentence that says why this form is not for a model, or None."""
    if config.norms_behind or config.extra_norms:
        return "it has a norm behind its attention and its feed-forward part, whose gain has no matrix behind it that could take it up"
    if config.centered_norms:
        return "its norms take the mean of the hidden state away, which a rotation does not keep"
    if config.norms_between or config.vectors_between or config.expert_layers or config.mamba_heads or config.side_by_side:
        return "something in it reads or writes the hidden state that this tool can not turn yet"


def gains(original):
    """{norm of the hidden state: (its gain divided by the mean, the mean)}"""
    found = {}
    for name, row in original.vectors.items():
        if name == "norm" or name.endswith((".in_norm", ".post_norm")):
            x = np.frombuffer(row.codes(0, 1), "<f4")
            mean = np.float32(np.abs(x).mean())
            if not mean > 0:
                raise Refused(f"The gain {name} holds zeros alone, so nothing of the model is behind it.")
            found[name] = x / mean, mean
    return found


def turned(original):
    """(the Original in the new coordinates, the same Original with its gains in the matrices and nothing turned: what is to read the text)"""
    c = original.config
    if why := fits(c):
        raise Refused(f"--spread is not for this model: {why}.")
    found, groups = gains(original), c.norm_groups
    weights, plain, tied = {}, {}, original.weights["head"] is original.weights["embed"]
    for name, w in original.weights.items():
        layer, _, role = name.rpartition(".")
        if role in BEHIND:
            weights[name], plain[name] = Writes(w, groups), w
        elif name == "embed":
            weights[name], plain[name] = Reads(w, groups), w
        elif name == "head":
            gain = None if tied else found["norm"][0]
            weights[name], plain[name] = (weights["embed"], w) if tied else (Reads(w, groups, gain), Reads(w, groups, gain, turned=False))
        else:
            gain = found[f"{layer}.{'in_norm' if c.side_by_side else FRONT[role]}"][0]
            weights[name], plain[name] = Reads(w, groups, gain), Reads(w, groups, gain, turned=False)
    if tied:
        weights["back"] = Back(found["norm"][0] - 1, groups, w)
    rows = {name: Row(c.hidden, mean) for name, (_, mean) in found.items()}
    left = rows | ({"norm": original.vectors["norm"]} if tied else {})  # a table that is also the output matrix can not take the last gain up
    return replace(original, config=replace(c, back=tied), weights=weights, vectors={**original.vectors, **rows}), replace(original, weights=plain, vectors={**original.vectors, **left})

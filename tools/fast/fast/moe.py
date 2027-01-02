"""The mixture of experts, with either the stored numbers or low-rank stand-ins."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .errors import Refused
from .reference import ACTIVATIONS

MOE = "custom operator moe"
_pool = ContextVar("experts", default=None)


@contextmanager
def side_by_side(pool):
    """Within this block the experts of a call are unpacked by the threads of `pool`."""
    token = _pool.set(pool)
    try:
        yield
    finally:
        _pool.reset(token)


def options(a):
    fields = {"activation", "hidden_dim", "model_dim", "num_active_experts", "num_experts", "renormalized_top_weights", "weight_type"}
    if not isinstance(a, dict) or set(a) != fields:
        raise Refused("The moe operator has missing or unknown options.")
    if a["activation"] not in ("silu", "gelu", "gelu_tanh") or a["weight_type"] not in ("int4", "int8"):
        raise Refused("The mixture-of-experts operator requires SiLU, GELU or tanh GELU, and INT4 or INT8 weights.")
    if a["renormalized_top_weights"] is not True:
        raise Refused("Use a moe operator with renormalized_top_weights set to true.")
    h, f, k, n = (a[key] for key in ("model_dim", "hidden_dim", "num_active_experts", "num_experts"))
    if any(type(i) is not int or i < 1 for i in (h, f, k, n)) or k > n:
        raise Refused("The sizes of the moe operator do not fit its experts.")
    return h, f, k, n


def top(o, x, k):
    count = int(k.item())
    if not 0 < count <= x.shape[-1]:
        raise Refused("The router has to choose at least one expert and at most as many as it has.")
    # Break ties by the lower index. A change in the last digits of a dot product
    # must not exchange the last expert taken with the first one left out.
    order = np.argsort(-x, axis=-1, stable=True)
    values = np.take_along_axis(x, order, -1)
    with np.errstate(invalid="ignore"):  # adjacent filling rows both have score -inf
        close = np.diff(values, axis=-1) >= -1e-12 * np.maximum(1., np.abs(values[..., :-1]))
    # A tie entirely below the cut cannot change any returned index.
    if close[..., :count].any():
        groups = np.cumsum(~close, axis=-1)
        groups = np.concatenate([np.zeros_like(order[..., :1]), groups], axis=-1)
        order = np.take_along_axis(order, np.lexsort((order, groups), axis=-1), -1)
    ids = order[..., :count]
    return np.take_along_axis(x, ids, axis=-1), ids


def one_hot(o, indices, depth, on, off):
    axis = o.option(0, "i", -1)
    row = np.arange(depth.item()) == indices[..., None]
    return np.moveaxis(np.where(row, on, off), -1, axis)


class Projection:
    """One low-rank product per expert. Share the two bases and vary their coefficients."""

    def __init__(self, name, shape, shared=0, down_scale=1.):
        from .simulate import RANK, StandIn, random

        rows, n, _, width = shape
        self.base = StandIn(name, (rows, width), .03 if name.endswith("down_codes") else 1.)
        self.coefficients = random(name, (n, RANK))
        # With a gated shared branch, give the selected experts some
        # features in common too. A diagonal part in gate and up and an
        # average in down carry the size of the input through the sum,
        # even when the signed low-rank products nearly cancel. The
        # other features and every block scale still vary by expert.
        self.shared = shared
        self.average = None
        if shared and name.endswith("down_codes"):
            self.average = random(name.removesuffix("expert_down_codes") + "expert_common", rows) * .03
            self.base.columns[:shared] = 0
        if name.endswith("down_codes") and down_scale != 1.:
            self.base.rows *= down_scale
            if self.average is not None:
                self.average *= down_scale

    def apply(self, x, ids, scales):
        # Each block has its own scale, shared here by the rows.
        size = x.shape[-1] // scales.shape[-1]

        def cast(a):
            return a.astype("f2", copy=False) if x.dtype == np.float16 else a

        y = x.reshape(len(x), -1, size) * cast(scales[ids, :, None])
        y = y.reshape(x.shape)
        out = ((y @ cast(self.base.columns)) * cast(self.coefficients[ids])) @ cast(self.base.rows).T
        if self.average is not None:
            out += 2 * y[:, :self.shared].mean(axis=1, keepdims=True) * cast(self.average)
        elif self.shared:
            out[:, :self.shared] = y[:, :self.shared]
        return out


def product(codes, scales, x, ids):
    if isinstance(codes, Projection):
        return codes.apply(x, ids, scales)
    # Unpack each expert once, however many tokens chose it. NumPy has no fast product for 16 bits and adds up in 32 itself.
    wide = "f4" if x.dtype == np.float16 else x.dtype
    out = np.empty((len(ids), len(codes)), x.dtype)
    warnings = np.geterr()  # a thread starts with its own

    def answer(i):
        at = np.flatnonzero(ids == i)
        with np.errstate(**warnings):
            out[at] = x[at].astype(wide) @ unpack(codes, scales, int(i), x).astype(wide).T

    pool = _pool.get()
    for _ in (pool.map if pool else map)(answer, np.unique(ids)):
        pass
    return out


def unpack(codes, scales, expert, x):
    """Unpack just this expert. INT4 holds the even column in the low half."""
    w = codes[:, expert, 0]
    if w.shape[-1] * 2 == x.shape[-1]:
        w = w.view("i1")
        wide = np.empty((len(w), x.shape[-1]), "i1")
        np.left_shift(w, 4, out=wide[:, ::2])
        wide[:, 1::2] = w
        wide >>= 4
        w = wide
    scale = scales[:, expert, 0].astype(x.dtype)
    return (w.reshape(*scale.shape, -1) * scale[..., None]).reshape(w.shape)


def mixture(o, x, weights, numbers, gate, gs, up, us, down, ds, factors):
    a = o.attributes
    capped = "gate_softcap" in a and "up_softcap" in a
    if capped:
        a = dict(a)
        gate_cap, up_cap = a.pop("gate_softcap"), a.pop("up_softcap")
        if a.get("activation") != "silu" or not all(type(v) is float and np.isfinite(v) and v > 0 for v in (gate_cap, up_cap)):
            raise Refused("Use positive finite gate and up softcaps with SiLU experts.")
    h, _, k, n = options(a)
    if weights.shape != numbers.shape or weights.shape != (*x.shape[:-1], k) or x.shape[-1] != h:
        raise Refused("Give each token one weight and one number for each chosen expert.")
    if np.any((numbers < 0) | (numbers >= n)) or numbers.dtype.kind != "i":
        raise Refused("The router chooses a number outside its list of experts.")
    ids = numbers.reshape(-1)
    tokens = np.repeat(x.reshape(-1, h), k, axis=0)
    act = ACTIVATIONS[a["activation"]]
    first = product(gate, gs, tokens, ids)
    if capped:
        act = lambda z: gate_cap * np.tanh(z / gate_cap) / (1. + np.exp(-z))
    if x.dtype == np.float16:
        # Tanh has saturated before the cubic term could overflow.
        first = act(first.astype("f4")).astype("f2")
    else:
        first = act(first)
    second = product(up, us, tokens, ids)
    hidden = first * (up_cap * np.tanh(second / up_cap) if capped else second)
    y = product(down, ds, hidden, ids)
    coefficient = weights.reshape(-1) * factors.reshape(n)[ids]
    if x.dtype == np.float16:
        coefficient = coefficient.astype("f2")
    return (coefficient[:, None] * y).reshape(*x.shape[:-1], k, h).sum(-2)


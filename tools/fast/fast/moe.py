"""The mixture of experts, with either the stored numbers or low-rank stand-ins."""
import numpy as np

from .errors import Refused
from .reference import ACTIVATIONS

MOE = "custom operator moe"


def options(a):
    fields = {"activation", "hidden_dim", "model_dim", "num_active_experts", "num_experts", "renormalized_top_weights", "weight_type"}
    if not isinstance(a, dict) or set(a) != fields:
        raise Refused("The moe operator has missing or unknown options.")
    if a["activation"] not in ACTIVATIONS or a["weight_type"] not in ("int4", "int8") or type(a["renormalized_top_weights"]) is not bool:
        raise Refused("The mixture-of-experts operator requires SiLU or exact GELU, INT4 or INT8 weights, and a Boolean renormalized_top_weights option.")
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
    close = np.diff(values, axis=-1) >= -1e-12 * np.maximum(1., np.abs(values[..., :-1]))
    if close.any():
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

    def __init__(self, name, shape, shared=0):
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

    def apply(self, x, ids, scales):
        # Each block has its own scale, shared here by the rows.
        size = x.shape[-1] // scales.shape[-1]
        y = x.reshape(len(x), -1, size) * scales[ids, :, None]
        y = y.reshape(x.shape)
        out = ((y @ self.base.columns) * self.coefficients[ids]) @ self.base.rows.T
        if self.average is not None:
            out += 2 * y[:, :self.shared].mean(axis=1, keepdims=True) * self.average
        elif self.shared:
            out[:, :self.shared] = y[:, :self.shared]
        return out


def product(codes, scales, x, ids):
    if isinstance(codes, Projection):
        return codes.apply(x, ids, scales)
    return np.stack([rows(codes, scales, int(i), row[None])[0] for i, row in zip(ids, x, strict=True)])


def rows(codes, scales, expert, x):
    return x @ unpack(codes, scales, expert, x).T


def unpack(codes, scales, expert, x):
    """Unpack just this expert. INT4 holds the even column in the low half."""
    w = codes[:, expert, 0]
    if w.shape[-1] * 2 == x.shape[-1]:
        w = w.view("i1")
        w = np.stack([(w << 4) >> 4, w >> 4], -1).reshape(len(w), -1)
    scale = scales[:, expert, 0].astype(x.dtype)
    return (w.reshape(*scale.shape, -1) * scale[..., None]).reshape(w.shape)


def mixture(o, x, weights, numbers, gate, gs, up, us, down, ds, factors):
    a = o.attributes
    h, _, k, n = options(a)
    if weights.shape != numbers.shape or weights.shape != (*x.shape[:-1], k) or x.shape[-1] != h:
        raise Refused("Give each token one weight and one number for each chosen expert.")
    if np.any((numbers < 0) | (numbers >= n)) or numbers.dtype.kind != "i":
        raise Refused("The router chooses a number outside its list of experts.")
    ids = numbers.reshape(-1)
    tokens = np.repeat(x.reshape(-1, h), k, axis=0)
    act = ACTIVATIONS[a["activation"]]
    hidden = act(product(gate, gs, tokens, ids)) * product(up, us, tokens, ids)
    y = product(down, ds, hidden, ids)
    coefficient = weights.reshape(-1) * factors.reshape(n)[ids]
    return (coefficient[:, None] * y).reshape(*x.shape[:-1], k, h).sum(-2)


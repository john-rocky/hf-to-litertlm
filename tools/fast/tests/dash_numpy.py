"""Array operations for replaying the makers' CPU functions without PyTorch.

Only the fixture generator uses these. Keep routing, page state and entmax
in the supplied source, including the choice of axes and clipping values.
"""
from collections import namedtuple
from types import SimpleNamespace

import numpy as np

Pair = namedtuple("Pair", "values indices")


def tensor(a):
    return np.asarray(a).view(Tensor)


class Tensor(np.ndarray):
    def numpy(self):
        return np.asarray(self)

    def clone(self):
        return self.copy()

    def to(self, dtype=None, device=None):
        return self if dtype is None or dtype == "cpu" else self.astype(dtype)

    def float(self):
        return self.astype("f4")

    def long(self):
        return self.astype("i8")

    def dim(self):
        return self.ndim

    def size(self, d):
        return self.shape[d]

    def gather(self, dim, k):
        return tensor(np.take_along_axis(self.numpy(), np.asarray(k), axis=dim))

    def unsqueeze(self, d):
        return tensor(np.expand_dims(self.numpy(), d))

    def view(self, *shape):
        return self.reshape(*shape)

    def transpose(self, a, b):
        return self.swapaxes(a, b)

    def clamp_min(self, v):
        return self.clip(v, None)

    def clamp(self, min=None, max=None):
        return self.clip(min, max)

    def max(self, dim=None, keepdim=False):
        a = self.amax(dim, keepdim)
        return Pair(a, None) if dim is not None else a

    def any(self, dim=None, keepdim=False):
        return tensor(self.numpy().any(axis=dim, keepdims=keepdim))

    def sum(self, dim=None, keepdim=False):
        return tensor(self.numpy().sum(axis=dim, keepdims=keepdim))

    def cumsum(self, dim):
        return tensor(self.numpy().cumsum(axis=dim))

    def cummax(self, dim):
        return Pair(tensor(np.maximum.accumulate(self.numpy(), axis=dim)), None)

    def amax(self, dim, keepdim=False):
        return tensor(self.numpy().max(axis=dim, keepdims=keepdim))

    def amin(self, dim, keepdim=False):
        return tensor(self.numpy().min(axis=dim, keepdims=keepdim))

    def new_full(self, shape, v):
        return tensor(np.full(shape, v, dtype=self.dtype))

    def new_ones(self, *shape, dtype):
        return tensor(np.ones(shape, dtype=dtype))

    def topk(self, k, dim):
        assert self.shape[dim] == k  # the fixture uses all 16 blocks
        return sort(self, True, dim)

    def masked_fill(self, mask, value):
        return tensor(np.where(mask, value, self))


def sort(x, descending, dim):
    order = np.argsort(-x.numpy() if descending else x.numpy(), axis=dim)
    return x.gather(dim, order), tensor(order)


def wrap(f):
    return lambda *a, device=None, **kw: tensor(f(*a, **kw))


def pad(x, spec, value=0):
    dims = np.zeros((x.ndim, 2), int)
    dims[::-1][:len(spec)//2] = np.array(spec).reshape(-1, 2)
    return tensor(np.pad(x.numpy(), dims, constant_values=value))


torch = SimpleNamespace(
    tensor=tensor, arange=wrap(np.arange), bool=bool, int32=np.int32, int64=np.int64,
    zeros=lambda *a, dtype=float, device=None: tensor(np.zeros(a, dtype=dtype)),
    ones=lambda *a, dtype: tensor(np.ones(a, dtype=dtype)),
    full_like=wrap(np.full_like), zeros_like=wrap(np.zeros_like), where=wrap(np.where),
    cumsum=lambda a, dim: a.cumsum(dim), finfo=np.finfo, exp=np.exp, log=np.log, sqrt=np.sqrt,
    clamp=lambda x, min: x.clamp(min), sort=sort, nan_to_num=wrap(np.nan_to_num),
    matmul=np.matmul, cat=lambda a, dim: tensor(np.concatenate(a, axis=dim)))
F = SimpleNamespace(pad=pad, one_hot=lambda x, num_classes: tensor(np.eye(num_classes)[x]))

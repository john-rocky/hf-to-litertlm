"""Array operations for the numerical proofs only."""
import os

import numpy as np

# With one BLAS thread the whole matrix can share the same packed rows.
SINGLE = os.environ.get("OPENBLAS_NUM_THREADS") == "1"


def projection(x, rows, out=None):
    """Expand a low-rank stand-in, optionally straight into a joined projection."""
    if SINGLE or x.ndim < 2:
        return np.matmul(x, rows.T, out=out)
    m, rank = x.shape[-2:]
    n = len(rows)
    if 16 <= m <= 256 and m % 4 == 0 and n >= 4096:
        x = x.reshape(*x.shape[:-2], m // 4, 4, rank)
        if out is not None:
            out = out.reshape(*x.shape[:-1], n)
        return np.matmul(x, rows.T, out=out).reshape(*x.shape[:-3], m, n)
    return np.matmul(x, rows.T, out=out)


def sigmoid(x, silu=False):
    """Use the destination as scratch space. Keep the graph's reciprocal
    and the plain decoder's division as two distinct operations."""
    if x.size < 65536 or x.dtype != np.float64:
        return (x if silu else 1) / (1 + np.exp(-x))
    out = np.empty_like(x)
    for a, b in np.nditer([x, out], flags=["external_loop", "buffered"], buffersize=32768,
                          op_flags=[["readonly"], ["writeonly"]]):
        np.negative(a, out=b)
        np.exp(b, out=b)
        b += 1
        np.divide(a if silu else 1, b, out=b)
    return out


def product(a, b):
    """Keep the inner products intact. Several BLAS threads starting and
    waiting on each of thousands of small head matrices can cost much
    more than the arithmetic. Batch smaller groups of independent rows.
    """
    if SINGLE:
        return a @ b
    m, k = a.shape[-2:]
    n = b.shape[-1]
    if 0 < m <= 128 and 0 < k <= 128 and 0 < n <= 128:
        rows = (1 << 18) // (k * n)
        if rows < m and m % rows == 0:
            parts = a.reshape(*a.shape[:-2], m // rows, rows, k) @ b[..., None, :, :]
            return parts.reshape(*parts.shape[:-3], m, n)
    return a @ b


def corrections(q, k, v, take, keep, state):
    """An independent forward substitution for the plain decoder.

    In a block the old matrix contributes prod(keep[:i+1]) times its
    original value. Each earlier correction j contributes k[j] outer
    delta[j], faded by prod(keep[j+1:i+1]). Solve for delta in time
    order before reading the block with q. Never divide by a decay,
    which can be zero. Only the last matrix goes on to the next block.
    """
    out = np.empty_like(v)
    lower = np.tri(32, dtype=bool)
    earlier = np.tri(32, k=-1, dtype=bool)
    for start in range(0, len(q), 32):
        part = slice(start, start + 32)
        query, key, value, beta, decay = (x[part].swapaxes(0, 1) for x in (q, k, v, take, keep))
        t = len(q[part])
        past = np.cumprod(decay, axis=1)[..., None]
        fade = np.where(earlier[:t, :t], decay[..., None], 1.)
        np.cumprod(fade, axis=1, out=fade)
        fade *= lower[:t, :t]
        transposed = key.swapaxes(1, 2)
        coupling = product(key, transposed) * fade
        delta = value - past * product(key, state)
        for i in range(t):
            if i:
                delta[:, i] -= (coupling[:, i:i+1, :i] @ delta[:, :i])[:, 0]
            delta[:, i] *= beta[:, i, None]
        share = product(query, transposed) * fade
        result = past * product(query, state) + product(share, delta)
        out[part] = result.swapaxes(0, 1)
        state = past[:, -1:] * state + product(transposed * fade[:, -1:], delta)
    return out, state

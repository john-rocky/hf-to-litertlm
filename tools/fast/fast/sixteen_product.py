"""Matrix products for one-token decode. A work group divides input slices or whole quantization blocks."""
import ctypes
import functools
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .errors import Refused


def half(x):
    return x.astype("f2").astype("f4")


def lanes(rows, bits=16):
    """GetWorkGroupSize on the release path, WebGPU on an Apple GPU with at least 24 compute units."""
    slices = (rows + 3) // 4
    if slices <= 64:
        return 64
    if slices >= 8192:
        return 4
    if slices >= 4096:
        return 16 if bits == 2 else 4 if bits > 8 else 8
    if slices >= 2048:
        return 16 if bits <= 4 else 8 if bits == 8 else 4
    if slices >= 1024:
        return 16 if bits <= 8 else 8
    if slices >= 512:
        return 64 if bits <= 4 else 32 if bits == 8 else 16
    return 128 if bits == 2 else 64 if bits <= 8 else 32


def dot(a, w, column, count=1, group=4, fused=False):
    """a @ w.T, with the same sums on machines without a half converter."""
    if count < 1 or count > 128 or count & (count - 1):
        raise ValueError("invalid work group")
    if not column:
        return np.einsum("...ik,...jk->...ij", a, w, optimize=False)
    shape = np.broadcast_shapes(a.shape[:-2], w.shape[:-2]) + (a.shape[-2], w.shape[-2])
    if a.shape[-1] != w.shape[-1]:
        raise ValueError("matrix widths differ")
    if group == 4 and a.shape[:-2] == w.shape[:-2] and (lib := native()):
        n, width, cols = a.shape[-2], a.shape[-1], w.shape[-2]
        if n and width and cols and width * cols < 2**30:
            pad = (-cols) % 8
            left = np.ascontiguousarray(a, "f4")
            right = np.ascontiguousarray(w.swapaxes(-1, -2), "f4")
            if pad:
                right = np.pad(right, [(0, 0)] * (right.ndim-1) + [(0, pad)])
            out = np.empty((*shape[:-1], cols + pad), "f4")
            lib.attention(left.size // (n * width), n, width, cols+pad, count, column == 2, fused,
                          left.ctypes.data, right.ctypes.data, out.ctypes.data)
            return out[..., :cols]
    sums = np.zeros((count, *shape), "f4")
    for start in range(0, a.shape[-1], 4):
        lane = start // group % count
        part = sums[lane] if column == 1 else 0
        for j in range(start, min(start + 4, a.shape[-1])):
            term = a[..., j, None] * w[..., None, :, j]
            part = half(part + (term if fused and column == 1 else half(term)))
        if column == 1:
            sums[lane] = part
        else:
            sums[lane] += part
    while count > 1:
        count //= 2
        sums[:count] += sums[count:count*2]
        if column == 1:
            sums[:count] = half(sums[:count])
    return half(sums[0])


@functools.cache
def native():
    """An optional fast loop. No build step or persistent cache is needed."""
    from .loops import processor

    features = processor()
    if not {"f16c", "avx"} <= features:
        return None
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, "product.so"))
            subprocess.run(["cc", "-shared", "-fPIC", "-O3", "-mf16c", "-ffp-contract=off",
                            *(["-mavx2"] if "avx2" in features else []),
                            str(Path(__file__).with_suffix(".c")), "-o", path], check=True, stderr=subprocess.PIPE)
            lib = ctypes.CDLL(path)
            lib.project.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 4
            lib.attention.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 3
            lib.project.restype = lib.attention.restype = None
            return lib
    except (OSError, subprocess.CalledProcessError):
        from .progress import say

        say("products  could not load the optional half loop, using NumPy")
        return None


def aligned(shape):
    size = int(np.prod(shape))
    data = np.empty(size + 8, "f4")
    start = (-data.ctypes.data % 32) // 4
    return data[start:start + size].reshape(shape)


def dequant(codes, scales, bits, separate):
    gain = half(np.where(scales > 0, np.maximum(scales, 2**-14), scales).astype("f4") if separate else scales)
    shift = 1 << (bits - 1)
    groups = codes.reshape(*gain.shape, -1).astype("f4")
    w = half((groups + shift) * gain[..., None]) - shift * gain[..., None] if separate else groups * gain[..., None]
    return half(w.reshape(codes.shape))


def project(x, w, pool, separate=True, full=False):
    rows, width, bits = w.rows, w.columns, w.bits
    block = width if w.scales is None else width // w.scales.shape[1]
    count = lanes(getattr(w, "total_rows", rows), bits)
    n = x[0].size // width
    if not block or width % block or w.codes.nbytes != rows * width * bits // 8 or len(x) != 3:
        raise ValueError("invalid projection shape")
    if block < width and block % 4:
        raise Refused("The projection block width must be a multiple of four. Use a model with aligned blocks.")
    if width > 65536 or bits == 2 or block % 4 or not (lib := native()):
        return portable(x, w, count, block, separate, full)
    batches = (n + 7) // 8
    a = aligned((batches, width, 3, 8))
    for i, y in enumerate(x):
        data = y.reshape(n, width)
        if n % 8:
            data = np.pad(data, ((0, batches*8-n), (0, 0)))
        a[:, :, i] = data.reshape(batches, 8, width).swapaxes(1, 2)
    out = aligned((rows, batches, 3, 8))
    scales = None if w.scales is None else np.ascontiguousarray(w.scales, "f4")
    codes = np.ascontiguousarray(w.codes)
    step = max(8, min(256, rows // 16))

    def strip(i):
        lib.project(min(step, rows - i), width, bits, block, count, batches, 2 if full else separate,
            codes[i:].ctypes.data, None if scales is None else scales[i:].ctypes.data, a.ctypes.data, out[i:].ctypes.data)

    if rows * width * batches < 65536:
        step = rows
        strip(0)
    else:
        list(pool.map(strip, range(0, rows, step)))
    return out.transpose(2, 1, 3, 0).reshape(3, -1, rows)[:, :n].copy()


def portable(x, w, count, block, separate, wide=False):
    import copy

    out = np.empty((3, x[0].size // w.columns, w.rows), "f4")
    raw = copy.copy(w)
    raw.scales = np.ones_like(w.scales, "f4") if w.scales is not None else None
    for start in range(0, w.rows, 512):
        end = min(start + 512, w.rows)
        full = w.floats(start, end)
        small = half(full) if w.scales is None else dequant(raw.floats(start, end), w.scales[start:end], w.bits, separate)
        for i, y in enumerate(x):
            col = 0 if wide else i
            out[i, :, start:end] = dot(y.reshape(-1, w.columns), small if col else full, col, count, block if block < w.columns else 4, not separate)
    return out

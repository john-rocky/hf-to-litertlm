"""Fixed 2048-point real FFT matching the Linux CPU reference's float32 rounding.

Overtone raises near-zero magnitudes to the 1/3 power. Even changes in FFT
roundoff in the stop band affect its predictions. Use the same butterfly
order as the four-thread AVX2 reference for the forward transform only.
"""
import numpy as np


def _roots(k, n):
    roots = np.exp((-2j * np.pi / n) * k)
    # Exact multiples of pi/2 should not leak energy between components.
    roots.real[k % (n // 2) == n // 4] = 0
    roots.imag[k % (n // 2) == 0] = 0
    return roots.astype(np.complex64)


def _multiply(w, x, *, fuse_real=False):
    # Emulate one fused multiply-add per component by rounding the first
    # product to float32 and evaluating the remaining product and sum in double.
    c, s = w.real, w.imag
    if fuse_real:
        c = c.astype(np.float64)
    else:
        s = s.astype(np.float64)
    re = c * x.real - s * x.imag
    im = c * x.imag + s * x.real
    return re.astype(np.float32) + 1j * im.astype(np.float32)


def _four(x):
    a, b, c, d = np.moveaxis(x, -1, 0)
    even, odd = a + c, b + d
    diff, rot = a - c, 1j * (b - d)
    return np.stack((even + odd, diff - rot, even - odd, diff + rot), axis=-1)


def _eight(x):
    even = _four(x[..., ::2])
    odd = _four(x[..., 1::2])
    # The radix-8 kernel scales before the 45-degree rotations.
    odd[..., 1::2] *= np.float32(0.7071068)
    odd *= np.array([1, 1-1j, -1j, -1-1j], np.complex64)
    return np.concatenate((even + odd, even - odd), axis=-1)


def rfft(frames):
    """Return bins 0..1023 of real float32 frames, omitting Nyquist."""
    # Pack even and odd samples into a 1024-point complex FFT. The four
    # decimation-in-time stages have radices 4, 4, 8 and 8, respectively.
    x = np.ascontiguousarray(frames, dtype=np.float32).view(np.complex64)
    x = x.reshape(-1, 4, 4, 8, 8).transpose(0, 4, 3, 2, 1)
    x = _four(x)
    for radix, butterfly in ((4, _four), (8, _eight), (8, _eight)):
        width = x.shape[-1]
        twiddle = _roots(np.arange(radix)[:, None] * np.arange(width), radix * width)
        x = _multiply(twiddle, x)
        x = butterfly(x.swapaxes(-1, -2)).swapaxes(-1, -2)
        x = x.reshape(*x.shape[:-2], radix * width)

    # Recover the real transform from conjugate pairs.
    k = np.arange(1024)
    other = x[:, -k].conj()
    weights = 0.5 * (1 - 1j * _roots(k, 2048))
    bins = other + _multiply(weights, x - other, fuse_real=True)
    return bins.reshape(*frames.shape[:-1], 1024)

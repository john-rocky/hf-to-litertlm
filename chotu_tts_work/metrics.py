"""Measure joined float32 waveforms without alignment or gain adjustment."""

import math
import numpy as np


def energy(ref, got):
    if ref.shape != got.shape or not (np.isfinite(ref).all() and np.isfinite(got).all()):
        raise ValueError("different lengths or nonfinite samples")
    ref = ref.astype(np.float64)
    return dict(signal=float(np.sum(ref ** 2)), noise=float(np.sum((ref - got) ** 2)))


def snr(rows):
    signal = sum(r["signal"] for r in rows)
    noise = sum(r["noise"] for r in rows)
    if not (signal > 0 and math.isfinite(signal) and noise >= 0 and math.isfinite(noise)):
        raise ValueError("invalid signal or error energy")
    return 10 * math.log10(signal / noise) if noise else "inf"


def floor(recipe):
    return {"float32": 45, "f32": 45, "int8": 30}[recipe]

"""Reuse a digest when the builder reads the same mapped weight bytes."""
import contextlib
import hashlib
import mmap

import numpy as np
from litert_lm_builder import externalize_tflite_flatbuffer as ext

kept = {}  # (address, length) -> (digest object, the view itself: while it lives, nothing else can get this address)


class Hashlib:
    @staticmethod
    def sha256(data=b""):
        view = memoryview(data)
        if view.nbytes < 1 << 20:
            return hashlib.sha256(view)
        at = np.frombuffer(view, np.uint8).ctypes.data, view.nbytes
        if at not in kept:
            kept[at] = hashlib.sha256(view), view
        return kept[at][0]


@contextlib.contextmanager
def map_weights(weights):  # as the builder's own, but slices are views, not copies, and the map stays open
    if weights.stat().st_size == 0:
        yield b""
        return
    with weights.open("rb") as f:
        yield memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))


ext.hashlib = Hashlib
ext._map_weights = map_weights

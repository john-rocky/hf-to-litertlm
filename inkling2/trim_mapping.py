import atexit
import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np


def limit(mapping):
    assert memoryview(mapping).readonly
    buf = np.frombuffer(mapping, dtype=np.uint8)
    target = Path.cwd() / "trim.so"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ziglang",
            "cc",
            "-O2",
            "-fPIC",
            "-shared",
            "-pthread",
            str(Path(__file__).with_suffix(".c")),
            "-o",
            str(target),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(target))
    lib.start_trim.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if lib.start_trim(buf.ctypes.data, buf.nbytes):
        raise RuntimeError("cannot start RSS worker")

    @atexit.register
    def stop(keepalive=buf):
        lib.stop_trim()

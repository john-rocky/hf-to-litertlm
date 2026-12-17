"""Run the pinned, unedited CaramelEngine.generate and record the vocoder input."""

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


def worker(model, evidence, source, items):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    spec = importlib.util.spec_from_file_location("caramel", source)
    caramel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caramel)
    engine = caramel.CaramelEngine(model)
    for i, request in items:
        # Observe the argument of the real decode call. With best_of=1
        # _score_candidates returns zero, and there is exactly one call.
        def trace(frame, event, arg):
            if event == "call" and frame.f_code is caramel.CaramelVocoder.decode.__code__:
                patches = frame.f_locals["latents"].astype(mx.float32)
                np.save(evidence / f"reference_{i}.npy", np.array(patches).reshape(-1, 4, 64))

        sys.setprofile(trace)
        try:
            result = engine.generate(**request, output=evidence / f"reference_{i}.wav")
        finally:
            sys.setprofile(None)
        print("reference", i, result, flush=True)


def main(model, evidence):
    requests = json.loads((evidence / "requests.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        # generate creates a generations/ directory next to caramel.py.
        for name in ("caramel.py", "LICENSE", "NOTICE"):
            shutil.copyfile(model / name, Path(tmp) / name)
        n = 4 if sys.platform == "linux" else 1
        with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(worker, model, evidence, Path(tmp) / "caramel.py",
                                list(enumerate(requests))[j::n]) for j in range(n)]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

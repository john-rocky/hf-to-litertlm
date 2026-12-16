"""Compare the layer-1 MoE probe with the checkpoint computation on CPU."""

import sys

from ai_edge_litert.interpreter import Interpreter
import numpy as np

kind = sys.argv[1]
it = Interpreter(model_path=f"probe_{kind}.tflite", num_threads=4)
with np.load("probe.npz") as data:
    for tokens in (16, 1):
        run = it.get_signature_runner(f"tokens{tokens}")
        for sample in range(3):
            ref = data[f"ref{tokens}_{sample}"].astype("float64")
            got, = run(x=data[f"x{tokens}_{sample}"]).values()
            assert got.shape == ref.shape
            got = got.astype("float64")
            if kind == "float":
                error = np.abs(ref - got).max() / np.abs(ref).max()
                print(kind, tokens, sample, "relative error", float(error))
                assert error <= 1e-4
            else:
                cosine = (ref * got).sum(-1) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(got, axis=-1))
                print(kind, tokens, sample, "minimum cosine", float(cosine.min()))
                assert cosine.min() >= 0.999
print(kind, "probe passed")

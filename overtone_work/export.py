"""Export one pinned, unmodified Overtone spectral network."""
from pathlib import Path
import sys

import numpy as np
import torch

from .host import SHAPE


def load_model(source, variant):
    from overtone import Overtone

    stem = source / ("overtone-" + variant)
    return Overtone.from_local(stem.with_suffix(".safetensors"), stem.with_suffix(".json"),
                               device="cpu", fp16=False)


def export(source, dest, variant, recipe_id):
    import litert_torch

    model = load_model(source, variant).model
    if variant == "base":
        np.save(dest / "hann.npy", model.spec.window.numpy())
    args = (torch.zeros(SHAPE), torch.zeros(SHAPE), torch.zeros(1))
    path = dest / f"overtone-{variant}-f32.tflite"
    litert_torch.convert(model.net.eval(), sample_args=args).export(str(path))
    print(path.name, path.stat().st_size, flush=True)
    if recipe_id == "int8":
        from scripts.quantizer_compat import quantizer, recipe

        candidate = dest / f"overtone-{variant}-int8.tflite"
        q = quantizer.Quantizer(str(path), recipe.dynamic_wi8_afp32())
        q.quantize().export_model(str(candidate), overwrite=True)


if __name__ == "__main__":
    code, source, dest, variant, recipe_id = sys.argv[1:]
    sys.path.insert(0, code)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    export(Path(source), Path(dest), variant, recipe_id)

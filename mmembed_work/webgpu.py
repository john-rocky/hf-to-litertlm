"""Probe each exported graph on the first fixture with LiteRT WebGPU."""
import argparse
import json
from pathlib import Path
from time import sleep

import numpy as np
from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator
from ai_edge_litert.options import GpuOptions, Options


def probe(out, delay):
    recipe = json.loads((out / "comparison.json").read_text())["recipe"]
    floor = 0.9999 if recipe == "float32" else 0.95
    cases = np.load(out / "inputs.npz")
    reference = np.load(out / "reference.npz")
    options = Options(HardwareAccelerator.GPU, gpu_options=GpuOptions(enforce_f32=True))
    for kind, names in (("text", ["input_ids"]), ("image", ["pixel_values", "valid"])):
        with CompiledModel.from_file(str(out / f"{kind}.tflite"), options=options) as model:
            if not model.is_fully_accelerated():
                raise RuntimeError(f"Partial delegation for {kind}")
            key = next(iter(model.get_signature_list()))
            inputs = {name: model.create_input_buffer_by_name(key, name) for name in names}
            for name, buffer in inputs.items():
                buffer.write(cases[name][:1])
            result = model.create_output_buffer_by_name(key, "embedding")
            model.run_by_name(key, inputs, {"embedding": result})
            if kind == "image":
                sleep(delay)
            v = result.read(1024, np.float32).ravel()
            v = v.astype(np.float64)
            ref = reference[kind][0].astype(np.float64)
            cosine = v @ ref / (np.linalg.norm(v) * np.linalg.norm(ref))
            print(f"{kind} fully delegated, cosine {cosine:.8f}", flush=True)
            if not np.isclose(np.linalg.norm(v), 1, atol=1e-5) or not cosine >= floor:
                raise ValueError(f"{kind} differs from reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--image-wait", type=float, default=0,
                        help="Seconds before readback for slow software adapters")
    args = parser.parse_args()
    probe(args.out, args.image_wait)

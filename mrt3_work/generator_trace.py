"""Capture a deterministic upstream generator step with explicit streaming state."""

import json
import sys
from pathlib import Path
from trace import tensor_specs

import mlx.core as mx
import numpy as np
from generator_source import Generator


def capture_step(generator, directory):
    directory.mkdir(parents=True, exist_ok=True)
    state = generator.initial()
    # The argmax graph has no random dependency. Omit its unused key from the ABI.
    (rng_index,) = [i for i, value in enumerate(state) if value.dtype == mx.uint32]
    inputs = [value for i, value in enumerate(state) if i != rng_index]
    np.savez(directory / "initial.npz", **{f"state_{i}": np.asarray(v) for i, v in enumerate(inputs)})

    def step(condition, forced, *flat):
        state_args = list(flat)
        state_args.insert(rng_index, state[rng_index])
        tokens, logits, *following = generator.step(condition, forced, *state_args)
        return (tokens, logits, *(v for i, v in enumerate(following) if i != rng_index))

    trace = {"ops": [], "constants": []}

    def save(record):
        kind = record["type"]
        if kind == "constants":
            for name, value in record[kind]:
                np.save(directory / f"{name}.npy", np.asarray(value))
                trace[kind].append(name)
        elif kind in ("inputs", "outputs"):
            trace[kind] = tensor_specs(record[kind])
        elif kind == "primitive":
            args = [str(v).split(".")[-1] if isinstance(v, mx.Dtype) else v for v in record["arguments"]]
            trace["ops"].append(
                {
                    "op": record["name"],
                    "args": args,
                    "inputs": tensor_specs(record["inputs"]),
                    "outputs": tensor_specs(record["outputs"]),
                }
            )

    condition = mx.zeros((1, 1, *generator.input_spec.shape), mx.int32)
    forced = mx.full((1, 12), -1, mx.int32)
    mx.export_function(save, step, condition, forced, *inputs)
    (directory / "trace.json").write_text(json.dumps(trace))
    print(f"Captured {len(trace['ops'])} primitives and {len(inputs)} state inputs", flush=True)


if __name__ == "__main__":
    generator = Generator(*sys.argv[3:])
    generator.load(Path(sys.argv[1]) / "checkpoints" / f"{generator.variant}.safetensors")
    capture_step(generator, Path(sys.argv[2]))

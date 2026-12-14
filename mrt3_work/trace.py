"""Trace the upstream MLX encoder and decoder step functions on CPU."""

import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl
from magenta_rt.mlx.export import _flatten_state, _unflatten_state, make_arrays_contiguous

from codec_source import load_codec


def tensor_specs(records):
    return [(name, list(shape), str(dtype).split(".")[-1]) for name, shape, dtype in records]


def trace_step(layer, value, directory):
    directory.mkdir(parents=True, exist_ok=True)

    def sequence(x):
        return sl.Sequence(x, mx.ones(x.shape[:2], dtype=mx.bool_))

    flat, tree = _flatten_state(layer.get_initial_state(1, sequence(value).channel_spec, training=False))

    encoder = directory.name == "encoder"

    def step(x, *args):
        seq = sl.Sequence(x, args[0]) if encoder else sequence(x)
        state = args[1:] if encoder else args
        out, new = layer.step(seq, _unflatten_state(list(state), tree), training=False)
        return (out.values, *_flatten_state(new)[0])

    graph = {"ops": []}
    constants = {}

    def capture(record):
        kind = record["type"]
        if kind in ("inputs", "outputs"):
            graph[kind] = tensor_specs(record[kind])
        elif kind == "constants":
            for name, arr in record["constants"]:
                constants[name] = np.array(arr)
        elif kind == "primitive":
            args = [str(a).split(".")[-1] if isinstance(a, mx.Dtype) else a for a in record["arguments"]]
            graph["ops"].append(
                dict(
                    op=record["name"],
                    args=args,
                    inputs=tensor_specs(record["inputs"]),
                    outputs=tensor_specs(record["outputs"]),
                )
            )

    mask = [mx.ones(value.shape[:2], dtype=mx.bool_)] if encoder else []
    mx.export_function(capture, step, value, *mask, *flat)
    (directory / "trace.json").write_text(json.dumps(graph))
    np.savez(directory / "weights.npz", **constants)
    np.savez(directory / "initial.npz", **{f"state_{i}": np.array(a) for i, a in enumerate(flat)})
    print(directory.name, len(flat), "state tensors,", len(graph["ops"]), "operations", flush=True)


def trace(snapshot, directory, variant="mrt3_base"):
    codec, _ = load_codec(snapshot, variant)
    make_arrays_contiguous(codec)
    codec.quantizer.precompute_codebook_norms()
    directory.mkdir(parents=True, exist_ok=True)
    norms = mx.stack(
        [codec.quantizer._codebook_sq_norm(i) for i in range(codec.quantizer.config.num_quantizers)]
    )
    np.save(directory / "codebook-norms.npy", np.array(norms))
    trace_step(codec.encoder, mx.zeros((1, 4, 480, 4)), directory / "encoder")
    trace_step(codec.embeddings_to_waveform_layer, mx.zeros((1, 1, 256)), directory / "decoder")


if __name__ == "__main__":
    trace(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])

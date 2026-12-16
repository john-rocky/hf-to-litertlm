"""Export the DiT whose tensors stay at rank 4 or lower: one bucket per process, then merge and cast to fp16.

    export_dit.py 250      one static bucket into out/dit/single/ (intermediate)
    export_dit.py fp32     merge the three buckets into one file with three signatures
    export_dit.py fp16     graph_tools.fp16, except the two lookup tables
"""
import argparse
from contextlib import ExitStack
import json
import os
import resource
import time

from environment import CAPTION_LEN, CHECKPOINT, OUT, TEXT_LEN
import graph_tools
from wrappers import PREFIX_WIDTH, SPEAKER_WIDTH
from dit_wrappers import DiTVelocityGPU

from ai_edge_litert import schema_py_generated as fb
import numpy as np
import torch

GRAPHS = OUT / "dit"
SINGLE = GRAPHS / "single"
BUCKETS = (250, 750, 1500)
NAME = os.environ.get("IRODORI_DIT", "dit_velocity")


def sample_inputs(frames):
    def floats(*shape):
        return torch.zeros(shape, dtype=torch.float32)

    def ints(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    def mask(*shape):
        return torch.ones(shape, dtype=torch.bool)

    return dict(
        x_t=floats(1, frames, 32), t=floats(1), latent_mask=mask(1, frames),
        text=floats(1, TEXT_LEN, 512), text_mask=mask(1, TEXT_LEN),
        speaker=floats(1, SPEAKER_WIDTH, 768), speaker_mask=mask(1, SPEAKER_WIDTH),
        voice=floats(1, CAPTION_LEN, 512), voice_mask=mask(1, CAPTION_LEN),
        style=floats(1, CAPTION_LEN, 512), style_mask=mask(1, CAPTION_LEN),
        prefix=floats(1, PREFIX_WIDTH, 768), prefix_mask=mask(1, PREFIX_WIDTH),
        prefix_positions=ints(1, PREFIX_WIDTH), target_start=ints(1),
    )


def export(frames):
    from irodori_tts.checkpoint import build_model, load_checkpoint
    import litert_torch

    model = build_model(load_checkpoint(CHECKPOINT)).eval()
    module = DiTVelocityGPU(model, frames)
    module.eval().requires_grad_(False)
    inputs = sample_inputs(frames)
    if model.delta_cond_module is not None:
        inputs["delta_t"] = torch.ones(1, dtype=torch.float32)
    path = SINGLE / f"{NAME}_{frames}.tflite"
    with torch.no_grad():
        converted = litert_torch.convert(module, sample_kwargs=inputs)
        staged = path.with_suffix(".partial.tflite")
        converted.export(str(staged))
        staged.replace(path)
    return path, {"frames": frames}


def fp16(source, path):
    """`graph_tools.fp16`, keeping the tables that EMBEDDING_LOOKUP reads in fp32.

    The GPU engine refuses a lookup into a DEQUANTIZEd fp16 table ("Empty quantization
    params"). The tables are identified by operator input, so hide them from the cast by
    giving them their own type for the duration of the pass.
    """
    with ExitStack() as stack:
        model = graph_tools.open_model(stack, source)
        lookups = {i for i, code in enumerate(model.operatorCodes)
                   if max(code.builtinCode, code.deprecatedBuiltinCode)
                   == fb.BuiltinOperator.EMBEDDING_LOOKUP}
        tables = [{int(op.inputs[1]) for op in sg.operators if op.opcodeIndex in lookups}
                  for sg in model.subgraphs]
        names = [{sg.tensors[i].name for i in keep} for sg, keep in zip(model.subgraphs, tables)]
    assert all(len(n) == 2 for n in names), names

    original_open = graph_tools.open_model
    original_write = graph_tools.write_model

    def hidden_open(stack, path):
        model = original_open(stack, path)
        for sg, keep in zip(model.subgraphs, tables):
            for i in keep:
                assert sg.tensors[i].type == fb.TensorType.FLOAT32
                sg.tensors[i].type = fb.TensorType.INT32  # Skipped by the pass: not FLOAT32.
        return model

    def restoring_write(model, path):
        for sg, keep in zip(model.subgraphs, tables):
            for i in keep:
                sg.tensors[i].type = fb.TensorType.FLOAT32
        original_write(model, path)

    graph_tools.open_model, graph_tools.write_model = hidden_open, restoring_write
    try:
        # In the few-step samplers, also preserve the query/key and output RMSNorm
        # scales and timestep frequencies. A small phase error can change the trajectory.
        preserve = () if NAME == "dit_velocity" else ((1, 1, 20, 64), (1, 1, 1280), (1, 256))
        stats = graph_tools.fp16(source, path, preserve_shapes=preserve)
    finally:
        graph_tools.open_model, graph_tools.write_model = original_open, original_write
    stats["fp32_lookup_tables_per_signature"] = 2
    return stats


def assemble(mode):
    folder = GRAPHS / mode
    folder.mkdir(exist_ok=True)
    path = folder / f"{NAME}.tflite"
    if mode == "fp32":
        stats = graph_tools.merge([SINGLE / f"{NAME}_{b}.tflite" for b in BUCKETS], path)
    else:
        stats = fp16(GRAPHS / "fp32" / path.name, path)
    stats.update(graph_tools.audit(path))
    if mode == "fp16":
        assert stats["constant_bytes_by_type"].get("FLOAT16")
    return path, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("250", "750", "1500", "fp32", "fp16"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    SINGLE.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    path, stats = (export(int(args.what)) if args.what.isdigit()
                   else assemble(args.what))
    stats.update(bytes=path.stat().st_size, wall_seconds=time.monotonic() - started,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

"""Record the pinned Chronos-3 CPU pipeline on the six public R series."""
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "chronos-forecasting==3.0.0", "torch==2.13.0", "transformers==5.14.1",
#   "numpy==2.5.4", "pandas==3.1.2", "einops==0.8.2", "accelerate==1.15.0",
#   "safetensors==0.8.0",
# ]
# ///
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def series():
    rows = {}
    with Path(__file__).with_name("series.csv").open() as stream:
        for row in csv.DictReader(stream):
            rows.setdefault(row["series"], []).append(float(row["value"]))
    missing, extra = PERIOD.keys() - rows.keys(), rows.keys() - PERIOD.keys()
    if missing or extra:
        raise ValueError(f"fixture series mismatch: missing {sorted(missing)}, unexpected {sorted(extra)}")
    return {name: np.array(values, np.float32) for name, values in rows.items()}


# R ts frequencies. H is twelve observations for quarterly/monthly data.
PERIOD = {"austres": 4, "nottem": 12, "JohnsonJohnson": 4, "LakeHuron": 1, "lh": 1, "UKgas": 4}


def fixtures():
    for name, values in series().items():
        period = PERIOD[name]
        h = 12 if period in (4, 12) else period
        yield name, values[:-h], values[-h:], period


def source_call(pipeline, context):
    """Observe an unmodified predict call at the six graph inputs and the raw head."""
    from contextlib import ExitStack

    model = pipeline.model
    batch = []
    current = {}

    def start(module, args, kwargs):
        current.clear()
        current["context"] = kwargs["context"][0].numpy()

    def patches(module, args):
        # The source uses the same embedding module for past and future patches.
        key = "future" if "patches" in current else "patches"
        current[key] = args[0][0].numpy()

    def stats(module, args, output):
        if "stats" not in current:
            current["stats"] = np.array([output[1].loc.item(), output[1].scale.item()], dtype="f4")

    def frame(module, args):
        current["frame"] = args[0].numpy()

    def attention(module, args, kwargs):
        current["mask"] = kwargs["attention_mask"].numpy()
        logn = kwargs["time_query_logn"].numpy()
        np.testing.assert_array_equal(logn, np.full_like(logn, logn[0, 0]))
        current["length_scale"] = logn[0, :1]

    def rotation(module, args, output):
        current["cos"], current["sin"] = (v[:, None].numpy() for v in output)

    def finish(module, args, output):
        batch.append(dict(current, head=output[0].numpy()))

    block = model.encoder.block[0]
    with ExitStack() as stack:
        for handle in (
            model.register_forward_pre_hook(start, with_kwargs=True),
            model.instance_norm.register_forward_hook(stats),
            model.input_patch_embedding.register_forward_pre_hook(patches),
            model.frame.mlp.register_forward_pre_hook(frame),
            block.register_forward_pre_hook(attention, with_kwargs=True),
            block.layer[0].self_attention.rope.register_forward_hook(rotation),
            model.output_patch_embedding.register_forward_hook(finish),
        ):
            stack.callback(handle.remove)
        forecast, = pipeline.predict([context])
    return batch, forecast.numpy()


def main(snapshot, output):
    checked_fixtures = list(fixtures())
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_interop_threads(1)
    pipeline = Chronos3Pipeline.from_pretrained(snapshot, device_map="cpu", dtype=torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for name, history, target, _ in checked_fixtures:
            # Left NaNs are missing data. This gives both runtimes the identical
            # sequence length, including all masked patches and rotary positions.
            context = np.pad(history, (pipeline.model_context_length - len(history), 0), constant_values=np.nan)
            runs = []
            for threads in (1, 8):
                torch.set_num_threads(threads)
                calls, forecast = source_call(pipeline, context)
                if forecast.shape != (1, 103, 1024) or not np.isfinite(forecast).all():
                    raise ValueError(f"{name}: invalid source forecast")
                runs.append(calls)
                np.save(output / f"{name}.source-{threads}.npy", forecast)
                print(name, threads, "threads,", len(calls), "calls", flush=True)
            for i, (one, eight) in enumerate(zip(*runs, strict=True)):
                # Only rounding in the neural computation may vary.
                for key in one.keys() - {"head"}:
                    np.testing.assert_array_equal(one[key].view("u4"), eight[key].view("u4"),
                                                  err_msg=f"{name}/{i}/{key}")
                np.testing.assert_array_equal(eight["context"], context if i == 0 else -context)
                np.savez_compressed(output / f"{name}.{i}.npz", **eight, head_one=one["head"])
            metadata = dict(calls=len(calls), horizon=len(target), levels=pipeline.quantiles)
            (output / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.snapshot.resolve(), args.output)

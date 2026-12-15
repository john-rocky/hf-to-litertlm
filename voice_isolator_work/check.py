"""Compare complete waveforms and each emission of a continuous LiteRT stream."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .host import BLOCK, FFT, HOP, RATE, WINDOW, Runner, Stream, audio_array
else:
    from host import BLOCK, FFT, HOP, RATE, WINDOW, Runner, Stream, audio_array


CLIPS = {"sample_14": 516960, "sample_15": 432960}


def magnitude(x):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, FFT // 2, mode="reflect"), FFT)
    return np.abs(np.fft.rfft(frames[::HOP] * WINDOW))


def accepted(precision, max_abs, cosine, stft_relative_l2):
    if not np.isfinite([max_abs, cosine, stft_relative_l2]).all():
        return False
    if precision == "float32":
        return max_abs <= 1e-3 and cosine >= 0.9999 and stft_relative_l2 <= 1e-2
    return precision == "int8" and cosine >= 0.999 and stft_relative_l2 <= 0.05


def score(reference, actual, precision):
    x, y = (audio_array(a).astype(np.float64) for a in (reference, actual))
    if x.shape != y.shape:
        raise ValueError("Waveform length changed")
    norm = np.linalg.norm
    mx = magnitude(x)
    if not norm(x) or not norm(y) or not norm(mx):
        raise ValueError("Undefined waveform or spectral comparison")
    metrics = dict(max_abs=float(np.max(np.abs(y - x))),
                   cosine=float((x @ y) / (norm(x) * norm(y))),
                   stft_relative_l2=float(norm(magnitude(y) - mx) / norm(mx)))
    return dict(metrics, passed=accepted(precision, **metrics))


def compare(runner, x, reference, precision):
    start = perf_counter()
    if runner.streaming:
        session = Stream(runner)
        step = BLOCK * HOP
        parts = [session.push(x[i:i + step]) for i in range(0, len(x), step)]
        parts.append(session.flush())
        y = np.concatenate(parts)
    else:
        y = runner.offline(x)
    elapsed = perf_counter() - start
    result = score(reference, y, precision)
    result.update(samples=len(x), seconds=elapsed)
    if runner.streaming:
        offset = 0
        chunks = []
        for part in parts:
            if len(part):
                row = score(reference[offset:offset + len(part)], part, precision)
                chunks.append(dict(row, offset=offset, samples=len(part)))
                offset += len(part)
        if len(chunks) < 2 or session.frames != len(x) // HOP + 1:
            raise ValueError("Incomplete streaming check")
        result.update(chunks=chunks, frames=session.frames)
    return result, y


def inspect(path, precision):
    from ai_edge_litert import schema_py_generated as fb

    model = fb.Model.GetRootAsModel(path.read_bytes(), 0)
    expected = fb.TensorType.INT8 if precision == "int8" else fb.TensorType.FLOAT32
    count = 0
    ops = fb.BuiltinOperator
    graph = model.Subgraphs(0)
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if code == ops.CUSTOM:
            raise ValueError("Unexpected custom op")
        if code in (ops.FULLY_CONNECTED, ops.DEPTHWISE_CONV_2D):
            if graph.Tensors(op.Inputs(1)).Type() != expected:
                raise ValueError(f"Unexpected weight type for {precision}")
            count += 1
    if not count:
        raise ValueError("Missing dense and depthwise layers")
    return count


def measure(path, directory, precision, name):
    weights = inspect(path, precision)
    runner = Runner(path, threads=4)
    if runner.streaming != (name == "denoiser_realtime"):
        raise ValueError("Wrong graph for checkpoint")
    results = {}
    for clip, samples in CLIPS.items():
        x = np.load(directory / f"{clip}.npy")
        ref = np.load(directory / f"{name}-{clip}.npy")
        if x.shape != (samples,) or ref.shape != x.shape or (clip == "sample_14" and samples < 10 * RATE):
            raise ValueError(f"Incomplete reference for {clip}")
        row, y = compare(runner, x, ref, precision)
        np.save(directory / f"{path.stem}-{clip}.npy", y)
        results[clip] = row
        print(path.name, clip, {k: v for k, v in row.items() if k != "chunks"}, flush=True)
        for chunk in row.get("chunks", []):
            if not chunk["passed"]:
                print("Failed chunk", chunk, flush=True)
    elapsed = sum(r["seconds"] for r in results.values())
    passed = all(item["passed"] for row in results.values() for item in [row, *row.get("chunks", [])])
    return dict(clips=results, passed=passed,
                cpu_ms_per_second=1000 * elapsed * RATE / sum(CLIPS.values()),
                threads=4, dense_and_depthwise=weights, bytes=path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("precision", choices=("float32", "int8"))
    args = parser.parse_args()
    files = {}
    for name in ("denoiser", "denoiser_realtime"):
        path = args.graphs / f"{name}-{args.precision}.tflite"
        files[path.name] = measure(path, args.directory, args.precision, name)
    dest = args.directory / "compare.json"
    dest.write_text(json.dumps(files, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if all(row["passed"] for row in files.values()) else 1)

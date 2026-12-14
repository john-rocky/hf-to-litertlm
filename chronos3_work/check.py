"""Check same-call head values and held-out forecast quality on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chronos3_work.fixtures.reference import fixtures
from chronos3_work.forecast import (
    FUTURE, HORIZON, LEVELS, MEDIAN, PAST, PATCH, TOKENS, combine, decode, head_channels, predict, run_head,
)
from pixai_work.check import inspect
from scripts.chronos3_route import GRAPH_FILES

DECILES = np.arange(1, 10) / 10
DECILE_ROWS = [LEVELS.index(q) for q in DECILES]
WINDOWS = ("H", "64", "1024")
CRITERIA = {
    "head_tensor": "quantile_head", "head_windows": ["H", "64"], "head_absolute_floor": 1e-3, "noise_multiple": 3,
    "noise_window": "64", "wql_deciles": DECILES.tolist(),
    "finite_steps": HORIZON, "f32_mean_wql_relative_tolerance": 0.01, "int8_max_mean_wql_increase": 0.05,
    "int8_max_series_wql_increase": 0.15,
}


HOST_CRITERIA = {**CRITERIA, "f32_max_H_difference_in_source_scales": 1e-3}


def finite_list(values):
    """JSON null identifies a channel with a nonfinite difference in the window."""
    return [float(x) if np.isfinite(x) else None for x in values]


def maxima(actual, source, h):
    """Maximum absolute head error per channel, over signed calls and steps."""
    actual, source = np.asarray(actual), np.asarray(source)
    if (actual.shape != source.shape or actual.ndim != 3 or not actual.shape[0]
            or actual.shape[1:] != (len(LEVELS), HORIZON) or not 1 <= h <= HORIZON
            or actual.dtype != np.float32 or source.dtype != np.float32):
        raise ValueError("expected float32 signed heads [calls, levels, 1024]")
    delta = np.abs(actual.astype(np.float64) - source)
    return {k: finite_list(delta[:, :, :n].max(axis=(0, 2))) for k, n in zip(WINDOWS, (h, 64, HORIZON))}


def quality(forecast, history, target, period):
    if forecast.shape != (1, len(LEVELS), HORIZON) or not np.isfinite(forecast).all():
        raise ValueError("expected a finite forecast for all 103 quantiles and 1024 steps")
    history, target = history.astype(np.float64), target.astype(np.float64)
    denom = np.abs(target).sum()
    naive = np.abs(history[period:] - history[:-period]).mean()
    if not (denom > 0 and naive > 0):
        raise ValueError("WQL and MASE need positive normalizers")
    residual = target - forecast[0, DECILE_ROWS, :len(target)]
    pinball = np.maximum(DECILES[:, None] * residual, (DECILES[:, None] - 1) * residual)
    return dict(wql=float(2 * pinball.sum(axis=1).mean() / denom),
                mase=float(np.abs(target - forecast[0, MEDIAN, :len(target)]).mean() / naive))


def summarize(rows, variant, *, end_to_end=True):
    series = list(rows.values())
    means = {key: {m: float(np.mean([s[key][m] for s in series])) for m in ("wql", "mase")}
             for key in ("source", "actual")}
    ref, actual = means["source"]["wql"], means["actual"]["wql"]
    if variant == "f32":
        tolerance = CRITERIA["f32_mean_wql_relative_tolerance"]
        quality_pass = (1 - tolerance) * ref <= actual <= (1 + tolerance) * ref
    else:
        quality_pass = actual <= (1 + CRITERIA["int8_max_mean_wql_increase"]) * ref
        series_limit = 1 + CRITERIA["int8_max_series_wql_increase"]
        quality_pass &= all(s["actual"]["wql"] <= series_limit * s["source"]["wql"] for s in series)

    def largest(field, window):
        return np.asarray([s[field][window] for s in series], dtype=np.float64).max(axis=0)

    noise = {k: finite_list(largest("noise", k)) for k in WINDOWS}
    diff = {k: finite_list(largest("head_difference", k)) for k in WINDOWS}
    floor = np.asarray(noise[CRITERIA["noise_window"]], dtype=np.float64)
    limit = np.maximum(CRITERIA["head_absolute_floor"], CRITERIA["noise_multiple"] * floor)
    head_pass = all(np.all(np.asarray(diff[k], dtype=np.float64) <= limit) for k in CRITERIA["head_windows"])
    finite_heads = None not in diff["1024"] and None not in noise["1024"]
    passed = finite_heads and quality_pass and (variant != "f32" or head_pass)
    summary = dict(mean=means, noise=noise, head_difference=diff, head_limit=finite_list(limit),
                   head_pass=bool(head_pass) if variant == "f32" else None, quality_pass=bool(quality_pass),
                   finite_heads=finite_heads, passed=bool(passed))
    if end_to_end:
        scaled = {k: finite_list(largest("end_to_end_scaled", k)) for k in ("H", "1024")}
        summary["end_to_end_scaled"] = scaled
        summary["passed"] &= None not in scaled["1024"]
        if variant == "f32":
            scaled_limit = HOST_CRITERIA["f32_max_H_difference_in_source_scales"]
            close = np.all(np.asarray(scaled["H"], dtype=np.float64) <= scaled_limit)
            summary["end_to_end_H_pass"] = bool(close)
            summary["passed"] &= bool(close)
    return summary


def call_signs(history):
    return (1, -1) if np.nanmin(history) != 0 else (1,)


def score_series(check, name, history, target, period, get_head, *, host_forecast=None):
    """Score a live or dumped raw head against each corresponding signed source call."""
    # All future covariates are missing. Only the time indices survive in
    # the fixed future-patch constant inside the graph.
    future = np.zeros((FUTURE, 3 * PATCH), dtype=np.float32)
    future[:, :PATCH] = np.arange(HORIZON).reshape(FUTURE, PATCH) / 8192
    meta = json.loads((check / f"{name}.json").read_text())
    signs = call_signs(history)
    h = len(target)
    if meta != dict(calls=len(signs), horizon=h, levels=LEVELS):
        raise ValueError(f"{name}: incompatible source reference")
    one, eight, lite = [], [], []
    decoded_source, decoded_lite = [], []
    for i, sign in enumerate(signs):
        with np.load(check / f"{name}.{i}.npz") as record:
            context = record["context"]
            np.testing.assert_array_equal(record["future"], future)
            if context.shape != (PAST * PATCH,) or not np.isnan(context[:-len(history)]).all():
                raise ValueError(f"{name}: unexpected left padding")
            np.testing.assert_array_equal(context[-len(history):], sign * history)
            head = get_head(i, record)
            for dest, raw in ((one, record["head_one"]), (eight, record["head"]), (lite, head)):
                dest.append(head_channels(raw))
            if i == 0:
                source_scale = float(record["stats"][1])
            decoded_source.append(decode(record["head"], record["stats"]))
            decoded_lite.append(decode(head, record["stats"]))
    src = np.load(check / f"{name}.source-8.npy")
    src_one = np.load(check / f"{name}.source-1.npy")
    source_host = combine(history, decoded_source)
    replay = combine(history, decoded_lite)
    actual = replay if host_forecast is None else host_forecast
    row = dict(horizon=h, period=period, context_points=len(history),
               noise=maxima(one, eight, h), head_difference=maxima(lite, eight, h),
               original_noise_H=maxima(src_one, src, h)["H"],
               source=quality(src, history, target, period),
               source_host=quality(source_host, history, target, period),
               decoded_difference_H=maxima(replay, source_host, h)["H"],
               host_decode_difference_H=maxima(source_host, src, h)["H"],
               actual=quality(actual, history, target, period))
    if host_forecast is not None:
        if not np.isfinite(source_scale) or source_scale <= 0:
            raise ValueError(f"{name}: expected a positive finite source scale")
        difference = maxima(actual, src, h)
        row["source_scale"] = source_scale
        row["end_to_end_scaled"] = {k: (np.asarray(difference[k]) / source_scale).tolist() for k in ("H", "1024")}
        row["replay"] = quality(replay, history, target, period)
    return row


def measure_series(interpreter, check, name, history, target, period):
    forecast = predict(interpreter, history)
    return score_series(check, name, history, target, period, lambda i, record: run_head(interpreter, record),
                        host_forecast=forecast)


def graph_interface(interpreter):
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(outputs) != 1:
        raise ValueError(f"expected one forecast graph output, found {len(outputs)}")
    output, = outputs
    shapes = {"patches": (PAST, 3 * PATCH), "frame": (1, 11), "mask": (1, 1, 1, TOKENS),
              "cos": (1, 1, TOKENS, 64), "sin": (1, 1, TOKENS, 64), "length_scale": (1,)}
    if ({t["name"]: tuple(t["shape"]) for t in inputs} != shapes
            or output["name"] != "quantile_head" or tuple(output["shape"]) != (FUTURE, len(LEVELS) * PATCH)
            or any(t["dtype"] != np.float32 for t in [*inputs, output])):
        raise ValueError("unexpected forecast graph interface")
    return inputs, output


def measure(path, check, model, variant, digest, threads):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"{path.name} differs from its lock")
    static = inspect(path)
    count = static["ops"].get("FULLY_CONNECTED", 0)
    quantized = static["direct_int8"].get("FULLY_CONNECTED_direct_int8", 0)
    # Three float32 linear maps each in the input, frame and output embeddings.
    expected_int8 = {"int8": count, "int8-block": count - 9, "f32": 0}[variant]
    if not count or quantized != expected_int8 or static["float32_fc_weights"] != count - expected_int8:
        raise ValueError("unexpected fully connected weight type")
    interpreter = Interpreter(model_path=str(path), num_threads=threads)
    interpreter.allocate_tensors()
    graph_interface(interpreter)
    rows = {}
    for name, history, target, period in fixtures():
        rows[name] = measure_series(interpreter, check, name, history, target, period)
        print(name, "source", rows[name]["source"], variant, rows[name]["actual"], flush=True)
    summary = summarize(rows, variant)
    summary["passed"] &= static["gpu_static_pass"]
    return dict(**static, model=model, variant=variant, sha256=digest,
                levels=LEVELS, criteria=HOST_CRITERIA, series=rows, **summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("variant", choices=("f32", "int8", "int8-block"))
    parser.add_argument("threads", type=int, choices=range(1, 9))
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    path = args.lock.parent / GRAPH_FILES[args.variant]
    check = path.parent / "check"
    row = measure(path, check, lock["source"]["repo"], args.variant,
                  lock["artifacts"][path.name]["sha256"], args.threads)
    (check / f"{args.variant}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if row["passed"] else 1)

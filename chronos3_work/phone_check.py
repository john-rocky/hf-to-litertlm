"""Replay the checked Chronos-3 captures with the Android runner or host interpreter."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import uuid

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from chronos3_work.check import CRITERIA, call_signs, graph_interface, score_series, summarize
from chronos3_work.fixtures.reference import fixtures
from chronos3_work.forecast import run_head


def write_fixtures(check, folder, inputs):
    folder.mkdir()
    ids = {}
    for name, history, _, _ in fixtures():
        for i in range(len(call_signs(history))):
            fixture_id = f"{len(ids):03d}"
            ids[name, i] = fixture_id
            with np.load(check / f"{name}.{i}.npz") as capture:
                for tensor, shape in inputs.items():
                    value = capture[tensor]
                    if value.dtype != np.float32 or value.shape != tuple(shape):
                        raise ValueError(f"{name} call {i}: expected float32 {tensor} {shape}")
                    value.astype("<f4", copy=False).tofile(folder / f"{fixture_id}_{tensor}.f32")
    return ids


def read_tensor(path, shape):
    size = math.prod(shape) * 4
    if path.stat().st_size != size:
        raise ValueError(f"{path}: expected {size} bytes for float32 {shape}")
    return np.fromfile(path, dtype="<f4").reshape(shape)


def run_host(interpreter, root, inputs, ids):
    interpreter.allocate_tensors()
    dumps = root / "out/model0"
    dumps.mkdir(parents=True)
    for fixture_id in ids.values():
        tensors = {name: read_tensor(root / "fx" / f"{fixture_id}_{name}.f32", shape)
                   for name, shape in inputs.items()}
        head = run_head(interpreter, tensors)
        head.astype("<f4", copy=False).tofile(dumps / f"{fixture_id}.f32")


def run_phone(serial, backend, model, root, inputs, count):
    runner = Path(os.environ["FORECAST_RUNNER"]).resolve()
    libs = Path(os.environ["FORECAST_RUNNER_LIBS"]).resolve()
    libraries = [libs / "libLiteRt.so"]
    if backend == "gpu":
        libraries.append(libs / "libLiteRtClGlAccelerator.so")
    for path in [runner, *libraries]:
        if not path.is_file():
            raise FileNotFoundError(path)

    def adb(*args):
        subprocess.run(["adb", "-s", serial, *args], check=True, stdin=subprocess.DEVNULL)

    remote = f"/data/local/tmp/chronos3-{uuid.uuid4().hex}"
    try:
        adb("shell", f"mkdir -p {remote}/libs")
        adb("push", runner, f"{remote}/runner")
        adb("shell", f"chmod 755 {remote}/runner")
        for lib in libraries:
            adb("push", lib, f"{remote}/libs/{lib.name}")
        adb("push", root / "fx", f"{remote}/fx")
        adb("push", model, f"{remote}/m.tflite")
        adb("shell", f"cd {remote} && LD_LIBRARY_PATH={remote}/libs timeout 900 ./runner "
            f"--runtime litert --accel {backend} --libdir {remote}/libs --fixtures {remote}/fx "
            f"--count {count} --inputs {','.join(inputs)} --warmup 1 --rounds 3 "
            f"--out {remote}/out --model {remote}/m.tflite --cpu-threads 4")
        adb("pull", f"{remote}/out", root / "out")
    finally:
        adb("shell", f"rm -rf {remote}")


def score_dumps(check, dumps, ids, shape, variant):
    expected = {dumps / "model0" / f"{fixture_id}.f32" for fixture_id in ids.values()}
    actual = set(dumps.rglob("*.f32"))
    if actual != expected:
        raise ValueError(f"unexpected runner dumps: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")

    rows = {}
    for name, history, target, period in fixtures():
        def get_head(i, record):
            path = dumps / "model0" / f"{ids[name, i]}.f32"
            head = read_tensor(path, shape)
            if not np.isfinite(head).all():
                raise ValueError(f"{path}: nonfinite raw head")
            return head

        rows[name] = score_series(check, name, history, target, period, get_head)
    return dict(series=rows, criteria=CRITERIA, **summarize(rows, variant, end_to_end=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     usage="phone_check.sh SERIAL|--host OUT_DIR [cpu|gpu] [f32|int8]")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serial")
    mode.add_argument("--host", action="store_true")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("backend", choices=("cpu", "gpu"), nargs="?", default="cpu")
    parser.add_argument("variant", choices=("f32", "int8"), nargs="?", default="f32")
    args = parser.parse_args()
    if args.host and args.backend != "cpu":
        parser.error("--host requires the cpu backend")

    model = args.out_dir / f"forecast-{args.variant}.tflite"
    check = args.out_dir / "check"
    report = check / f"phone_{args.variant}_{args.backend}.json"
    result = dict(mode="host" if args.host else "phone", backend=args.backend, variant=args.variant,
                  model=model.name, passed=False)
    check.mkdir(exist_ok=True)
    try:
        interpreter = Interpreter(model_path=str(model), num_threads=8)
        details, output = graph_interface(interpreter)
        inputs = {d["name"]: d["shape"].tolist() for d in details}
        shape = output["shape"].tolist()
        result.update(inputs=inputs, output=dict(name=output["name"], shape=shape))
        with tempfile.TemporaryDirectory(prefix="chronos3-") as scratch:
            root = Path(scratch)
            ids = write_fixtures(check, root / "fx", inputs)
            result["calls"] = len(ids)
            if args.host:
                run_host(interpreter, root, inputs, ids)
            else:
                run_phone(args.serial, args.backend, model, root, inputs, len(ids))
            result.update(score_dumps(check, root / "out", ids, shape, args.variant))
    except (OSError, KeyError, ValueError, RuntimeError, AssertionError, subprocess.CalledProcessError,
            KeyboardInterrupt) as exc:
        result["error"] = str(exc) or type(exc).__name__
        print(result["error"], file=sys.stderr)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{report}: passed={result['passed']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(signal.strsignal(signum))

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupted)
    raise SystemExit(main())

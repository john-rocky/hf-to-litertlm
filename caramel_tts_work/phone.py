"""Prepare the four named float inputs for one flow call and check its velocity."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irodori_tts_work.phone.fixtures import score


def prepare(out, scratch, variant):
    report = json.loads((out / "convert_report.json").read_text())
    model = out / "flow.tflite"
    decisions = report.get("decisions") or {}
    recipe = "float32" if variant == "f32" else variant
    if (report.get("status") != "converted_pass" or decisions.get("task") != "caramel-tts"
            or decisions.get("route") != "caramel_2" or report.get("recipe") != recipe):
        raise SystemExit("The folder must hold a passed Caramel-2 conversion of the selected recipe")
    if not model.is_file():
        raise SystemExit("Missing flow.tflite")
    expected = {"x": (1, 4, 64), "cond": (1, 4, 64), "mu": (1, 2, 1024), "time": (1, 1, 1024)}
    with np.load(out / "check/flow.input.npz") as inputs:
        if set(inputs) != expected.keys():
            raise ValueError("wrong flow input names")
        for name, shape in expected.items():
            value = inputs[name]
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid input {name}")
            value.tofile(scratch / "fx" / f"{name}.raw")
    print(model)


if __name__ == "__main__":
    mode, out, scratch, *args = sys.argv[1:]
    if mode == "prepare":
        prepare(Path(out), Path(scratch), *args)
    elif mode == "score":
        sys.exit(score(Path(out), Path(scratch), *args, graph="flow"))
    else:
        sys.exit(2)

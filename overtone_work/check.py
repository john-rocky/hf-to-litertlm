"""Compare complete unclipped LiteRT and upstream PyTorch restorations on CPU."""
import json
from pathlib import Path
import sys

import numpy as np

from .host import FFT, HOP, Forward, enhance

CLIPS = ("dreams_input.mp3", "get_lucky_input.mp3", "jigsaw_input.mp3",
         "levitating_input.m4a", "take_five_input.mp3")
SEED = 42
HIGH_LIMIT = {"f32": 1e-3, "int8": 0.02}


def high_band(wav):
    padded = np.pad(wav, ((0, 0), (FFT // 2, FFT // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT, axis=-1)[:, ::HOP]
    bins = np.fft.rfft(frames * np.hanning(FFT + 1)[:-1])
    return np.abs(bins[..., 384:])


def accepted(row, precision):
    if not all(np.isfinite(row[k]) for k in ("max_abs", "cosine", "high_rel_l2")):
        return False
    if row["high_rel_l2"] > HIGH_LIMIT[precision]:
        return False
    return precision == "int8" or (row["max_abs"] <= 1e-3 and row["cosine"] >= 0.99999)


def score(ref, actual, precision):
    if (ref.shape != (2, 384000) or actual.shape != ref.shape
            or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (ref, actual))):
        raise ValueError("Expected two finite float32 eight-second stereo arrays")
    a, b = (x.astype(np.float64).ravel() for x in (ref, actual))
    band = high_band(ref)
    norm = np.linalg.norm(band)
    if not norm:
        raise ValueError("Empty high band in the reference")
    cosine = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)) if b.any() else 0.0
    row = dict(max_abs=float(abs(a - b).max()), cosine=float(cosine),
               high_rel_l2=float(np.linalg.norm(high_band(actual) - band) / norm))
    row["passed"] = accepted(row, precision)
    return row


class CheckedForward(Forward):
    """Capture the small network's first two calls in ftfl_once signature order."""

    def __init__(self, path, precision, fixtures=None):
        from mrt3_work.phone.ordinals import input_positions

        super().__init__(path)
        tensors = {d["index"]: d["dtype"] for d in self.runtime.get_tensor_details()}
        weights = {tensors[op["inputs"][1]] for op in self.runtime._get_ops_details()
                   if op["op_name"] in ("CONV_2D", "FULLY_CONNECTED")}
        if weights != {np.float32 if precision == "f32" else np.int8}:
            raise ValueError(f"Unexpected weights for {path.name}: {weights}")
        self.fixtures = fixtures
        if fixtures:
            positions = input_positions(path)
            self.ordinals = {name: positions[d["index"]] for name, d in self.run.get_input_details().items()}
        self.calls = 0

    def __call__(self, x, y, t):
        prediction = super().__call__(x, y, t)
        if self.fixtures and self.calls < 2:
            folder = self.fixtures / f"step{self.calls}"
            folder.mkdir(parents=True)
            values = dict(args_0=x, args_1=y, args_2=t)
            for name, i in self.ordinals.items():
                values[name].astype("<f4", copy=False).tofile(folder / f"{i}.f32")
            prediction.astype("<f4", copy=False).tofile(folder / "linux.f32")
        self.calls += 1
        return prediction


def check(source, dest, variant, recipe_id):
    from overtone import load_audio
    from .export import load_model

    reference = load_model(source, variant)
    check_dir = dest / "check"
    check_dir.mkdir(exist_ok=True)
    precisions = ["f32", "int8"] if recipe_id == "int8" else ["f32"]
    graphs = {}
    rows = {}
    for precision in precisions:
        name = f"overtone-{variant}-{precision}.tflite"
        fixtures = check_dir / "fixtures" if (variant, precision) == ("small", "f32") else None
        graphs[precision] = CheckedForward(dest / name, precision, fixtures)
        rows[name] = {}
    for clip in CLIPS:
        wav = load_audio(source / "samples" / clip)
        ref = reference.enhance(wav, steps=2, solver="euler", seed=SEED)
        for precision, graph in graphs.items():
            name = f"overtone-{variant}-{precision}.tflite"
            actual = enhance(wav, graph, seed=SEED)
            rows[name][clip] = score(ref, actual, precision)
            print(name, clip, rows[name][clip], flush=True)
    return rows


if __name__ == "__main__":
    import torch

    code, source, dest, variant, recipe_id = sys.argv[1:]
    sys.path.insert(0, code)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    result = check(Path(source), Path(dest), variant, recipe_id)
    (Path(dest) / f"{variant}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")

"""Assemble the two warm stage 2 fixtures and run their greedy reference on x86."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mrt3_work.generator_check import GeneratorRunner, OFFSETS, SAMPLE, STYLES, checked_step, condition


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rollout_reference(runner, bundle, check, clip, fixture, steps):
    folder = bundle / "fixtures" / clip
    start = fixture["frame"]
    style_index = STYLES.index(fixture["prompt"])
    with np.load(check / f"style-{style_index}.npz") as archive:
        style = archive["tokens"]
    codes = np.load(check / clip / "codes.npy")
    with np.load(check / clip / f"generator-{style_index}.npz") as archive:
        source = archive["tokens"][start:start + steps]
    if len(source) != steps:
        raise ValueError(f"{clip}: rollout extends past checked frames")
    rows = np.stack([condition(style, row[:8]) for row in codes[start:start + steps]])
    inputs = []
    for spec, detail in zip(fixture["inputs"], runner.inputs, strict=True):
        path = bundle / spec["file"]
        if sha256(path) != spec["sha256"] or spec["name"] != detail["name"]:
            raise ValueError(f"Input fixture mismatch: {path}")
        inputs.append(np.fromfile(path, dtype=spec["dtype"]).reshape(spec["shape"]))
    np.testing.assert_array_equal(rows[0], inputs[0])
    np.testing.assert_array_equal(SAMPLE, inputs[1])
    rows.astype("<i4").tofile(folder / "conditions.i32")
    state = inputs[2:]
    frames = []
    for i, row in enumerate(rows):
        ids, scores, state = checked_step(runner, row, SAMPLE, state)
        np.testing.assert_array_equal(ids.ravel() - OFFSETS, source[i])
        # Last axis is vocabulary. Partition places the two highest logits last.
        top = np.partition(scores.reshape(12, 1024), -2, axis=-1)[:, -2:].astype(np.float64)
        frames.append({"ids": ids.ravel().tolist(), "top2_margins": (top[:, 1] - top[:, 0]).tolist()})
    reference = {"clip": clip, "prompt": fixture["prompt"], "start_frame": start, "steps": frames,
                 "final_state_sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in state]}
    (folder / "rollout.json").write_text(json.dumps(reference, indent=2) + "\n")


def assemble(bundle, fixtures, check, host_replay, steps):
    (bundle / "graphs").mkdir()
    os.link(fixtures / "graphs/generator.tflite", bundle / "graphs/generator.tflite")
    for clip in ("libri1", "vibeace"):
        for side in ("inputs", "outputs"):
            subdir = Path("fixtures", clip, side)
            shutil.copytree(fixtures / subdir, bundle / subdir, copy_function=os.link)
    for name in ("manifest.json", "ATTRIBUTION.md", "LICENSE", "MODEL-CARD.md", "fixture-sources.json"):
        os.link(fixtures / name, bundle / name)
    os.link(host_replay, bundle / "host-replay.json")
    runtime = bundle / "runner"
    runtime.mkdir()
    for name in ("libLiteRt.so", "LICENSE-Apache-2.0", "LICENSE-MIT"):
        os.link(fixtures / "runner" / name, runtime / name)
    shutil.copytree(HERE / "paged", runtime / "paged")
    subprocess.run([runtime / "paged/build.sh", "android", runtime / "ftfl_paged"], check=True)
    for name in ("compare.py", "compare_rollout.py", "run-pixel.sh", "RUN.md"):
        shutil.copy2(HERE / name, bundle / name)
    graph, = json.loads((bundle / "manifest.json").read_text())["graphs"]
    path = bundle / graph["file"]
    digest = sha256(path)
    if digest != graph["sha256"]:
        raise ValueError("Generator digest disagrees with fixture manifest")
    runner = GeneratorRunner(path)
    for clip in ("libri1", "vibeace"):
        rollout_reference(runner, bundle, check, clip, graph["fixtures"][clip], steps)
    with (bundle / "SHA256SUMS").open("w") as sums:
        for entry in sorted(bundle.rglob("*")):
            if entry.is_file() and entry.name != "SHA256SUMS":
                print(digest if entry == path else sha256(entry), " " + str(entry.relative_to(bundle)), file=sums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="checked phone-float16 folder with manifest and Android runtime")
    parser.add_argument("check", type=Path, help="float16 export's check directory")
    parser.add_argument("host_replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("choose a positive step count and a fresh output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        bundle = Path(temp).resolve() / "phone"
        bundle.mkdir()
        assemble(bundle, args.fixtures, args.check, args.host_replay, args.steps)
        bundle.rename(args.output)

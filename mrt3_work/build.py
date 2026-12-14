"""Write the three portable streaming graphs and their starting state."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np

from lower import export as export_step
from quantizer import export as export_quantizer


def build(snapshot, traces, output):
    output.mkdir(parents=True, exist_ok=True)
    for part in ("encoder", "decoder"):
        directory = traces / part
        export_step(directory, output / (part + ".tflite"))
        shutil.copyfile(directory / "initial.npz", output / (part + "-initial.npz"))
    export_quantizer(
        snapshot / "resources/spectrostream/quantizer.safetensors",
        output / "quantizer.tflite",
        np.load(traces / "codebook-norms.npy"),
    )
    work = Path(__file__).resolve().parent
    for name in json.loads((work / "source-sha256.json").read_text()):
        if Path(name).parent == Path("resources/musiccoca"):
            shutil.copyfile(snapshot / name, output / Path(name).name)
    for filename in ("ATTRIBUTION.md", "LICENSE"):
        shutil.copyfile(work / filename, output / filename)
    shutil.copyfile(work / "fixtures/sources.json", output / "fixture-sources.json")
    shutil.copyfile(snapshot / "README.md", output / "MODEL-CARD.md")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))

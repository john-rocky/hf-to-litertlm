"""Write the three portable streaming graphs and their starting state."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np

from lower import export as export_step
from quantizer import export as export_quantizer


def build(snapshot, traces, output, variant="mrt3_base"):
    generation = 2 if variant.startswith("mrt2_") else 3
    output.mkdir(parents=True, exist_ok=True)
    for part in ("encoder", "decoder"):
        directory = traces / part
        export_step(directory, output / (part + ".tflite"), generation)
        shutil.copyfile(directory / "initial.npz", output / (part + "-initial.npz"))
    export_quantizer(
        snapshot / "resources/spectrostream/quantizer.safetensors",
        output / "quantizer.tflite",
        np.load(traces / "codebook-norms.npy"),
        generation,
    )
    work = Path(__file__).resolve().parent
    for name in json.loads((work / "source-sha256.json").read_text()):
        if Path(name).parent == Path("resources/musiccoca"):
            shutil.copyfile(snapshot / name, output / Path(name).name)
    credits = work.parent / "mrt2_work" if generation == 2 else work
    shutil.copyfile(credits / "ATTRIBUTION.md", output / "ATTRIBUTION.md")
    shutil.copyfile(work / "LICENSE", output / "LICENSE")
    shutil.copyfile(work / "fixtures/sources.json", output / "fixture-sources.json")
    shutil.copyfile(snapshot / "README.md", output / "MODEL-CARD.md")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:4]), *sys.argv[4:])

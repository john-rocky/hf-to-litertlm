"""Export the two shipping vision graphs and check their composition on one page."""
from pathlib import Path
import sys

import numpy as np
import torch

import vision_export as vision


def main(out):
    out.mkdir()
    torch.set_num_threads(4)
    result = {}
    names = [name for name, _ in vision.FIXTURES]
    folder = str(out)
    vision.stage_fixtures(folder, result)
    tensors = vision.stage_ref(folder, result, names)
    vision.stage_convert(folder, result, names, vision.uv.Opts(), False, tensors)
    files = [out / (stem + ".tflite") for stem in vision.PARTS.values()]
    enc, adapter = [p.with_stem(p.stem + "_fp16") for p in files]
    for path, dest in zip(files, (enc, adapter)):
        vision.quant_fp16(str(path), str(dest))
    encode, project = vision.Runner(str(enc)), vision.Runner(str(adapter))
    for ref in vision.refs_of(folder, names).values():
        actual = project(encode(ref["img01"]))[0]
        if not np.all(np.isfinite(actual)) or actual.shape != ref["out32"].shape:
            raise ValueError("invalid fp16 vision output")
        print("fp16 vision", vision.metrics(actual, ref["out32"]), flush=True)
    for path in files:
        path.unlink()


if __name__ == "__main__":
    with torch.no_grad():
        main(Path(sys.argv[1]))

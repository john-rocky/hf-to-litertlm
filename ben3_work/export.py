"""Export the author's two output heads with normalization in the graph."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import litert_torch
import torch


class FixedRotary(torch.nn.Module):
    """Evaluation tables depend only on grid size, dtype and device."""

    def __init__(self, rotary, pixels):
        super().__init__()
        cos, sin = rotary(pixels)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, pixels):
        return self.cos, self.sin


class GlobalMean(torch.nn.Module):
    def forward(self, features):
        return features.mean(dim=(-2, -1), keepdim=True)


class Hypotheses(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.model = source.model
        self.register_buffer("mean", source._imagenet_mean)
        self.register_buffer("std", source._imagenet_std)

    def forward(self, pixels):
        mask_logits, scores = self.model((pixels - self.mean) / self.std)
        return {"masks": mask_logits.sigmoid(), "logits": scores}


def check_rewrites(model, fixtures, output):
    import numpy as np
    from check import PHOTOS, SHAPE

    rows = []
    for name in PHOTOS:
        stem = Path(name).stem
        pixels = np.fromfile(fixtures / "inputs" / f"{stem}.f32", "<f4").reshape(SHAPE)
        reference = fixtures / "reference" / stem
        masks = np.fromfile(reference / "masks.f32", "<f4").reshape(SHAPE)
        logits = np.fromfile(reference / "logits.f32", "<f4").reshape(1, 3)
        result = model(torch.from_numpy(pixels))
        errors = np.abs(result["masks"].numpy() - masks).max(axis=(0, 2, 3))
        score_error = float(np.abs(result["logits"].numpy() - logits).max())
        rows.append(dict(photo=stem, map_max_abs=errors.tolist(), logits_max_abs=score_error))
        if not ((errors == 0).all() and score_error == 0):
            raise ValueError(f"PyTorch rewrite differs on {stem}: {rows[-1]}")
    output.write_text(json.dumps(rows, indent=2) + "\n")


def export(snapshot, output, fixtures=None, proof=None, upsample="transpose"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ben3_work.gpu_graph import rewrite

    sys.path.insert(0, str(snapshot))
    from ben3 import BEN3

    source = BEN3(str(snapshot / "ben3.safetensors"), device="cpu", use_fp16=False)
    with torch.inference_mode():
        model = Hypotheses(source).eval()
        pixels = torch.zeros(1, 3, 1024, 1024)
        model.model.encoder.rope_embeddings = FixedRotary(model.model.encoder.rope_embeddings, pixels)
        model.model.seg_head.classifier_head[0] = GlobalMean()
        if fixtures is not None:
            check_rewrites(model, fixtures, proof)
        with TemporaryDirectory(dir=output.parent) as scratch:
            traced = Path(scratch) / "traced.tflite"
            litert_torch.convert(model, sample_kwargs={"pixels": pixels}).export(str(traced))
            rewrite(traced, output, upsample=upsample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fixtures", type=Path, nargs="?")
    parser.add_argument("proof", type=Path, nargs="?")
    parser.add_argument("--upsample", choices=("transpose", "subpixel"), default="transpose")
    export(**vars(parser.parse_args()))

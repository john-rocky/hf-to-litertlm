# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "transformers==5.14.1", "torch==2.13.0", "torchvision==0.28.0",
#   "numpy==2.5.4", "pillow==13.0.0", "scipy==1.18.1",
# ]
# [tool.uv.sources]
# torch = { index = "cpu" }
# torchvision = { index = "cpu" }
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Capture independent, full-model CPU references from a local SAM 3 snapshot."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor
from contract import PAIRS


def save(path, tensors):
    np.savez(path, **{key: np.asarray(value) for key, value in tensors.items()})


@torch.inference_mode()
def capture(snapshot, fixtures, dest):
    dest.mkdir(parents=True, exist_ok=True)
    model, loading = Sam3Model.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, output_loading_info=True
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise RuntimeError(f"Detector loading failed: {key}={loading[key]}")
    model.eval()
    processor = Sam3Processor.from_pretrained(snapshot, local_files_only=True)
    for name, present, absent in PAIRS:
        image = Image.open(fixtures / f"{name}.png").convert("RGB")
        for phrase in (present, absent):
            folder = dest / f"{name}-{phrase.replace(' ', '-')}"
            folder.mkdir(exist_ok=True)
            inputs = processor(images=image, text=phrase, return_tensors="pt")
            save(folder / "inputs.npz", inputs)
            outputs = model(**inputs)
            save(folder / "raw.npz", outputs)
            result = processor.post_process_instance_segmentation(outputs, target_sizes=[image.size[::-1]])[0]
            save(folder / "instances.npz", result)
            print(json.dumps(dict(image=name, phrase=phrase, scores=result["scores"].tolist())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "fixtures", "dest"):
        parser.add_argument(name, type=Path)
    capture(**vars(parser.parse_args()))

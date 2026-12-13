"""Run in the source environment (PEP 723 dependencies below)."""
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "transformers==4.57.6", "timm==1.0.27", "torch==2.13.0", "torchvision==0.28.0",
#   "numpy==2.5.5", "pillow==13.0.0", "safetensors==0.8.0",
# ]
# ///
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF
from transformers import pipeline

FIXTURES = Path(__file__).parent


def main(snapshot, out):
    torch.set_num_interop_threads(1)
    tagger = pipeline("tagger", model=str(snapshot), image_processor=str(snapshot),
                      trust_remote_code=True, device=-1, dtype=torch.float32)
    # Recover the exact host/graph boundary from the pinned processor.
    from importlib import import_module
    rescale_pad = import_module(type(tagger.image_processor).__module__).rescale_pad
    out.mkdir(parents=True, exist_ok=True)
    tags = {}
    logits = []
    handle = tagger.model.register_forward_hook(lambda module, args, y: logits.append(y.detach()))
    try:
        with torch.inference_mode():
            for path in sorted(FIXTURES.glob("*.png")):
                with Image.open(path) as image:
                    tags[path.stem] = tagger(image)["results"]
                    frame = image.convert("RGBA")
                    rgb = Image.alpha_composite(Image.new("RGBA", frame.size, "white"), frame).convert("RGB")
                    pixels = rescale_pad(TF.to_tensor(rgb), 1008)
                    expected = tagger.preprocess(image)["model_input"]
                    assert torch.equal((pixels[None] - 0.5) / 0.5, expected)
                np.savez_compressed(out / (path.stem + ".input.npz"), pixels=pixels.permute(1, 2, 0)[None].numpy())
                raw = logits.pop()
                if raw.dtype != torch.float32 or raw.shape != (1, 30877) or not torch.isfinite(raw).all():
                    raise ValueError(f"{path.name}: expected finite float32 source logits")
                np.save(out / (path.stem + ".sigmoid.npy"), raw.sigmoid()[0].numpy())
                print(path.name, flush=True)
    finally:
        handle.remove()
    (out / "tags.json").write_text(json.dumps(tags, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.snapshot.resolve(), args.out)

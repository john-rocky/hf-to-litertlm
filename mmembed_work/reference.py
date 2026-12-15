"""CPU reproduction of the pinned card and the 16 x 8 retrieval fixture."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer


def frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        result = []
        for index in np.linspace(0, count - 1, 16).round().astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not read frame {index} of {path}")
            result.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return result
    finally:
        capture.release()


@torch.inference_mode()
def reference(root, assets, out):
    options = dict(trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(root, dtype=torch.float32, **options).eval().cpu()
    tokenizer = AutoTokenizer.from_pretrained(root, **options)
    processor = AutoImageProcessor.from_pretrained(root, **options)
    texts = Path(__file__).with_name("texts.txt").read_text().splitlines()
    tokens = tokenizer(texts, padding=True, return_tensors="pt")
    text = model.get_text_features(tokens.input_ids, tokens.attention_mask)
    images = [Image.open(assets / f"images/image_{i:02}.jpg").convert("RGB") for i in range(8)]
    pixels = processor(images)["pixel_values"]
    print([list(p.shape) for p in pixels], flush=True)
    image = model.get_image_features(pixels)
    np.savez(out / "reference.npz", text=text.numpy(), image=image.numpy(),
             ids=tokens.input_ids.numpy(), **{f"pixels{i}": p.numpy() for i, p in enumerate(pixels)})
    print(image[:2] @ text[:3].T, flush=True)
    small = AutoImageProcessor.from_pretrained(root, size=224, **options)
    clip = torch.stack(small(frames(assets / "videos/video_02.mp4"))["pixel_values"])
    video = model.get_video_features([clip])
    scores = torch.cat([image[:2], video]) @ text[:3].T
    print(scores)
    np.testing.assert_allclose(scores.numpy(), [[.1953, .1275, .1447], [.1071, .2144, .1063],
                                                [.1495, .1446, .3000]], atol=5e-5, rtol=0)
    (out / "card.json").write_text(json.dumps(scores.tolist(), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference(args.snapshot.resolve(), args.assets, args.out)

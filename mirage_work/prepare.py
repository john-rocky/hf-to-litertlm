"""Prepare RGB data and the Pillow letterbox for the Android CPU runner."""
import argparse
from pathlib import Path
import struct

from PIL import Image, ImageOps
if __package__:
    from .run import letterbox
else:
    from run import letterbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    pixels, _, size = letterbox(image)
    with args.output.open("wb") as f:
        f.write(struct.pack("<4I", *image.size, *size))
        f.write(pixels.astype("<f4").tobytes())
        f.write(image.tobytes())


if __name__ == "__main__":
    main()

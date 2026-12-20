"""Read just the three calibration and evaluation JPEGs from a pinned COCO val2017 mirror."""
import io
import zipfile

ARCHIVE = ("datasets/pcuenq/coco-2017-mirror@a4cd8b69bd45a35e9a0a9c8692f3a7f4f23321fe"
           "/val2017.zip")
IMAGES = {"cats_512.png": "000000039769", "kitchen1_512.png": "000000397133",
          "kitchen2_512.png": "000000037777"}
PROMPTS = ["What is in this image?", "Describe the main colors in this image.", "Where is this scene?"]


def reference_image(path, size):
    """The oracle's forced RGB stretch, in (width, height) order."""
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    return image


def comparison_fixtures(originals, output, size):
    """Keep calibration files intact. Reuse the stock directory when every size matches."""
    from PIL import Image

    for name in IMAGES:
        with Image.open(originals / name) as image:
            if image.size != size:
                break
    else:
        return originals

    output.mkdir(exist_ok=True)
    for name in IMAGES:
        image = reference_image(originals / name, size)
        path = output / name
        image.save(path, format="PNG")
        with Image.open(path) as decoded:
            if decoded.mode != "RGB" or decoded.size != size or decoded.tobytes() != image.tobytes():
                raise ValueError(f"{path} does not preserve the reference RGB pixels at {size}")
    return output


def fetch(directory):
    from huggingface_hub import HfFileSystem
    from PIL import Image

    with HfFileSystem().open(ARCHIVE, "rb", block_size=262144) as stream, zipfile.ZipFile(stream) as archive:
        for name, image_id in IMAGES.items():
            with Image.open(io.BytesIO(archive.read(f"val2017/{image_id}.jpg"))) as image:
                image.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC).save(directory / name)


def prepare(directory):
    import httpx

    directory.mkdir()
    try:
        fetch(directory)
    except (httpx.HTTPError, ConnectionError, TimeoutError) as exc:
        response = getattr(exc, "response", None)
        if response is not None and response.status_code < 500 and response.status_code not in (408, 429):
            raise
        print(f"retrying fixture fetch after {exc}", flush=True)
        fetch(directory)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from hub_retry import run_cli

    sys.exit(run_cli(prepare, Path(sys.argv[1])))

"""Read just the three calibration and evaluation JPEGs from a pinned COCO val2017 mirror."""
import io
import zipfile

ARCHIVE = ("datasets/pcuenq/coco-2017-mirror@a4cd8b69bd45a35e9a0a9c8692f3a7f4f23321fe"
           "/val2017.zip")
IMAGES = {"cats_512.png": "000000039769", "kitchen1_512.png": "000000397133",
          "kitchen2_512.png": "000000037777"}
PROMPTS = ["What is in this image?", "Describe the main colors in this image.", "Where is this scene?"]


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

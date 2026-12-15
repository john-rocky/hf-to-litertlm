"""Convert verified tensor data only. No checkpoint Python is imported."""
from pathlib import Path
import shutil
import sys

from .decoder import export_decoder
from .vision import export_vision


def build(source, folder, recipe):
    export_vision(source, folder, recipe == "int8")
    export_decoder(source, folder, recipe == "int8")
    for name in ("LICENSE", "tokenizer.json", "generation_config.json", "preprocessor_config.json"):
        shutil.copyfile(source / name, folder / name)
    shutil.copyfile(Path(__file__).with_name("ATTRIBUTION.md"), folder / "ATTRIBUTION.md")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

"""End to end on a public model, when FASTER_TFLITE_PUBLIC_MODEL names a copy of LiteRT's MobileNet V2:

https://raw.githubusercontent.com/google-ai-edge/LiteRT/main/litert/test/testdata/mobilenet_v2_1.0_224.tflite
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from faster_tflite.cli import main


def test_public_mobilenet_v2(tmp_path):
    path = os.environ.get("FASTER_TFLITE_PUBLIC_MODEL")
    if not path:
        pytest.skip("set FASTER_TFLITE_PUBLIC_MODEL to a copy of MobileNet V2 (the address is at the head of this file)")
    model = Path(path)
    with model.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "9f3bc29e38e90842a852bfed957dbf5e36f2d97a91dd17736b1e5c0aca8d3303"
        )
    cases = []
    for seed in range(3):
        case = tmp_path / f"case-{seed}.npz"
        image = np.random.default_rng(seed).uniform(-1, 1, (1, 224, 224, 3)).astype(np.float32)
        np.savez(case, input=image)
        cases.append(str(case))
    half = str(tmp_path / "half.tflite")
    int8 = str(tmp_path / "int8.tflite")
    report = str(tmp_path / "timing.json")
    assert main(["look", path, "--inputs", *cases]) == 0
    assert main(["half", path, half]) == 0
    assert main(["int8", path, int8, "--ops", "FULLY_CONNECTED,CONV_2D"]) == 0
    assert main(["check", path, half, "--inputs", *cases]) == 1
    assert main(["check", path, half, "--inputs", *cases, "--min-db", "30"]) == 0
    assert main(["check", path, int8, "--inputs", *cases]) == 1
    assert main(["time", path, half, int8, "--inputs", *cases, "--rounds", "6", "--output", report]) == 0
    assert json.loads(Path(report).read_text())["rounds"] == 6

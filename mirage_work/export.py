"""Export from verified float32 Mirage tensors. No checkpoint code is executed."""
import json
from pathlib import Path
import shutil
import struct
import sys

import numpy as np
from safetensors.numpy import load_file

from .decoder import cross, decode
from .vision import reader, vision


def labels(data):
    alphabet = "".join(map(chr, np.frombuffer(data[:1224], "<f4").astype(int)))
    count, _, eos, bos, _ = struct.unpack_from("<5I", data, 1280)
    offset = 1280 + 24
    pieces, byte_ids = [], {}
    for i in range(count):
        _, kind, length = struct.unpack_from("<fBH", data, offset)
        offset += 7
        piece = data[offset:offset+length].decode("utf-8")
        if kind == 4:
            byte_ids[i] = int(piece[3:5], 16)
        pieces.append(piece.replace("▁", " "))
        offset += length
    assert len(alphabet) == 306 and count == 8203 and (bos, eos) == (2, 1)
    return dict(alphabet=alphabet, pieces=pieces, byte_ids=byte_ids)


def build(source, folder, recipe):
    weights = load_file(source / "mirage.safetensors")
    folder.mkdir(parents=True, exist_ok=True)
    int8 = recipe == "int8"
    vision(weights, folder / "vision.tflite")
    reader(weights, folder / "reader.tflite", int8)
    cross(weights, folder / "cross.tflite")
    decode(weights, folder / "decode.tflite")
    tables = np.stack([weights[f"engrams_{i}/embedding"] for i in range(2)])
    if int8:
        groups = tables.reshape(*tables.shape[:-1], 2, 64)
        scales = np.maximum(np.abs(groups).max(-1) / 127, 1e-12)
        tables = np.rint(groups / scales[..., None]).astype("i1").reshape(tables.shape)
        np.save(folder / "scales.npy", scales)
    np.save(folder / "engrams.npy", tables)
    vocab = labels((source / "labels.bin").read_bytes())
    (folder / "alphabet.txt").write_text("\n".join(vocab["alphabet"]) + "\n", encoding="utf-8")
    (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    for name in ("run.py", "ATTRIBUTION.md"):
        shutil.copyfile(Path(__file__).with_name(name), folder / name)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "LICENSE", folder / "LICENSE")
    shutil.copyfile(source / "config.json", folder / "config.json")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

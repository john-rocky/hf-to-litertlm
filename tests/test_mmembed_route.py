"""Exercise the Clipstral route and real small LiteRT graphs without downloads."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from ai_edge_litert.interpreter import Interpreter
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert
import mmembed_route as route
import mmembed_writer as mm
from mmembed_work.host import image_input, text_input


def invoke(out, *args):
    with patch.object(sys, "argv", ["convert.py", route.MODEL, "--out", str(out), *args]), \
            patch.object(convert, "_REPORT", None), pytest.raises(SystemExit) as stop:
        convert.main()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("flag,value,reason", [
    ("--revision", "main", "mmembed_source"),
    ("--recipe", "int4", "mmembed_precision"),
    ("--recipe", "gpu", "mmembed_precision"),
])
def test_pin_and_recipe_before_fetch(tmp_path, flag, value, reason):
    with patch("huggingface_hub.snapshot_download") as fetch:
        code, report = invoke(tmp_path, "--task", route.TASK, flag, value, "--check")
    fetch.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == reason


def test_anonymous_preflight_and_modified_source(tmp_path, monkeypatch):
    monkeypatch.delenv("MMEMBED_SNAPSHOT", raising=False)
    names = ["LICENSE", "config.json", "preprocessor_config.json"]
    hashes = {}
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
        hashes[name] = hashlib.sha256(name.encode()).hexdigest()
    (tmp_path / "source.json").write_text(json.dumps(hashes))
    monkeypatch.setattr(route, "WORK", tmp_path)
    with patch("huggingface_hub.snapshot_download", return_value=tmp_path) as fetch:
        code, report = invoke(tmp_path / "check", "--check")
        fetch.assert_called_once_with(route.MODEL, revision=route.PIN, allow_patterns=names, token=False)
    assert code == 0 and report["revision"] == route.PIN
    assert report["recipe"] == "float32" and report["decisions"]["task"] == route.TASK
    (tmp_path / "config.json").write_text("changed")
    monkeypatch.setenv("MMEMBED_SNAPSHOT", str(tmp_path))
    code, report = invoke(tmp_path / "bad", "--recipe", "int8", "--check")
    assert code == 2 and report["refusal"]["reason"] == "mmembed_digest"


def test_prefix_and_capacity():
    tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1, *map(ord, text), 2]))
    row = text_input(tokenizer, "hi")["input_ids"]
    assert row.shape == (1, 64) and row.dtype == np.int32
    assert row[0, :5].tolist() == [1, 104, 105, 2, 11]
    assert text_input(tokenizer, "a"*62)["input_ids"][0, -1] == 2
    with pytest.raises(ValueError, match="64"):
        text_input(tokenizer, "a"*63)


def test_keep_ratio_rounding():
    pytest.importorskip("cv2")
    from PIL import Image
    case = image_input(Image.new("RGB", (900, 200), "white"))
    mask = case["valid"][0, :, :, 0]
    assert mask.sum() == 4 * 16 and mask[:4].all()
    assert not case["pixel_values"][0, 112:].any()
    np.testing.assert_allclose(case["pixel_values"][0, 0, 0], [1.9303, 2.0749, 2.1459], atol=1e-4)


def run(writer, path, **kwargs):
    writer.save(path)
    runtime = Interpreter(model_path=str(path))
    return runtime.get_signature_runner()(**kwargs)["embedding"]


@pytest.mark.parametrize("recipe", ["float32", "int8"])
def test_lookup_first_eos_and_dynamic_fc(tmp_path, recipe):
    rng = torch.Generator().manual_seed(2026)
    table, proj = torch.randn(32, 16, generator=rng), torch.randn(12, 16, generator=rng)
    src = tmp_path / "source.safetensors"
    save_file({"text_model.embed_tokens.weight": table, "proj.weight": proj}, src)
    with safe_open(src, framework="pt") as weights:
        writer = mm.DualWriter(weights, recipe)
        g = mm.Tower(writer, "embed_6")
        ids = g.tensor([1, 6], mm.INT, "ids")
        rows = g.lookup(g.reshape(ids, 6))
        index = g.first_eos(g.eos_mask(ids))
        token = g.op("GATHER", [rows, index], [1, 16], "Gather", axis=0)
        # Gather from a different table to distinguish the two EOS positions.
        positions = g.const(np.arange(6*16, dtype=np.float32).reshape(6, 16))
        offset = g.op("GATHER", [positions, index], [1, 16], "Gather", axis=0)
        g.signature_io({"ids": ids}, g.project(g.add(token, offset), "proj"))
        result = run(writer, tmp_path / "tiny.tflite", ids=np.array([[1, 7, 2, 8, 2, 11]], np.int32))
        expected = torch.nn.functional.normalize((table[2] + torch.arange(32, 48)) @ proj.T, dim=0)
        np.testing.assert_allclose(result[0], expected.numpy(), atol=1e-6 if recipe == "float32" else .015)
        if recipe == "int8":
            fc = next(op for op in g.graph.operators if op.builtinOptionsType == mm.fb.BuiltinOptions.FullyConnectedOptions)
            weight = g.graph.tensors[fc.inputs[1]]
            assert weight.type == mm.fb.TensorType.INT8 and len(weight.quantization.scale) == 12


def test_rotary_and_patch_order(tmp_path):
    grid, width = 4, 8
    x = torch.arange(16*width).float().reshape(16, 1, width)
    phase = mm.angles(16, width, 1e4, grid)
    np.testing.assert_allclose(phase[6], [1, .01, .2, .002], rtol=1e-6)
    writer = mm.DualWriter(None, "float32")
    g = mm.Tower(writer, "vision")
    data = g.tensor(x.shape, mm.FLOAT, "patches")
    rotated = g.rotate(data, g.const(np.cos(phase)[None, :, None]), g.const(np.sin(phase)[None, :, None]))
    g.signature_io({"patches": data}, g.merge(rotated, grid, width))
    got = run(writer, tmp_path / "grid.tflite", patches=x.numpy())
    z = torch.view_as_complex(x.reshape(16, 4, 2)) * torch.exp(1j * torch.tensor(phase))
    raster = torch.cat([z.real, z.imag], dim=1).T.reshape(1, width, grid, grid)
    expected = torch.nn.functional.unfold(raster, 2, stride=2)[0].T
    np.testing.assert_allclose(got, expected.numpy(), atol=2e-5)

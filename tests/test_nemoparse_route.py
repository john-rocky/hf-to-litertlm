"""No downloads. Exercise dispatch, image coordinates, KV reuse and real tiny LiteRT ops."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import convert
import nemoparse_route as route
from nemoparse_work import run
from nemoparse_work.check import score
from nemoparse_work.graph import Graph


def invoke(out, *args):
    with patch.object(sys, "argv", [str(ROOT / "scripts" / "convert.py"), *args, "--out", str(out)]), \
            patch.object(convert, "_REPORT", None), pytest.raises(SystemExit) as stop:
        convert.main()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("args,reason", [
    (["other/model", "--task", "document"], "nemoparse_source"),
    ([route.MODEL, "--revision", "main"], "nemoparse_source"),
    ([route.MODEL, "--int4"], "nemoparse_precision"),
    ([route.MODEL, "--smoke"], "nemoparse_check"),
])
def test_refuse_before_fetch(tmp_path, args, reason):
    with patch("huggingface_hub.snapshot_download") as fetch:
        code, report = invoke(tmp_path, *args)
    fetch.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == reason


def test_pinned_preflight(tmp_path, monkeypatch):
    monkeypatch.delenv("NEMOPARSE_SNAPSHOT", raising=False)
    for name in ("config.json", "LICENSE"):
        (tmp_path / name).write_text("test")
        monkeypatch.setitem(route.HASHES, name, convert.sha256_file(tmp_path / name))
    with patch("huggingface_hub.snapshot_download", return_value=tmp_path) as fetch:
        code, report = invoke(tmp_path, route.MODEL, "--check")
        fetch.assert_called_once_with(route.MODEL, revision=route.PIN, allow_patterns=["config.json", "LICENSE"],
                                      token=False)
    assert code == 0 and report["recipe"] == "float32"
    assert report["revision"] == route.PIN and report["decisions"]["task"] == "document"
    monkeypatch.setenv("NEMOPARSE_SNAPSHOT", str(tmp_path))
    (tmp_path / "LICENSE").write_text("changed")
    code, report = invoke(tmp_path, route.MODEL, "--task", "document", "--recipe", "int8")
    assert code == 2 and report["refusal"]["reason"] == "nemoparse_digest"


def test_page_padding_and_original_coordinates():
    assert run.geometry(512, 512) == (512, 512, 256, 384)
    assert run.geometry(4096, 2048) == (1024, 512, 0, 384)
    assert run.geometry(256, 2560) == (128, 1280, 448, 0)
    image = Image.new("RGB", (512, 512), "black")
    x = run.pixels(image)
    assert x.shape == (1, 3, 1280, 1024) and x.dtype == np.float32
    assert np.all(x[0, :, 383, 256] > 0) and np.all(x[0, :, 384, 256] < 0)
    blocks = run.parse("<x_0.25><y_0.3>a\nb<x_0.5><y_1><class_Inline-formula>", image.size)
    assert blocks == [dict(label="Formula", text="a\nb", box=[0, 0, 256, 512])]


def test_reordered_lines_and_missing_box():
    ref = dict(ids=[1], text="one\ntwo", blocks=[dict(label="Text", box=[1, 1, 3, 3])])
    hyp = dict(ref, eos=True, text="two\none")
    metrics = score(ref, hyp)
    assert metrics["box_iou"] == 1 and not metrics["line_order"] and metrics["cer"] > 0
    assert score(ref, dict(hyp, blocks=[]))["box_iou"] == 0
    spaced = score(ref, dict(hyp, text="o ne\ntwo"))
    assert spaced["cer"] > 0 and spaced["line_order"]


@pytest.mark.parametrize("quantized", [False, True])
def test_weight_storage_and_attention(tmp_path, quantized):
    rng = np.random.default_rng(1)
    w = rng.normal(size=(4, 3)).astype("f")
    x = rng.normal(size=(5, 3)).astype("f")
    graph = Graph(None, quantized)
    y = graph.linear(graph.input("x", [5, 3]), "", graph.matrix(w), bias=False)
    q = graph.reshape(y, 1, 5, 4)
    path = tmp_path / "tiny.tflite"
    graph.write(path, graph.attention(q, q, q))
    actual, = run.apply(path, x, 1)
    if quantized:
        scale = np.max(np.abs(w), axis=1, keepdims=True) / 127
        w = np.rint(w / scale) * scale
    projected = x @ w.T
    scores = np.exp(projected @ projected.T / 2)
    np.testing.assert_allclose(actual[0], (scores / scores.sum(1, keepdims=True)) @ projected, atol=2e-6)


def test_decode_keeps_cross_cache_and_advances_self(monkeypatch, tmp_path):
    names = ["token", "mask"] + [f"{kind}_{i}_{key}" for i in range(10)
                                 for kind in ("self", "cross") for key in ("k", "v")]
    tensors = {name: np.empty((1, 3, 1)) for name in names if name.startswith("self_")}
    tensors["mask"] = np.empty((1, 1, 4))
    calls = []

    class Step:
        def get_input_details(self):
            return [{"name": name, "index": name} for name in names]

        def get_output_details(self):
            return [{"index": i} for i in range(21)]

        def tensor(self, key):
            return lambda: tensors[key]

        def set_tensor(self, key, value):
            if key.startswith("cross_"):
                assert key not in tensors
            tensors[key] = value

        def invoke(self):
            pos = len(calls)
            calls.append(tensors["token"].item())
            assert tensors["cross_9_v"] == 19
            assert tensors["mask"].reshape(-1).tolist() == [0] * pos + [-1e9] * (3-pos) + [0]
            assert tensors["self_9_v"].reshape(-1).tolist() == list(range(20, 20 + pos)) + [0] * (3-pos)
            for i in range(1, 21):
                tensors[i] = np.full((1, 1, 1), pos + i)

        def get_tensor(self, index):
            return np.array([[0, 0, 9, 10, 0, 0]], dtype="f") if len(calls) == 2 else np.array([[0, 0, 10, 0]])

    monkeypatch.setattr(run, "apply", lambda *args: list(range(20)))
    monkeypatch.setattr(run, "load", lambda *args: Step())
    assert run.generate(tmp_path, None, 1, [2, 0]) == [2, 0, 3, 2]
    assert calls == [2, 0, 3]

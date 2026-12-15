"""Download-free checks of dispatch, host semantics and resizable LiteRT graphs."""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from ai_edge_litert.interpreter import Interpreter
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "asr"))
import asr_route as route
import convert
import granite_nar as host
import granite_nar_writer as writer
from check_granite_nar import compare


def invoke(out, *args):
    argv = ["convert.py", route.NAR_MODEL, "--out", str(out), "--check", *args]
    with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), pytest.raises(SystemExit) as stop:
        convert.main()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("flag,value,reason", [
    ("--revision", "main", "nar_source"),
    ("--recipe", "gpu", "asr_recipe"),
    ("--recipe", "int8-wo", "asr_recipe"),
])
def test_pin_and_recipe(tmp_path, flag, value, reason):
    with patch("huggingface_hub.snapshot_download") as fetch:
        code, report = invoke(tmp_path, flag, value)
    fetch.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == reason


@pytest.mark.parametrize("args,recipe", [
    ([], "int8"), (["--task", "asr", "--int4"], "int4"), (["--recipe", "float32"], "float32"),
])
def test_anonymous_preflight_only_reads_pinned_data(tmp_path, args, recipe):
    names = ["config.json", "preprocessor_config.json", "README.md"]
    assert not any(name.endswith(".py") for name in route.NAR_SOURCE)
    digests = {}
    for name in names:
        (tmp_path / name).write_text(name)
        digests[name] = hashlib.sha256(name.encode()).hexdigest()
    with patch.object(route, "NAR_SOURCE", digests), patch(
            "huggingface_hub.snapshot_download", return_value=tmp_path) as fetch:
        code, report = invoke(tmp_path / "out", *args)
        fetch.assert_called_once_with(route.NAR_MODEL, revision=route.NAR_PIN, allow_patterns=names, token=False)
        assert code == 0 and report["revision"] == route.NAR_PIN
        assert report["recipe"] == recipe and report["decisions"]["task"] == "asr"
        (tmp_path / "config.json").write_text("changed")
        code, report = invoke(tmp_path / "bad", *args)
        assert code == 2 and report["refusal"]["reason"] == "nar_digest"


def test_ctc_blank_separates_repeats_and_short_drafts():
    blank = host.BLANK
    logits = np.zeros((7, blank + 1), np.float32)
    logits[np.arange(7), [blank, 0, 0, blank, 0, 5, blank]] = 1
    ids = host.collapse(logits)
    assert ids.tolist() == [0, 0, 5]
    assert host.slots(ids).tolist() == [blank, 0, blank, 0, blank, 5, blank, blank]
    assert host.slots([]).tolist() == [blank] * 8
    assert host.slots([1, 2, 3, 4]).tolist() == [blank, 1, blank, 2, blank, 3, blank, 4, blank]


def test_features_and_padding():
    for length in (319, 480001):
        with pytest.raises(ValueError):
            host.features(np.zeros(length, np.float32))
    f = host.features(np.zeros(320 * 201 + 319, np.float32))
    assert f.shape == (201, 160) and np.all(f == -1.5)
    for block, n in [(15, 210), (200, 400)]:
        x, valid = host.padded(f, block)
        assert x.shape == (n, 160) and np.all(x[201:] == 0)
        assert valid[:, 0].tolist() == [1] * 201 + [0] * (n - 201)
        assert len(host.padded(x, block)[0]) == n


def test_skip_unaligned_tensors_even_at_equal_length():
    ref = dict(draft=np.array([1, 2]), logits=np.zeros((8, 2)), preds=np.array([1]))
    report = compare(dict(ref, draft=np.array([1, 3])), ref)
    assert report == {"same_draft": False, "same_tokens": True, "max_abs": {}}


@pytest.mark.parametrize("recipe,tolerance", [("float32", 1e-5), ("int8", 0.05), ("int4", 0.4)])
def test_real_dynamic_projection(tmp_path, recipe, tolerance):
    # One constant and two time lengths. Exercise row/block quantization and dynamic slicing.
    gen = torch.Generator().manual_seed(4)
    weights = torch.randn(64, 64, generator=gen) / 8
    weights[0] = 0
    name = "language_model.model.layers.0.proj"
    save_file({name + ".weight": weights}, tmp_path / "tiny.safetensors")
    with safe_open(tmp_path / "tiny.safetensors", framework="pt") as data:
        w = writer.NarWriter(data, recipe)
        g = writer.NarGraph(w, "test")
        x = g.input("x", 10, 64)
        y = g.cut(g.fc(x, name), 0, 32)
        g.signature_io({"x": x}, {"y": g.view(y, -1, 2, 16)})
        w.save(tmp_path / "tiny.tflite")
    run = Interpreter(model_path=str(tmp_path / "tiny.tflite")).get_signature_runner()
    for n in (10, 23):
        x = torch.randn(n, 64, generator=gen)
        expected = (x @ weights[:32].T).reshape(n, 2, 16)
        np.testing.assert_allclose(run(x=x.numpy())["y"], expected.numpy(), atol=tolerance)


def test_odd_clip_one_editor_pass_and_two_distinct_masks():
    runner = host.Recognizer.__new__(host.Recognizer)
    calls = []

    def encode(features, valid):
        assert features.shape == (200, 160)
        assert valid.sum() == 21
        # Six valid CTC windows. A seventh high-scoring token must be ignored.
        logits = np.zeros((7, host.BLANK + 1), np.float32)
        logits[np.arange(7), [2, 2, 3, 3, host.BLANK, 4, 5]] = 1
        return dict(layers=np.ones((200, 4096), np.float32), logits=logits)

    def project(layers, valid):
        assert layers.shape == (30, 4096) and valid.sum() == 21
        assert layers[:21].all() and not layers[21:].any()
        return dict(projected=np.ones((6, 2048), np.float32))

    def embed(ids):
        np.testing.assert_array_equal(ids, host.slots([2, 3, 4]))
        return dict(embeddings=np.full((8, 2048), 2, np.float32))

    def block(hidden, cos, sin):
        calls.append(len(hidden))
        assert cos.shape == sin.shape == (12, 1, 64)
        assert np.all(hidden[:4] == 1) and np.all(hidden[4:] == 24)
        return dict(output=hidden)

    def classify(hidden):
        assert hidden.shape == (8, 2048)
        logits = np.zeros((8, host.BLANK + 1), np.float32)
        logits[np.arange(8), [host.BLANK, 9, 9, host.BLANK, 9, 10, 10, 10]] = 1
        return dict(logits=logits)

    runner.encode, runner.project, runner.embed = encode, project, embed
    runner.edit, runner.classify = [block] * 4, classify
    runner.tokenizer = Mock()
    runner.transcribe(np.zeros(21 * 320, np.float32))
    runner.tokenizer.decode.assert_called_once_with([9, 9, 10], skip_special_tokens=True)
    assert calls == [12] * 4

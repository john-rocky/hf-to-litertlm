"""Exercise segmentation dispatch before any checkpoint fetch or compilation."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert

MODEL = "PramaLLC/BEN3"
PIN = "65375e59851e9ce58ca5033bfa44f4ff75aa00d5"


def invoke(tmp_path, model, *args, check=True):
    cli = ["convert.py", model, "--out", str(tmp_path), *args]
    if check:
        cli.append("--check")
    with patch.object(sys, "argv", cli), patch.object(convert, "_REPORT", None), pytest.raises(SystemExit) as stop:
        convert.main()
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text())


@pytest.fixture
def cv2_available(monkeypatch):
    # Route checks only import cv2. The real reference exercises its resize operation.
    from types import ModuleType
    monkeypatch.setitem(sys.modules, "cv2", ModuleType("cv2"))


def test_missing_extra_stops_before_download(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.delenv("BEN3_SNAPSHOT", raising=False)
    with patch("huggingface_hub.snapshot_download") as fetch:
        code, report = invoke(tmp_path, MODEL, "--task", "segmentation", check=False)
    fetch.assert_not_called()
    assert code == 2
    assert report["refusal"]["reason"] == "ben3_dependency"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        'FAIL route: ben3_dependency: BEN3 requires OpenCV -> next: uv sync --extra segmentation '
        '(wheel: pip install "hf-to-litertlm[segmentation]")\n'
    )


@pytest.mark.parametrize(("model", "recipe", "task_args", "supported"), [
    ("google/magenta-realtime-3", "fp16", [], "BEN3"),
    ("other/model", "fp16", ["--task", "segmentation"], "BEN3"),
    (MODEL, "float16", [], "Magenta RealTime 3"),
])
def test_refuses_other_models_precision(tmp_path, capsys, model, recipe, task_args, supported):
    cli = ["convert.py", model, "--out", str(tmp_path), "--recipe", recipe, *task_args]
    with patch.object(sys, "argv", cli), pytest.raises(SystemExit) as stop:
        convert.main()
    assert stop.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"convert.py: error: --recipe {recipe} is available for {supported}\n"
    assert not (tmp_path / "convert_report.json").exists()


def test_explicit_task_refuses_other_model(tmp_path):
    code, report = invoke(tmp_path, "other/model", "--task", "segmentation")
    assert code == 2
    assert report["refusal"]["reason"] == "ben3_source"


def test_explicit_revision_is_pinned(tmp_path):
    code, report = invoke(tmp_path, MODEL, "--task", "segmentation", "--revision", "main")
    assert code == 2
    assert report["refusal"]["reason"] == "ben3_source"


def test_requires_ben3_config(cv2_available, tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type":"unknown"}')
    monkeypatch.setenv("BEN3_SNAPSHOT", str(tmp_path))
    code, report = invoke(tmp_path, MODEL, "--task", "segmentation")
    assert code == 2
    assert report["refusal"]["reason"] == "ben3_config"


@pytest.mark.parametrize("task", [[], ["--task", "segmentation"]])
def test_pinned_snapshot_and_default_precision(cv2_available, tmp_path, monkeypatch, task):
    import segmentation_route
    (tmp_path / "config.json").write_text('{"model_type":"ben3"}')
    monkeypatch.setenv("BEN3_SNAPSHOT", str(tmp_path))
    with patch.object(segmentation_route, "SOURCE_HASHES", {}):
        code, report = invoke(tmp_path, MODEL, *task)
    assert code == 0
    assert report["status"] == "accepted"
    assert report["revision"] == PIN
    assert report["recipe"] == "float32"
    assert report["decisions"]["task"] == "segmentation"


def test_refuses_changed_source(cv2_available, tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type":"ben3"}')
    monkeypatch.setenv("BEN3_SNAPSHOT", str(tmp_path))
    code, report = invoke(tmp_path, MODEL, "--task", "segmentation")
    assert code == 2
    assert report["refusal"]["reason"] == "ben3_digest"


def test_preflight_fetches_only_config(cv2_available, tmp_path, monkeypatch):
    import segmentation_route
    import hashlib

    config = tmp_path / "config.json"
    config.write_text('{"model_type":"ben3"}')
    hashes = dict(segmentation_route.SOURCE_HASHES, **{"config.json": hashlib.sha256(config.read_bytes()).hexdigest()})
    monkeypatch.delenv("BEN3_SNAPSHOT", raising=False)
    with patch.object(segmentation_route, "SOURCE_HASHES", hashes), \
            patch("huggingface_hub.snapshot_download", return_value=tmp_path) as fetch:
        code, report = invoke(tmp_path, MODEL, "--task", "segmentation")
    assert code == 0
    assert report["decisions"]["verified_source"] == ["config.json"]
    assert fetch.call_args.kwargs["allow_patterns"] == ["config.json"]
    assert fetch.call_args.kwargs["revision"] == PIN


def test_float32_limits_are_per_map_and_per_image():
    from ben3_work.check import passes
    row = dict(map_mae=[.001, 0, 0], reference_index=0, index=0, alpha_mae=1., iou=.995)
    assert passes(row)
    for change in ({"map_mae": [0, 0, .001001]}, {"index": 1}, {"alpha_mae": 1.001}, {"iou": .99499}):
        assert not passes(dict(row, **change))

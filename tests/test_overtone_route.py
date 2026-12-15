"""Overtone dispatch, fixed-shape NumPy host and whole-clip gates."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import convert
import overtone_route as route
import verify_lock
from overtone_work import check, host, phone


def invoke(monkeypatch, out, model=route.MODEL, *args):
    monkeypatch.setattr(sys, "argv", ["convert.py", model, "--out", str(out), *args])
    monkeypatch.setattr(convert, "_REPORT", None)
    with patch("huggingface_hub.HfApi.model_info") as hub, pytest.raises(SystemExit) as stop:
        convert.main()
    hub.assert_not_called()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("model,options,reason", [
    (route.MODEL, ["--revision", "main"], "overtone_source"),
    ("someone/overtone", ["--task", "overtone", "--revision", route.REVISION], "overtone_source"),
    (route.MODEL, ["--int4"], "overtone_precision"),
    (route.MODEL, ["--gate-script", "other.py"], "overtone_check"),
])
def test_refuse_before_fetch(monkeypatch, tmp_path, model, options, reason):
    with patch("huggingface_hub.snapshot_download") as download:
        code, report = invoke(monkeypatch, tmp_path, model, *options)
    download.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == reason
    assert route.REVISION in report["refusal"]["action"]


@pytest.mark.parametrize("task", [[], ["--task", "overtone", "--recipe", "float32"]])
def test_dispatch_and_pin(monkeypatch, tmp_path, task):
    from huggingface_hub import constants

    monkeypatch.delenv("OVERTONE_SNAPSHOT", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "cold"))
    with patch("huggingface_hub.snapshot_download") as download:
        code, report = invoke(monkeypatch, tmp_path, route.MODEL, "--check", *task)
    download.assert_not_called()
    assert code == 0 and report["status"] == "accepted"
    assert report["revision"] == route.REVISION and report["recipe"] == "float32"
    assert report["decisions"]["task"] == "overtone"
    assert len(report["decisions"]["uncached_files"]) == 10


def test_reject_incomplete_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("OVERTONE_SNAPSHOT", str(tmp_path))
    code, report = invoke(monkeypatch, tmp_path)
    assert code == 2 and "pinned file" in report["refusal"]["detail"]


@pytest.mark.parametrize("mode,exit_code,status", [
    ("float32", 0, "converted_pass"), ("build", 0, "built"),
    ("failed", 1, "failed"), ("int8", 2, "refused"),
])
def test_checked_artifacts(tmp_path, monkeypatch, mode, exit_code, status):
    snapshot = tmp_path / "inputs"
    snapshot.mkdir()
    hashes = json.loads((route.WORK / "source-sha256.json").read_text())
    for name in hashes:
        path = snapshot / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"source")
    monkeypatch.setenv("OVERTONE_SNAPSHOT", str(snapshot))
    monkeypatch.setattr(route, "source_code", lambda cv, work: snapshot)
    digest = convert.sha256_file

    def fake_child(argv, **kwargs):
        work, variant, recipe = argv[-3:]
        name = f"overtone-{variant}-f32.tflite"
        if "overtone_work.export" in argv:
            (work / name).write_bytes(b"f32")
            (work / "hann.npy").write_bytes(b"window")
            if recipe == "int8":
                (work / name.replace("f32", "int8")).write_bytes(b"candidate")
            return
        assert mode != "build"
        (work / "check").mkdir(exist_ok=True)
        row = dict(max_abs=0, cosine=1, high_rel_l2=0, passed=True)
        rows = {name: {k: row.copy() for k in check.CLIPS}}
        if mode == "failed" and variant == "small":
            rows[name][check.CLIPS[-1]].update(max_abs=0.01, passed=False)
        if recipe == "int8":
            rows[name.replace("f32", "int8")] = {
                k: dict(row, high_rel_l2=0.17, passed=False) for k in check.CLIPS}
        (work / f"{variant}.json").write_text(json.dumps(rows))

    out = tmp_path / "out"
    options = {"build": ["--no-gate"], "int8": ["--recipe", "int8"]}.get(mode, [])
    with (patch.object(convert, "sha256_file", lambda p: hashes[str(p.relative_to(snapshot))]
                       if p.is_relative_to(snapshot) else digest(p)),
          patch.object(convert, "converter_info", return_value={}),
          patch.object(route.subprocess, "run", side_effect=fake_child)):
        code, report = invoke(monkeypatch, out, route.MODEL, "--revision", route.REVISION, *options)
    assert code == exit_code and report["status"] == status
    assert (out / "check/compare.json").exists() == (mode != "build")
    if mode == "failed":
        assert not list(out.glob("*.tflite")) and "lock" not in report
        return
    if mode == "int8":
        assert "0.17" in report["refusal"]["detail"] and not list(out.glob("*int8*"))
    lock = json.loads(Path(report["lock"]).read_text())
    assert set(lock["artifacts"]) == {"overtone-base-f32.tflite", "overtone-small-f32.tflite", "hann.npy"}
    assert verify_lock.conversion_args(lock["command"]) == [
        route.MODEL, "--revision", route.REVISION, "--task", "overtone", "--recipe", "float32"]
    for name, item in lock["artifacts"].items():
        assert digest(out / name) == item["sha256"]


def test_payload():
    files = set(runpy.run_path(str(ROOT / "pypi/build.py"))["PAYLOAD"])
    assert {"scripts/overtone_route.py", "docs/overtone.md"} <= files
    assert all(str(p.relative_to(ROOT)) in files for p in route.WORK.iterdir() if p.is_file())


def test_forward_fft_and_noise():
    import torch

    frames = np.random.default_rng(3).standard_normal((4, 2048)).astype(np.float32)
    np.testing.assert_allclose(host.rfft(frames), np.fft.rfft(frames)[:, :-1], atol=4e-5)
    for seed in (42, 45):
        expected = torch.randn(host.SHAPE, generator=torch.Generator().manual_seed(seed)).numpy()
        np.testing.assert_allclose(host.noise(seed), expected, atol=2e-6)


def test_two_steps_and_overlap():
    calls = []

    class Identity:
        window = np.hanning(host.FFT + 1)[:-1].astype(np.float32)

        def __call__(self, x, y, t):
            assert x.shape == y.shape == host.SHAPE and t.shape == (1,)
            assert x.dtype == y.dtype == t.dtype == np.float32
            if len(calls) % 2 == 0:
                self.first = x
                np.testing.assert_array_equal(x, y + host.SIGMA * host.noise(42 + len(calls) // 2))
            else:
                np.testing.assert_array_equal(x, self.first + 0.5 * (y - self.first))
            calls.append(t.item())
            return y

    t = np.arange(host.CHUNK + 53) / 48000
    wav = np.array([np.cos(2*np.pi*f*t) for f in (750, 1500)], np.float32)
    actual = host.enhance(wav, Identity())
    assert calls == [0, 0.5, 0, 0.5]
    np.testing.assert_allclose(actual, wav, atol=1e-4)


@pytest.mark.parametrize("key,value", [
    ("max_abs", 1.00001e-3), ("cosine", 0.9999899), ("high_rel_l2", 1.00001e-3),
    ("cosine", np.nan), ("high_rel_l2", np.inf),
])
def test_strict_limits(key, value):
    row = dict(max_abs=1e-3, cosine=0.99999, high_rel_l2=1e-3)
    assert check.accepted(row, "f32")
    assert not check.accepted(dict(row, **{key: value}), "f32")
    assert check.accepted(dict(row, high_rel_l2=0.02), "int8")
    assert not check.accepted(dict(row, high_rel_l2=np.nextafter(0.02, 1)), "int8")


def test_high_band_includes_endpoints():
    t = np.arange(2048)
    wave = np.stack((np.cos(2*np.pi*384*t/2048), (-1.)**t))
    band = check.high_band(wave)
    assert band.shape == (2, 5, 641)
    np.testing.assert_array_equal(band[:, 2].argmax(axis=-1), [0, 640])
    with pytest.raises(ValueError):
        check.score(wave, wave, "f32")
    with pytest.raises(ValueError):
        route.summarize({}, check.CLIPS)


def test_phone_comparison_and_runner_failure(tmp_path, capsys):
    dumps = tmp_path / "dumps"
    dumps.mkdir()
    data = np.zeros(host.SHAPE, "<f4")
    for step in ("step0", "step1"):
        folder = tmp_path / "fixtures" / step
        folder.mkdir(parents=True)
        data.tofile(folder / "linux.f32")
        data.tofile(dumps / f"{step}.f32")
    assert phone.main(tmp_path, dumps, 0) == 0
    assert json.loads(capsys.readouterr().out) == {"passed": True, "step0": 0, "step1": 0}
    assert phone.main(tmp_path, dumps, 1) == 1
    for value in (0.0011, np.nan):
        data.flat[-1] = value
        data.tofile(dumps / "step0.f32")
        assert phone.main(tmp_path, dumps, 0) == 1
    (dumps / "step0.f32").write_bytes(b"")
    assert phone.main(tmp_path, dumps, 0) == 1
    assert subprocess.run(["bash", "-n", route.WORK / "phone_check.sh"]).returncode == 0


def test_modified_source_archive_rejected(monkeypatch, tmp_path):
    archive = tmp_path / "source.tar.gz"
    archive.write_bytes(b"wrong")
    monkeypatch.setenv("OVERTONE_ARCHIVE", str(archive))
    monkeypatch.setattr(convert, "_REPORT", None)
    with pytest.raises(SystemExit) as stop:
        route.source_code(convert, tmp_path)
    assert stop.value.code == 3 and not (tmp_path / "code").exists()


def test_nonfinite_and_mono_audio_rejected():
    for wav in (np.ones(1), np.zeros((2, 0)), np.full((2, 10), np.nan)):
        with pytest.raises(ValueError, match="finite"):
            host.enhance(wav, None)
    bad = np.full((2, 384000), np.inf, np.float32)
    with pytest.raises(ValueError, match="finite"):
        check.score(bad, bad, "f32")

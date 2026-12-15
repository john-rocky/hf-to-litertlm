"""Pinned dispatch, waveform limits, state carry, framing and artifact locks."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import convert
import verify_lock
import voice_isolator_route as route
from voice_isolator_work import check, host


def cli(tmp_path, *options, model=route.MODEL, revision=route.REVISION):
    argv = ["convert.py", model, "--out", str(tmp_path), *options]
    if revision:
        argv.extend(["--revision", revision])
    with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info", side_effect=AssertionError),
          pytest.raises(SystemExit) as stop):
        convert.main()
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text())


@pytest.mark.parametrize("task", [[], ["--task", route.TASK, "--recipe", "float32"]])
def test_pinned_dispatch_without_config_or_download(tmp_path, task):
    with patch.object(route, "sources", side_effect=AssertionError):
        code, report = cli(tmp_path, "--check", *task)
    assert code == 0 and report["status"] == "accepted"
    assert report["recipe"] == "float32" and report["decisions"]["task"] == route.TASK


@pytest.mark.parametrize("revision", [None, "main", "9b0285b", "a" * 40])
def test_exact_revision(tmp_path, revision):
    with patch.object(route, "sources", side_effect=AssertionError):
        code, report = cli(tmp_path, revision=revision)
    assert code == 2 and report["refusal"]["reason"] == "isolator_source"


def test_fork_and_unrelated_recipes(tmp_path):
    with patch.object(route, "sources", side_effect=AssertionError):
        code, report = cli(tmp_path, "--task", route.TASK, model="other/voice-isolator")
        assert code == 2 and report["refusal"]["reason"] == "isolator_source"
        code, report = cli(tmp_path, "--int4")
        assert code == 2 and report["refusal"]["reason"] == "isolator_precision"
        code, report = cli(tmp_path, "--gate-script", "other.py")
        assert code == 2 and report["refusal"]["reason"] == "isolator_check"


def test_reject_corrupt_file_before_extraction(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path))
    folder = tmp_path / "voice-isolator" / route.REVISION
    folder.mkdir(parents=True)
    (folder / ".gitattributes").write_bytes(b"mismatch")
    with patch.object(route, "urlopen", side_effect=AssertionError):
        code, report = cli(tmp_path / "out")
    assert code == 3 and "SHA-256" in report["failure"]["line"]


def test_waveform_limits_are_inclusive():
    assert check.accepted("float32", 1e-3, .9999, .01)
    assert not check.accepted("float32", .00101, 1, 0)
    assert not check.accepted("float32", 0, .99989, 0)
    assert not check.accepted("float32", 0, 1, .01001)
    assert check.accepted("int8", 1, .999, .05)
    assert not check.accepted("int8", 0, .99899, 0)
    assert not check.accepted("int8", 0, 1, .05001)
    assert not check.accepted("int8", np.nan, 1, 0)


def test_stft_is_magnitude_and_waveform_is_signed():
    x = np.random.default_rng(19).standard_normal(5000).astype(np.float32)
    assert check.score(x, x.copy(), "float32")["passed"]
    row = check.score(x, -x, "float32")
    assert not row["passed"] and row["cosine"] < -.999 and row["stft_relative_l2"] == 0
    assert check.score(x, x * 2, "int8")["stft_relative_l2"] == pytest.approx(1)
    for bad in (x[:-1], x[None], x.astype(np.float64), x * np.nan, np.zeros_like(x)):
        with pytest.raises(ValueError):
            check.score(x, bad, "float32")


def test_attention_mask():
    for past in (0, host.BLOCK, host.CACHE, host.CACHE * 2):
        mask = host.attention_mask(past)
        for t in (0, 1, host.BLOCK - 1):
            stop = host.CACHE + t + 1
            start = max(host.CACHE - past, stop - host.CACHE)
            np.testing.assert_array_equal(np.flatnonzero(mask[t] == 0), np.arange(start, stop))


class Double:
    """A constant real mask delta of one should recover the original by overlap-add."""
    def __init__(self, streaming):
        self.streaming = streaming
        self.calls = 0

    def step(self, spectra, *state):
        if self.streaming:
            mask, counter = state
            np.testing.assert_array_equal(mask, host.attention_mask(self.calls * host.BLOCK))
            assert counter[0] == self.calls
            assert len(spectra) == host.BLOCK
        raw = np.zeros((*spectra.shape, 4), np.float32)
        raw[..., 0] = np.arctanh(0.5)
        self.calls += 1
        return raw, [np.array([self.calls])]


@pytest.mark.parametrize("length", [1, 480, 1024, 24000, 24544, 48000, 109731])
def test_stream_carry_and_flush(monkeypatch, length):
    monkeypatch.setattr(host, "STATE", [(1,)])
    stream = host.Stream(Double(True))
    x = np.random.default_rng(length).standard_normal(length).astype(np.float32)
    pieces = [stream.push(x[i:i + 5001]) for i in range(0, length, 5001)]
    np.testing.assert_allclose(np.concatenate([*pieces, stream.flush()]), x * 2, atol=3e-6)
    assert stream.frames == length // host.HOP + 1
    assert len(stream.flush()) == 0
    with pytest.raises(ValueError):
        stream.push(x)


def test_offline_tail():
    x = np.random.default_rng(3).standard_normal(51007).astype(np.float32)
    for block in (x, x[:3]):
        np.testing.assert_allclose(host.Runner.offline(Double(False), block), block * 2, atol=3e-6)


def comparison(precision):
    ok = dict(passed=True, max_abs=0, cosine=1., stft_relative_l2=0.)
    chunks = [dict(ok, offset=24000 * i, samples=24000) for i in range(20)]
    return {f"{name}-{precision}.tflite": dict(passed=True, clips={
        key: dict(ok, samples=480000, chunks=chunks if name.endswith("realtime") else [])
        for key in check.CLIPS}) for name in route.CHECKPOINTS}


def test_clips_and_chunks_required():
    rows = comparison("float32")
    assert route.failed_checks(rows, "float32") == []
    row = rows["denoiser_realtime-float32.tflite"]
    row["clips"]["sample_14"]["chunks"][5]["offset"] += 1
    with pytest.raises(ValueError, match="Misaligned"):
        route.failed_checks(rows, "float32")
    del row["clips"]["sample_14"]
    with pytest.raises(ValueError, match="Incomplete clip"):
        route.failed_checks(rows, "float32")
    del rows["denoiser_realtime-float32.tflite"]
    with pytest.raises(ValueError, match="Incomplete graph"):
        route.failed_checks(rows, "float32")


@pytest.fixture
def build(tmp_path, monkeypatch):
    source = tmp_path / "source"
    examples = source / "demo/examples/sources"
    examples.mkdir(parents=True)
    (examples / "LICENSE.txt").write_text("fixture")
    for name in ("LICENSE", "NOTICE"):
        (source / name).write_text(name)

    def sources(cv, report, work):
        report["source_files"] = []
        return source, source

    def execute(cmd, env):
        assert env["HF_HUB_OFFLINE"] == "1"
        if cmd[6].name == "export.py":
            cmd[-1].write_bytes(b"model")
        elif cmd[6].name == "reference.py":
            cmd[-1].mkdir()
        else:
            rows = comparison(cmd[-1])
            if cmd[-1] == "int8":
                row = rows["denoiser_realtime-int8.tflite"]
                row["clips"]["sample_14"]["chunks"][2].update(passed=False, cosine=.97)
                row["passed"] = False
            (cmd[-2] / "compare.json").write_text(json.dumps(rows))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(route, "sources", sources)
    monkeypatch.setattr(route.subprocess, "run", execute)
    monkeypatch.setattr(convert, "converter_info", lambda: {})
    monkeypatch.setattr(convert, "toolchain_info", lambda: {})
    return tmp_path / "out"


@pytest.mark.parametrize("args,status", [([], "converted_pass"), (["--no-gate"], "built")])
def test_report_and_replay(build, args, status):
    code, report = cli(build, *args)
    assert code == 0 and report["status"] == status
    assert ("comparison" in report) == (not args)
    lock = json.loads(Path(report["lock"]).read_text())
    assert verify_lock.conversion_args(lock["command"]) == [
        route.MODEL, "--revision", route.REVISION, "--task", route.TASK, "--recipe", "float32"]
    assert set(lock["artifacts"]) == {"denoiser-float32.tflite", "denoiser_realtime-float32.tflite",
                                     "host.py", "LICENSE", "NOTICE"}
    for name, item in lock["artifacts"].items():
        assert convert.sha256_file(build / name) == item["sha256"]


def test_bad_chunk_refuses_int8_even_if_process_exits_zero(build):
    code, report = cli(build, "--recipe", "int8")
    assert code == 2 and report["status"] == "refused"
    assert report["failed_checks"][0]["cosine"] == .97
    assert Path(report["comparison"]).is_file()
    assert not list(build.glob("*.tflite")) and not list(build.glob("*.lock.json"))


def test_payload():
    payload = runpy.run_path(str(ROOT / "pypi/build.py"))["PAYLOAD"]
    assert "scripts/voice_isolator_route.py" in payload
    assert all(str(p.relative_to(ROOT)) in payload for p in route.WORK.iterdir() if p.is_file())


def test_failed_float32_does_not_issue_lock(build, monkeypatch):
    original = route.subprocess.run

    def fail(cmd, env):
        result = original(cmd, env)
        if cmd[6].name == "check.py":
            result.returncode = 1
        return result

    monkeypatch.setattr(route.subprocess, "run", fail)
    code, report = cli(build)
    assert code == 1 and report["status"] == "failed"
    assert Path(report["comparison"]).is_file()
    assert not list(build.glob("*.lock.json"))


def test_verify_lock_checks_host_alongside_graphs(build, monkeypatch, capsys):
    code, report = cli(build)
    assert code == 0
    path = Path(report["lock"])
    monkeypatch.setattr(convert, "OUT_ROOT", build.parent / "replay")
    monkeypatch.setattr(convert, "converter_info", lambda: {"sha256": "test"})
    lock = json.loads(path.read_text())
    lock["converter"] = convert.converter_info()
    path.write_text(json.dumps(lock))
    monkeypatch.setattr(sys, "argv", ["verify_lock.py", str(path)])

    def replay(cmd):
        assert "--no-gate" in cmd and route.TASK in cmd
        directory = Path(cmd[cmd.index("--out") + 1])
        (directory / path.name).write_text(json.dumps(lock))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(verify_lock.subprocess, "run", replay)
    assert verify_lock.main() == 0
    assert "MATCH 5 Inworld Voice Isolator artifacts" in capsys.readouterr().out
    lock["artifacts"]["host.py"]["sha256"] = "changed"
    assert verify_lock.main() == 1
    assert "DIFF Inworld Voice Isolator artifacts" in capsys.readouterr().out

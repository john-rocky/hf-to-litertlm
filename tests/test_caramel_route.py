"""Download-free Caramel selection, sampler, gate and fixture checks."""

import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import caramel_route as route
import convert
from caramel_tts_work import caramel_litert as runner
from caramel_tts_work.phone import prepare, score
from caramel_tts_work.score import words


def checkpoint():
    spec = json.loads((route.WORK / "structure.json").read_text())
    headers = {file: {name: dict(dtype=dtype, shape=shape)
                      for name, (dtype, *shape) in route.shapes({"shapes": spec[file]})}
               for file in route.HEADERS}
    return spec["config"], headers


def test_layout():
    cfg, h = checkpoint()
    assert [len(v) for v in h.values()] == [415, 10, 145]
    assert route.candidate(cfg) and route.classify(cfg, h) == "caramel_2"
    assert not route.candidate({"architecture": "voxcpm2"})
    other = {key: value for key, value in cfg.items() if key != "model"}
    assert not route.candidate(dict(other, model_type="qwen3_tts"))


@pytest.mark.parametrize("key,change", [
    ("model", lambda c, h: c.update(model="caramel")),
    ("num_layers", lambda c, h: c["backbone"].update(num_layers=28)),
    ("residual_no_rope", lambda c, h: c["backbone"].pop("residual_no_rope")),
    ("vocoder_rates", lambda c, h: c["vocoder_rates"].reverse()),
    ("fsq_scale", lambda c, h: c.update(fsq_scale=8)),
    ("num_heads", lambda c, h: c["flow"].update(num_heads=8)),
    ("base_lm.norm.weight", lambda c, h: h["model.safetensors"].pop("base_lm.norm.weight")),
    ("estimator.in_proj", lambda c, h: h["model.safetensors"]["feat_decoder.estimator.in_proj.weight"].update(shape=[1])),
    ("b3.up_w", lambda c, h: h["vocoder.safetensors"]["b3.up_w"].update(dtype="F16")),
    ("male.bv", lambda c, h: h["voices.safetensors"]["caramel-2-male.bv"].update(shape=[1])),
    ("extra", lambda c, h: h["model.safetensors"].update(extra={})),
])
def test_layout_refusals(key, change):
    cfg, h = checkpoint()
    change(cfg, h)
    with pytest.raises(ValueError, match=key):
        route.classify(cfg, h)


@pytest.mark.parametrize("flags,status", [
    ([], 2), (["--revision", "main"], 0),
    (["--task", "tts", "--revision", "main", "--recipe", "float32"], 0),
    (["--revision", "main", "--recipe", "fp16"], 0),
    (["--revision", "main", "--recipe", "int8"], 2),
    (["--revision", "main", "--int4"], 2),
])
def test_dispatch(tmp_path, flags, status):
    cfg, h = checkpoint()
    files = json.loads((route.WORK / "sources.json").read_text())["model"]["files"]
    info = SimpleNamespace(sha="b" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in files])
    cli = ["convert.py", "other/project", "--out", str(tmp_path), "--check", *flags]
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", return_value=json.dumps(cfg)), \
            patch.object(route, "read_header", side_effect=lambda repo, rev, file: h[file]) as reads, \
            patch.object(convert, "download_source") as download, patch.object(convert, "_REPORT", None), \
            patch.object(sys, "argv", cli), pytest.raises(SystemExit) as stop:
        convert.main()
    download.assert_not_called()
    assert stop.value.code == status
    if status == 0:
        assert [call.args[2] for call in reads.call_args_list] == list(route.HEADERS)
        report = json.loads((tmp_path / "convert_report.json").read_text())
        assert report["recipe"] == ("float32" if "float32" in flags else "fp16")
        assert report["decisions"]["task"] == "caramel-tts"
        assert report["decisions"]["route"] == "caramel_2"
        assert report["revision"] == info.sha


def rows():
    return [dict(words=10, reference_errors=2, litert_errors=2 + i % 2,
                 reference_frames=9, float32_frames=9, litert_frames=9,
                 reference_transcript="yes", litert_transcript="yes",
                 float32_cosine=.9999, litert_cosine=.99) for i in range(8)]


def test_limits():
    assert route.verdict(rows()) is None
    assert route.verdict(rows()[1:])
    assert words("  That's... OK!  ") == ["thats", "ok"]
    texts = json.loads((route.WORK / "sentences.json").read_text())
    assert len(texts) == 8 and all(8 <= len(words(t)) <= 20 and not any(c.isdigit() for c in t) for t in texts)
    assert any("um" in words(t) for t in texts)


@pytest.mark.parametrize("key,value,reason", [
    ("reference_frames", 8, "frame"), ("float32_frames", 10, "frame"), ("litert_frames", 11, "frame"),
    ("reference_errors", 3, "inconclusive"), ("litert_errors", 4, "5%"),
    ("reference_transcript", "...", "empty"), ("litert_transcript", "", "empty"),
    ("float32_cosine", .99989, "float32"), ("litert_cosine", .9899, "litert"),
    ("float32_cosine", np.nan, "nonfinite"), ("litert_cosine", None, "nonfinite"),
])
def test_verdict(key, value, reason):
    records = rows()
    records[-1][key] = value
    assert reason in route.verdict(records)


def test_sampler():
    # Frozen Linux CPU MLX 0.32.5 values. Seed before drawing (70,1,4,64)
    # BF16 normals. Evaluate caramel.py's _get_flow_step with the indicated
    # velocity in place of the estimator, at _guidance_schedule(4) index 2.
    def digest(x):
        return hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()

    noise = runner.initial_noise(697, 70)
    assert digest(noise) == "0ae5f63d20e8239b52dcf99338f92c33e163a5a246a77e35b367bf4a146ac731"
    times, w, dt = zip(*runner.schedule())
    assert runner.STEPS == route.SETTINGS["steps"]
    np.testing.assert_array_equal(w, np.array([1.25, 1.525, 1.8], np.float32))
    assert times[0].shape == (1, 1, 1024)
    vel = np.arange(-256, 256, dtype=np.float32).reshape(2, 4, 64) / 128
    assert digest(runner.step(noise[0], vel, w[1], dt[1])) == "7976575ac00c6aec8248cb59f5932e374a1cb20ce4ac086eaaffaacb6fc3909b"


def test_tokens():
    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[len(text)])

    assert runner.tokenize(SimpleNamespace(encode=encode), " um <p:500>  all   done ") == [1, 2, 73443, 8, 101]
    with pytest.raises(ValueError):
        runner.tokenize(None, " ")


def test_missing(tmp_path):
    for name in route.ARTIFACTS:
        (tmp_path / name).write_bytes(b"x")
    assert not route.missing_files(tmp_path)
    for name in route.ARTIFACTS:
        (tmp_path / name).unlink()
        assert route.missing_files(tmp_path) == [name]
        (tmp_path / name).write_bytes(b"x")


PASSED = dict(status="converted_pass", recipe="fp16", decisions=dict(task="caramel-tts", route="caramel_2"))


@pytest.mark.parametrize("values,rc,passed", [
    ([1, -1], 0, True), ([1, -1], 1, False), ([1, np.nan], 0, False),
    ([1], 0, False), ([1, 1], 0, False), ([0, 0], 0, False),
])
def test_phone(tmp_path, values, rc, passed):
    check = tmp_path / "check"
    check.mkdir()
    (tmp_path / "fx").mkdir()
    (tmp_path / "flow.tflite").touch()
    (tmp_path / "convert_report.json").write_text(json.dumps(PASSED))
    np.savez(check / "flow.input.npz", x=np.zeros((1, 4, 64), "f"), cond=np.zeros((1, 4, 64), "f"),
             time=np.zeros((1, 1, 1024), "f"), mu=np.zeros((1, 2, 1024), "f"))
    prepare(tmp_path, tmp_path, "fp16")
    assert {p.suffix for p in (tmp_path / "fx").iterdir()} == {".raw"}
    np.save(check / "flow.reference.npy", np.array([1, -1], np.float32))
    np.array(values, np.float32).tofile(tmp_path / "output.f32")
    assert score(tmp_path, tmp_path, "fp16", "cpu", f"rc={rc}", graph="flow") == int(not passed)
    result = json.loads((check / "phone_fp16_cpu.json").read_text())
    assert result["passed"] is passed
    assert set(result["images"]) == {"flow"}


@pytest.mark.parametrize("change", [
    dict(status="accepted"), dict(recipe="float32"),
    dict(decisions=dict(task="caramel-tts", route="voxcpm2")), dict(decisions={}),
])
def test_phone_needs_passed_conversion(tmp_path, change):
    (tmp_path / "flow.tflite").touch()
    (tmp_path / "convert_report.json").write_text(json.dumps(dict(PASSED, **change)))
    with pytest.raises(SystemExit, match="passed Caramel-2 conversion"):
        prepare(tmp_path, tmp_path, "fp16")


def test_phone_usage():
    command = route.WORK / "phone_check.sh"
    assert subprocess.run(["bash", "-n", command]).returncode == 0
    assert subprocess.run([command]).returncode == 2

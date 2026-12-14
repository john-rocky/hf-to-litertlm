"""MIDI checkpoint dispatch, source selection and lock replay."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import convert
import mrt3_route as route
from mrt3_work.generator_check import condition
from verify_lock import conversion_args


@pytest.mark.parametrize(("size", "options"), [("small", []), ("base", ["--task", "mrt2-codec", "--size", "base"])])
def test_midi_size_in_dispatch_and_rebuild(size, options, tmp_path, monkeypatch):
    model = route.MRT2
    snapshot, out = tmp_path / "snapshot", tmp_path / "out"
    variant = "mrt2_" + size
    hashes = route.source_files(model, variant)
    assert len(hashes) == 11
    assert [p for p in hashes if p.startswith("checkpoints/")] == [f"checkpoints/{variant}.safetensors"]
    for name in hashes:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setenv("MRT2_SNAPSHOT", str(snapshot))
    digest = convert.sha256_file
    monkeypatch.setattr(convert, "sha256_file", lambda p: hashes[str(p.relative_to(snapshot))]
                        if p.is_relative_to(snapshot) else digest(p))
    monkeypatch.setattr(convert, "toolchain_info", dict)
    monkeypatch.setattr(convert, "converter_info", dict)
    monkeypatch.setattr(convert, "_REPORT", None)
    stages = {}

    def execute(cmd, **kwargs):
        script = next(p for p in cmd if isinstance(p, Path) and p.suffix == ".py")
        stages[script.name] = cmd[cmd.index(script) + 1:]
        if script.name == "build.py":
            stages["build.py"][2].mkdir()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(route.subprocess, "run", execute)
    monkeypatch.setattr(sys, "argv", ["convert.py", model.model, "--out", str(out), "--no-gate", *options])
    with pytest.raises(SystemExit) as stop:
        convert.main()
    assert stop.value.code == 0
    assert stages["generator_trace.py"][-1] == variant
    assert stages["generator_lower.py"][-2:] == ["--variant", variant]
    lock = json.loads((out / model.lock_name).read_text())
    assert (lock["size"], lock["task"], lock["mrt2_stage"]) == (size, model.task, 2)
    assert lock["source"] == dict(repo=model.model, revision=model.revision, files=hashes, code_revision=route.SOURCE)
    assert conversion_args(lock["command"]) == [
        model.model, "--revision", model.revision, "--task", model.task, "--recipe", "float32", "--size", size
    ]


def test_midi_help_and_size_scope(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["convert.py", "--help"])
    with pytest.raises(SystemExit) as stop:
        convert.main()
    assert stop.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--size {small,base}" in help_text and "mrt2-codec = pinned RealTime 2 MIDI generator" in help_text
    monkeypatch.setattr(sys, "argv", ["convert.py", route.MODEL, "--size", "base", "--check"])
    with pytest.raises(SystemExit) as stop:
        convert.main()
    assert stop.value.code == 2
    assert "--size is available for Magenta RealTime 2" in capsys.readouterr().err


def test_midi_mask_and_guidance():
    tokens = np.arange(12, dtype=np.int32)
    packed = condition(tokens, None, midi=True)
    assert packed.shape == (1, 1, 144) and packed.dtype == np.int32
    np.testing.assert_array_equal(packed[0, 0], [*range(7, 19), *([6] * 129), 26, 16, 8])
    assert not route.selected(route.MRT2.model, route.TASK)
    assert not route.selected("someone/magenta-realtime-2", route.MRT2.task)


def test_revision_refusal_keeps_size_in_recovery_command(tmp_path, monkeypatch):
    release = route.MRT2
    monkeypatch.setattr(convert, "_REPORT", None)
    monkeypatch.setattr(sys, "argv", [
        "convert.py", release.model, "--task", release.task, "--size", "base",
        "--revision", "main", "--out", str(tmp_path), "--check",
    ])
    with pytest.raises(SystemExit) as stop:
        convert.main()
    assert stop.value.code == 2
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["refusal"]["reason"] == "mrt2_source"
    assert report["refusal"]["action"].endswith(f"--revision {release.revision} --size base")

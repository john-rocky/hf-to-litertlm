import os

from hf_to_litertlm import cli


def test_fast_runs_the_script_with_its_own_packages(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(cli, "uv_bin", lambda: "uv")
    monkeypatch.setattr(cli, "unpack", lambda: tmp_path)
    monkeypatch.setattr(cli, "run", lambda cmd, env: seen.append((cmd, env)) or 3)
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere")
    assert cli.main(["fast", "file", "a.litertlm", "b.litertlm", "--form", "x"]) == 3
    (cmd, env), = seen
    assert cmd == ["uv", "run", "--script", str(tmp_path / "tools/fast/fast.py"), "file", "a.litertlm", "b.litertlm", "--form", "x"]
    assert "VIRTUAL_ENV" not in env and env["HF_TO_LITERTLM_PACKAGE"] == cli.__version__

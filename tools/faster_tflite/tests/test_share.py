"""Measure both modes and exercise the GPU options without a hardware dependency."""

import json

import pytest

from faster_tflite import half_cpu, runtime
from test_tool import cli, fc


def test_share_cpu(tmp_path, capsys):
    short = fc(tmp_path / "short", length=4)
    long = fc(tmp_path / "long", length=8)
    joined = tmp_path / "joined"
    report = tmp_path / "time.json"
    assert cli("join", joined, f"short={short}", f"long={long}") == 0
    assert cli("time", joined, "--share", "--rounds", 2, "--output", report) == 0
    text = capsys.readouterr().out
    assert "without / with" in text and "load" in text and "peak RSS" in text and text.count("median") == 2
    assert "XNNPACK packed-weight cache" in text
    data = json.loads(report.read_text())
    rows = data["rows"]
    assert [(r["signature"], r["shared"]) for r in rows] == [
        ("short", False), ("long", False), ("short", True), ("long", True)]
    for row in rows:
        assert row["peak_rss_mib"] > 0 and row["load_ms"] > 0
        assert len(row["samples_ms"]) == data["rounds"] == 2
        assert row["median_ms"] > 0


@pytest.mark.parametrize("backend", ["gpu32", "gpu16", "cpu", "cpu16"])
def test_share_options(tmp_path, monkeypatch, backend):
    seen = []

    class Stub:
        @staticmethod
        def from_file(path, *, options):
            seen.append(options)
            return object()

    monkeypatch.setattr(runtime, "CompiledModel", Stub)
    monkeypatch.setattr(runtime, "gpu_available", lambda: True)
    monkeypatch.setattr(half_cpu, "native", lambda: False)
    cache = tmp_path / "weights.cache"
    for shared in (False, True):
        runtime.compile_model("test", backend, share=shared, cache_path=cache)
    assert len(seen) == 2
    for shared, options in zip([False, True], seen):
        assert options.gpu_options.constant_tensor_sharing == (shared and backend.startswith("gpu"))
        assert options.gpu_options.enforce_f32 == (backend == "gpu32")
        assert options.cpu_options.xnnpack_weight_cache_path == (
            str(cache) if shared and backend.startswith("cpu") else "")
        assert options.cpu_options.xnnpack_flags == (runtime.XNNPACK_FORCE_FP16 if backend == "cpu16" else None)


def test_linux_peak_ignores_rss_before_exec(tmp_path, monkeypatch):
    import sys
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux reports the high water mark for the current process image")
    import resource
    from types import SimpleNamespace
    from faster_tflite.cli import _share_run

    path = fc(tmp_path / "model")
    monkeypatch.setattr(resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=2**40))
    rows, _ = _share_run(path, ["main"], [], "cpu", 1, False)
    assert 0 < rows[0]["peak_rss_mib"] < 2**30


def test_time_threads(tmp_path, monkeypatch):
    from faster_tflite import cli as commands
    path = fc(tmp_path / "model")
    report = tmp_path / "times.json"
    threads = []

    def compile(*args, **kwargs):
        threads.append(kwargs["threads"])
        return runtime.compile_model(*args, **kwargs)

    monkeypatch.setattr(commands, "compile_model", compile)
    assert cli("time", path, "--threads", 4, "--rounds", 1, "--output", report) == 0
    assert threads == [4] and json.loads(report.read_text())["threads"] == 4


@pytest.mark.parametrize("arm", [False, True])
def test_no_weight_cache_with_half_precision(tmp_path, monkeypatch, capsys, arm):
    """LiteRT 2.5.0 aborts there on ARM, and would take the caller with it."""
    from faster_tflite import cli as commands
    seen = []

    def run(path, keys, inputs, backend, rounds, shared, threads):
        seen.append(backend)
        return [dict(signature=k, shared=shared, load_ms=1, peak_rss_mib=1, median_ms=1) for k in keys], set()

    monkeypatch.setattr(commands, "native", lambda: arm)
    monkeypatch.setattr(commands, "isolated", lambda _, *args: run(*args))
    model, marked = fc(tmp_path / "model"), tmp_path / "marked"
    assert cli("cpu16", model, marked) == 0
    assert "weight cache" in capsys.readouterr().out
    for path, backend, refused in ((marked, "cpu", arm), (model, "cpu16", arm), (model, "cpu", False)):
        seen.clear()
        code = cli("time", path, "--share", "--backend", backend, "--output", tmp_path / f"{path.name}-{backend}.json")
        assert (code, bool(seen)) == ((2, False) if refused else (0, True))
        assert ("weight cache" in capsys.readouterr().err) == refused

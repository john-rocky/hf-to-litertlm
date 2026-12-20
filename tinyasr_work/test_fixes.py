"""Offline regressions for export, the lock, phone staging, launcher and remote exit status."""

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from . import check, phone, route, run
from .decision import EXPECTED, HERE, PINS, identity
from .test_route import rows


def test_export_has_no_quantizer_import():
    tree = ast.parse((HERE / "export.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        assert all(name.split(".")[0] != "ai_edge_quantizer" for name in modules)


@pytest.mark.parametrize("storage", ["inline", "trailing", "shared"])
def test_fp16_weight_only(tmp_path, monkeypatch, storage):
    import flatbuffers
    from ai_edge_litert import schema_py_generated as schema
    from ai_edge_litert.interpreter import Interpreter

    monkeypatch.setitem(sys.modules, "ai_edge_quantizer", None)
    from .export import check_storage, fp16

    # A one-unit dense layer. Rounding the bias as well would change the result.
    model = schema.ModelT()
    model.version = 3
    model.buffers = [schema.BufferT() for _ in range(3)]
    value = np.array([1.0001], "<f4").view(np.uint8)
    if storage == "trailing":
        model.buffers[1].offset = 1024
        model.buffers[1].size = value.size
    else:
        model.buffers[1].data = value
    bias = 1 if storage == "shared" else 2
    model.buffers[bias].data = value
    graph = schema.SubGraphT()
    model.subgraphs = [graph]
    graph.inputs, graph.outputs = [0], [3]
    graph.tensors = []
    for i, buf in enumerate([0, 1, bias, 0]):
        tensor = schema.TensorT()
        tensor.name = f"t{i}"
        tensor.shape = [1] if i == 2 else [1, 1]
        tensor.buffer = buf
        graph.tensors.append(tensor)
    code = schema.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = schema.BuiltinOperator.FULLY_CONNECTED
    model.operatorCodes = [code]
    dense = schema.OperatorT()
    dense.inputs, dense.outputs = [0, 1, 2], [3]
    dense.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions
    dense.builtinOptions = schema.FullyConnectedOptionsT()
    graph.operators = [dense]
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    raw = builder.Output()
    if storage == "trailing":
        raw = raw.ljust(1024, b"\0") + value.tobytes()
    src, dst = tmp_path / "fp32.tflite", tmp_path / "fp16.tflite"
    src.write_bytes(raw)
    fp16(src, dst)
    check_storage(dst, "fp16")
    vm = Interpreter(model_path=str(dst))
    vm.allocate_tensors()
    vm.set_tensor(0, np.array([[2]], np.float32))
    vm.invoke()
    np.testing.assert_allclose(vm.get_tensor(3), [[3.0001]], rtol=1e-6)


def fake_build(out, monkeypatch, fail=False):
    src = out / "snapshot"
    src.mkdir(parents=True)
    hashes = {}
    for name in PINS["files"]:
        file = src / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
        hashes[name] = identity(file)["sha256"]
    monkeypatch.setitem(PINS, "files", hashes)
    args = SimpleNamespace(
        model=PINS["repo"],
        revision=PINS["revision"],
        pack=PINS["pack"],
        task=None,
        recipe_given=False,
        check=False,
    )
    info = SimpleNamespace(sha=args.revision, siblings=[SimpleNamespace(rfilename=k) for k in hashes])
    report = dict(model=args.model, revision=args.revision, decisions={})

    def tree(repo, revision, recursive):
        assert recursive and (repo, revision) == (args.model, args.revision)
        return [dict(path=k, sha256=v) for k, v in hashes.items()]

    def verify(report, api, model, sha, snapshot, files, cached):
        return api.list_repo_tree(model, revision=sha)

    cv = SimpleNamespace(
        hub_text=lambda *a: (HERE / "config.json").read_text(),
        COMMAND="python scripts/convert.py",
        write_report=lambda r: check.save(out / "convert_report.json", r),
        write_lock=check.save,
        write_json=check.save,
        LOCK_VERSION=1,
        download_source=lambda *a: (src, set()),
        verify_source=verify,
        toolchain_info=lambda: {},
        converter_info=lambda: {},
        failure=lambda *a, **k: dict(line="FAIL gate"),
        failure_fields=lambda: {},
    )
    records = rows()

    def child(cv, report, tmp, module, *args):
        if module == "clips":
            assert "CC BY 4.0" in (tmp / "check/NOTICE.txt").read_text()
            assert set(json.loads((tmp / "shards.json").read_text())) == set(PINS["fleurs"]["sha256"])
            for i, row in enumerate(records):
                x = np.zeros((run.WINDOW, 80), dtype="<f4")
                x[:16] = i + 1
                data = x.tobytes()
                (tmp / "check" / f"clip{i}.bin").write_bytes(struct.pack("<ii", 16, row["lang_id"]) + data)
                row["input_sha256"] = hashlib.sha256(data).hexdigest()
        elif module == "export":
            for name in run.graphs(args[0]):
                (tmp / "product" / name).write_text(name)
        elif args[0] == "fp16" and fail:
            records[-1]["fp16"]["ids"] = [5, 4]
        check.save(tmp / "rows.json", records)

    with patch.object(route, "worker", child), patch.object(route, "fetch_shard", return_value=src / "LICENSE"):
        rc = route.run(cv, args, report, info, SimpleNamespace(list_repo_tree=tree), out)
    assert rc == int(fail)
    return report


def test_failed_build(tmp_path, monkeypatch):
    (tmp_path / "TinyASR.lock.json").write_text("stale")
    report = fake_build(tmp_path, monkeypatch, True)
    assert report["status"] == "converted_gate_failed"
    assert not (tmp_path / "TinyASR.lock.json").exists()
    assert not json.loads((tmp_path / report["comparison"]).read_text())["passed"]
    assert not list(tmp_path.glob("*.tflite"))


@pytest.fixture
def desk(tmp_path, monkeypatch):
    out = tmp_path / "out"
    fake_build(out, monkeypatch)
    mock = tmp_path / "bin"
    mock.mkdir()
    for name in ("adb", "runner", "libLiteRt.so", "libLiteRtClGlAccelerator.so"):
        (mock / name).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(mock))
    monkeypatch.setenv("TINYASR_RUNNER", str(mock / "runner"))
    monkeypatch.setenv("TINYASR_RUNNER_LIBS", str(mock))
    monkeypatch.delenv("TINYASR_REMOTE_DIR", raising=False)
    return out


def test_lock(desk):
    lock = json.loads((desk / "TinyASR.lock.json").read_text())
    assert set(lock["artifacts"]) == {
        "run.py",
        "params.json",
        "tokens.json",
        "LICENSE",
        "NOTICE.txt",
        *run.graphs("fp32"),
        *run.graphs("fp16"),
    }
    assert lock["bundle"]["sha256"] == identity(desk / "artifacts.json")["sha256"]
    assert lock["checks"] == {p.name: identity(p) for p in (desk / "check").iterdir()}
    assert lock["gate"]["matches"] == dict(fp32=25, fixed=25, fp16=25)
    assert "--pack en-es-it-pt" in lock["command"]
    assert len(lock["source"]["files"]) == len(PINS["files"])


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "TinyASR runner rc=",
        "TinyASR runner rc=-1",
        "TinyASR runner rc=0 extra",
        "logTinyASR runner rc=0",
        " TinyASR runner rc=0",
        "TinyASR runner rc=0\nTinyASR runner rc=0",
        "TinyASR runner rc=9\nTinyASR runner rc=0",
        "TinyASR runner rc=256",
        "TinyASR runner rc=0\rjunk",
    ],
)
def test_bad_marker(bad):
    with pytest.raises(ValueError):
        phone.runner_rc(bad)


def test_marker():
    assert phone.runner_rc("start\nTinyASR runner rc=0\r\n") == 0
    assert phone.runner_rc("TinyASR runner rc=124\n") == 124


def deep_json():
    depth = 10_000
    return "[" * depth + "]" * depth


@pytest.mark.parametrize(
    "change",
    [
        "remote",
        "source",
        "variant",
        "graph",
        "comparison",
        "deep_json",
        "clip",
        "header",
        "padding",
        "nan",
        "reference",
        "missing_runner",
        "missing_library",
        "failed_gate",
    ],
)
def test_no_transfer(desk, monkeypatch, change):
    lockfile = desk / "TinyASR.lock.json"
    lock = json.loads(lockfile.read_text())
    comp = desk / "check/comparison.json"
    data = json.loads(comp.read_text())
    path = desk / "check/clip0.bin"
    if change == "remote":
        monkeypatch.setenv("TINYASR_REMOTE_DIR", "/data/local/tmp/../other")
    elif change == "missing_runner":
        monkeypatch.delenv("TINYASR_RUNNER")
    elif change == "missing_library":
        (Path(os.environ["TINYASR_RUNNER_LIBS"]) / "libLiteRtClGlAccelerator.so").unlink()
    elif change == "source":
        lock["source"]["revision"] = "wrong"
    elif change == "variant":
        lock["recipe"]["export"]["phone_graphs"]["fp16"] = run.graphs("fp32")
    elif change == "graph":
        (desk / "decoder.fp16.tflite").write_bytes(b"wrong")
    elif change == "comparison":
        comp.write_text("{}")
    elif change == "deep_json":
        (desk / "convert_report.json").write_text(deep_json())
    elif change == "clip":
        shutil.copyfile(desk / "check/clip1.bin", path)
    elif change == "failed_gate":
        lock["gate"]["passed"] = False
    else:
        if change == "reference":
            data["rows"][-1]["pytorch"]["ids"] = [3, 4]
        else:
            raw = bytearray(path.read_bytes())
            if change == "header":
                raw[4] = 1
            else:
                struct.pack_into(
                    "<f", raw, -4 if change == "padding" else 8, 1 if change == "padding" else float("nan")
                )
            path.write_bytes(raw)
            data["rows"][0]["input_sha256"] = hashlib.sha256(raw[8:]).hexdigest()
            lock["checks"][path.name] = identity(path)
        check.save(comp, data)
        lock["checks"][comp.name] = identity(comp)
    check.save(lockfile, lock)
    verdict = desk / "check/phone_fp16_gpu.json"
    verdict.write_text('{"passed":true}')
    with patch.object(phone.subprocess, "run", side_effect=AssertionError("unexpected transfer")):
        assert phone.main("serial", desk, "gpu", "fp16") == 2
    assert not verdict.exists()


@pytest.mark.parametrize("operation", ["remove stale phone verdict", "write phone log", "write phone verdict"])
def test_phone_io_error(desk, capsys, monkeypatch, operation):
    verdict = desk / "check/phone_fp16_cpu.json"
    if operation.startswith("remove"):
        verdict.mkdir()
    elif operation.endswith("log"):
        verdict.with_suffix(".log").mkdir()
    else:
        monkeypatch.setattr(check, "save", Mock(side_effect=OSError("disk full")))
    with patch.object(phone.subprocess, "run", side_effect=OSError("adb unavailable")) as adb:
        assert phone.main("serial", desk, "cpu", "fp16") != 0
    if operation.startswith("remove"):
        adb.assert_not_called()
    output = capsys.readouterr()
    assert f"Cannot {operation}" in output.err and "PASS" not in output.out


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "gpu",
        "mkdir",
        "push",
        "shell",
        "probe_disconnect",
        "remote_missing",
        "remote_empty",
        "runner",
        "marker",
        "duplicate",
        "carriage_return",
        "pull",
        "cleanup",
        "missing",
        "wrong",
        "invalid",
        "bad_length",
        "wrong_clip",
        "malformed",
        "deep_json",
        "time",
        "rss",
        "delegate",
        "partial_gpu",
        "replace",
    ],
)
def test_phone(desk, case):
    backend = "gpu" if case in ("gpu", "partial_gpu") else "cpu"
    variant = "fp32" if case == "cpu" else "fp16"
    calls = []
    run_shell = subprocess.run
    remote = desk / "device"
    remote.mkdir()

    def simulate(cmd, **kw):
        assert cmd[:3] == ["adb", "-s", "serial"]
        assert not any(kw.get(k) for k in ("text", "universal_newlines", "encoding", "errors"))
        op, src = cmd[3:5]
        calls.append((op, src))
        rc, text = 0, ""
        if op == "shell" and "./run " in src:
            assert src.endswith('rc=$?; echo; echo "TinyASR runner rc=$rc"')
            assert f"./run {backend} " in src and f" {len(EXPECTED)}; " in src
            if case == "shell":
                rc = 6
            if case != "delegate":
                n = 2 if case == "partial_gpu" else 3
                text += "".join(f"TinyASR delegate {p} {backend} {n} 3 1\n" for p in run.PARTS)
            text += "".join(
                f"TinyASR invoke {i} 0.1 {0 if case == 'rss' else 500}\n" for i in range(len(EXPECTED))
            )
            if case == "time":
                text = text.replace("0.1", "nan")
            if case != "marker":
                text += f"TinyASR runner rc={7 if case == 'runner' else 0}\n"
            if case == "duplicate":
                text += "TinyASR runner rc=0\n"
            if case == "carriage_return":
                text = text.replace("rc=0\n", "rc=0\rjunk\n")
        elif op == "shell" and src.startswith("cd "):
            if case == "probe_disconnect":
                return subprocess.CompletedProcess(cmd, 255, stdout=b"device offline")
            for i in range(len(EXPECTED)):
                if i == len(EXPECTED) - 1 and case == "remote_missing":
                    continue
                empty = i == len(EXPECTED) - 1 and case == "remote_empty"
                (remote / f"clip{i}.json").write_text("" if empty else "{}")
            # Execute the phone's actual file checks in the fake device directory.
            return run_shell(["/bin/sh", "-c", src.replace(src.split()[1], ".")], cwd=remote, **kw)
        elif op == "shell" and src.startswith("mkdir ") and case == "mkdir":
            rc = 5
        elif op == "shell" and src.startswith("rm ") and case == "cleanup":
            rc = 9
        elif op == "push":
            if case == "push":
                rc = 4
            if case == "replace":
                (desk / "encoder.fp16.tflite").write_text("changed")
            if src.endswith(".tflite"):
                assert Path(src).read_text() == Path(src).name and f".{variant}." in src
        elif op == "pull":
            assert any(op == "shell" and s.startswith("cd ") and "./run " not in s for op, s in calls)
            path = Path(cmd[-1])
            i = int(path.stem[4:])
            result = dict(clip=i, length=2, ids=[12, 4])
            if i == len(EXPECTED) - 1:
                if case == "wrong":
                    result["ids"] = [13, 4]
                if case == "invalid":
                    result["ids"] = [True, 4]
                if case == "bad_length":
                    result["length"] = 1
                if case == "wrong_clip":
                    result["clip"] = 0
                if case == "pull":
                    rc = 8
            if case == "malformed":
                path.write_text("{")
            elif case == "deep_json" and i == len(EXPECTED) - 1:
                path.write_text(deep_json())
            elif case != "missing":
                check.save(path, result)
        return subprocess.CompletedProcess(cmd, rc, stdout=text.encode())

    with patch.object(phone.subprocess, "run", side_effect=simulate):
        rc = phone.main("serial", desk, backend, variant)
    result = json.loads((desk / f"check/phone_{variant}_{backend}.json").read_text())
    passed = case in ("cpu", "gpu", "replace")
    assert result["passed"] == passed and rc == int(not passed)
    assert any(src.startswith("rm ") for _, src in calls) == (case != "mkdir")
    assert result["transport"] == "rc=" + str(dict(mkdir=5, push=4, shell=6, probe_disconnect=255, pull=8).get(case, 0))
    if case == "runner":
        assert result["runner"] == "rc=7"
    if case == "cleanup":
        assert result["cleanup"] == "rc=9"
    if case in ("remote_missing", "remote_empty"):
        assert result["runner"] == "rc=0" and "clip24.json" in result["error"]
    if case in ("time", "rss", "delegate", "partial_gpu"):
        assert result["error"] and result["measurements"] == {}
    if case in ("runner", "marker", "duplicate", "shell", "carriage_return", "probe_disconnect",
                "remote_missing", "remote_empty", "time", "rss", "delegate", "partial_gpu"):
        assert not any(op == "pull" for op, src in calls)
    if case == "carriage_return":
        assert b"TinyASR runner rc=0\rjunk\n" in (desk / "check/phone_fp16_cpu.log").read_bytes()
    if case == "deep_json":
        assert "recursion" in result["images"][EXPECTED[-1][0]]["error"]
    if passed:
        assert sum(op == "pull" for op, src in calls) == len(EXPECTED)
        assert len(result["images"]) == 25
        assert any(src.endswith("libLiteRtClGlAccelerator.so") for op, src in calls) == (backend == "gpu")


@pytest.mark.parametrize("serial", ["", "serial"])
def test_launcher_stale(tmp_path, serial):
    dest = tmp_path / "check"
    dest.mkdir()
    stale = dest / "phone_fp16_cpu.json"
    stale.write_text('{"passed":true}')
    other = dest / "phone_fp16_gpu.json"
    other.touch()
    result = subprocess.run(
        ["bash", HERE / "phone_check.sh", serial, tmp_path, "cpu", "fp16"],
        env=dict(os.environ, PYTHON=shutil.which("false")),
    )
    assert result.returncode == 2 and not stale.exists() and other.exists()


def test_phone_log_written_as_utf8():
    import pathlib
    from . import phone

    source = pathlib.Path(phone.__file__).read_text(encoding="utf-8")
    assert 'log.write_text("\\n".join(logs), encoding="utf-8")' in source

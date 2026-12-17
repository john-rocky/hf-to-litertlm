"""Offline entry, CPU scoring and Android transport tests for the streaming recognizer."""
import datetime
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert

MODEL = "Trelis/streaming-transcription-1"
PIN = "653644a05787ee9443c39587f748c41a292c4f36"
WORK = ROOT / "trelis_stream_work"


def cli(out, *flags, model=MODEL, revision=PIN):
    argv = ["convert.py", model, "--out", str(out), *flags]
    if revision:
        argv.extend(["--revision", revision])
    info = SimpleNamespace(sha=PIN, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           gated=False, siblings=[SimpleNamespace(rfilename="model.safetensors")])
    with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
          patch.object(convert, "hub_text", return_value='{"model_type":"qwen3_asr"}'),
          patch("huggingface_hub.HfApi.model_info", return_value=info) as peek,
          patch("huggingface_hub.hf_hub_download", side_effect=AssertionError),
          patch("huggingface_hub.snapshot_download", side_effect=AssertionError),
          patch.dict(os.environ, {convert.CAPPED_CHILD_ENV: "1"}), pytest.raises(SystemExit) as stop):
        convert.main()
    if model == MODEL:
        peek.assert_not_called()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("flags,recipe", [([], "int8"), (["--task", "asr", "--recipe", "float32"], "float32")])
def test_dispatch(tmp_path, flags, recipe):
    rc, r = cli(tmp_path, "--check", *flags)
    assert rc == 0 and r["status"] == "accepted" and r["recipe"] == recipe
    assert r["decisions"]["route"] == "trelis_stream" and r["decisions"]["task"] == "asr"


@pytest.mark.parametrize("rev", [None, "main", PIN[:8], "a" * 40])
def test_exact_pin(tmp_path, rev):
    rc, r = cli(tmp_path, "--check", revision=rev)
    assert rc == 2 and r["refusal"]["reason"] == "trelis_source"


def test_other_qwen3_asr(tmp_path):
    rc, r = cli(tmp_path, "--check", "--task", "asr", model="other/streaming-transcription-1")
    assert rc == 2 and r["refusal"]["reason"] == "asr_unsupported"


def test_only_hashed_files_reach_the_loaders(tmp_path):
    import trelis_stream_route as route
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name in ("config.json", "tokenizer.json"):
        (snapshot / name).write_text(name)
    folder = route.verified_only(snapshot, {"config.json": "0"}, tmp_path / "source")
    assert [p.name for p in folder.iterdir()] == ["config.json"]
    assert (folder / "config.json").read_text() == "config.json"


@pytest.mark.parametrize("flags,reason", [
    (["--task", "text"], "task"), (["--int4"], "precision"), (["--recipe", "gpu"], "precision"),
    (["--recipe", "fp16"], "precision"), (["--recipe", "float16"], "precision"),
    (["--reference", "x.json"], "check"), (["--recipe", "int8-wo"], "precision"), (["--smoke"], "check"), (["--curated"], "check"),
    (["--source-check"], "check"), (["--gate-script", "other.py"], "check"), (["--voice", "x"], "check"),
])
def test_unsupported_options(tmp_path, flags, reason):
    rc, r = cli(tmp_path, *flags)
    assert rc == 2 and r["refusal"]["reason"] == "trelis_" + reason
    assert r["failure"]["line"].startswith("FAIL ")
    if "gpu" in flags:
        detail = r["refusal"]["detail"]
        assert "CPU only" in detail and "GPU is unverified" in detail and "Pixel" not in detail


def test_digest_before_weights(tmp_path):
    import trelis_stream_route as route
    bad = tmp_path / "bad"
    bad.write_text("changed")
    with (patch("huggingface_hub.hf_hub_download", return_value=str(bad)) as fetch,
          patch.object(convert, "_REPORT", None), pytest.raises(SystemExit) as stop):
        report = dict(output_dir=str(tmp_path), decisions={})
        route.source(convert, report)
    assert stop.value.code == 2 and report["refusal"]["reason"] == "trelis_digest"
    assert fetch.call_count == 1 and "model.safetensors" not in fetch.call_args.args


def scores():
    from trelis_stream_work.check import CASES
    return [dict(id=key, words=25, original_words=25, original_edits=1, litert_edits=1,
                 versus_original=0, lost_text=False) for key in CASES]


@pytest.mark.parametrize("field,limit", [("litert_edits", 10), ("versus_original", 20)])
@pytest.mark.parametrize("diff", [-1, 0, 1])
def test_inclusive_corpus_limits(field, limit, diff):
    from trelis_stream_work.check import passed
    rows = scores()
    rows[0][field] += limit + diff
    assert passed(rows) == (diff <= 0)


@pytest.mark.parametrize("issue", ["missing", "duplicate", "empty", "all_empty"])
def test_gate_incomplete_or_empty(issue):
    from trelis_stream_work.check import passed
    rows = scores()
    if issue == "missing":
        rows.pop()
    elif issue == "duplicate":
        rows[-1] = rows[0]
    elif issue == "empty":
        rows[0]["lost_text"] = True
    else:
        for row in rows:
            row["original_words"] = 0
    assert not passed(rows)


def test_normalization_and_lost_text():
    from trelis_stream_work.check import score
    row = score("case", "It's me, 12", "IT'S me 12!", "its me 12.")
    assert row["original_edits"] == 0 and row["litert_edits"] == row["versus_original"] == 1
    assert score("case", "hello", "hello", "  ")["lost_text"]
    assert not score("case", "hello", "", "")["lost_text"]


# Map only the generated device directory into a private temporary tree. Run the
# real checksum command and a tiny stand-in for the native runner there.
ADB = r"""#!/bin/bash
set -eu
[[ "$1" == -s && "$2" == TEST ]]
shift 2
echo "$*" >> "$FAKE/log"
case "$1" in
  get-state) [[ "$MODE" != missing ]] && echo device || exit 1 ;;
  shell)
    command=${2//\/data\/local\/tmp/$FAKE\/phone}
    if [[ "$MODE" == term_mkdir && "$command" == mkdir* ]]; then
      bash -ec "$command"
      touch "$FAKE/created"
      while [[ ! -f "$FAKE/resume" ]]; do sleep 0.01; done
      exit
    fi
    if [[ "$MODE" == term_runner && "$command" == *'./runner'* ]]; then
      touch "$FAKE/ran"
      exec sleep 60
    fi
    bash -ec "$command" ;;
  push)
    [[ "$MODE" != push ]] || exit 1
    dst=${3//\/data\/local\/tmp/$FAKE\/phone}
    [[ "$0" != *.exe || "$2" == WIN:* ]]
    cp "${2#WIN:}" "$dst"
    if [[ "$MODE" == sum && "$dst" == *.tflite ]]; then echo x >> "$dst"; fi ;;
  pull)
    [[ "$MODE" != pull && ( "$0" != *.exe || "$3" == WIN:* ) ]]
    cp "${2//\/data\/local\/tmp/$FAKE\/phone}" "${3#WIN:}" ;;
  *) exit 1 ;;
esac
"""


@pytest.fixture
def phone_run(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Keep the fake transport isolated even on hosts with a real adb installed.
    for name in ("bash", "dirname", "cp", "cat", "sha256sum", "chmod", "mkdir", "rm", "touch", "sleep"):
        (bin_dir / name).symlink_to(shutil.which(name))
    python = bin_dir / "python3"
    python.write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    adb = bin_dir / "adb"
    adb.write_text(ADB)
    adb.chmod(0o755)

    out = tmp_path / "test output"
    check, kit = out / "check", out / "phone"
    check.mkdir(parents=True)
    kit.mkdir()
    phone = tmp_path / "phone"
    phone.mkdir()
    (phone / "unrelated").touch()
    names = ["audio", "embed", "head", *(f"block{i}" for i in range(7))]
    artifacts = {}
    for name in [*(n + ".tflite" for n in names), "tables.bin", "tokens.bin"]:
        (out / name).write_bytes(b"x")
        artifacts[name] = dict(size=1, sha256=hashlib.sha256(b"x").hexdigest())
    lock = out / "streaming-transcription-1.lock.json"
    (out / "convert_report.json").write_text(json.dumps(dict(status="converted_pass", lock=lock.name,
                                                              decisions=dict(route="trelis_stream"), recipe="int8")))
    lock.write_text(json.dumps(dict(artifacts=artifacts, recipe=dict(id="int8"))))
    (kit / "libLiteRt.so").touch()
    runner = kit / "runner"
    cases = [f"1089-134686-{i:04d}" for i in range(10)]
    lines = []
    for key in cases:
        pcm = np.zeros(16000, dtype="<i2")
        np.savez(check / f"{key}.input.npz", pcm=pcm)
        ref = dict(id=key, samples=len(pcm), transcript="hello", tokens=[42], original="hello",
                   pcm_sha256=hashlib.sha256(pcm).hexdigest())
        (check / f"{key}.reference.json").write_text(json.dumps(ref))
        row = dict(ref, wall_s=0.5, mode="cpu4", cpu_threads=4)
        if key == cases[0]:
            row["transcript"] = "${TRANSCRIPT:-hello}"
        lines.append(json.dumps(row))
    runner.write_text('#!/bin/bash\ntouch "$FAKE/ran"\n[[ "$MODE" != runner ]] || exit 1\n'
                      'cat <<EOF\n' + "\n".join(lines) + "\nEOF\n")
    env = dict(os.environ, MODE="ok", FAKE=str(tmp_path), PATH=str(bin_dir), HOME=str(tmp_path))
    for name in ("TRELIS_REMOTE_DIR", "TRELIS_RUNNER", "TRELIS_RUNNER_LIBS", "UV_PROJECT_ENVIRONMENT", "TRANSCRIPT"):
        env.pop(name, None)
    return SimpleNamespace(out=out, check=check, kit=kit, lock=lock.name, phone=phone, root=tmp_path,
                           adb=adb, env=env, cases=cases, log=tmp_path / "log", ran=tmp_path / "ran")


def phone_command(run, backend="cpu", variant="int8"):
    return [WORK / "phone_check.sh", "TEST", run.out, backend, variant]


def phone_result(run, backend="cpu", variant="int8"):
    return json.loads((run.out / "check" / f"phone_{variant}_{backend}.json").read_text())


@pytest.mark.parametrize("mode", ["ok", "missing", "push", "sum", "runner", "pull", "wrong", "gpu", "collision"])
def test_phone(phone_run, mode):
    run = phone_run
    env = dict(run.env, MODE=mode)
    if mode == "wrong":
        env["TRANSCRIPT"] = "wrong"
    if mode == "collision":
        env["TRELIS_REMOTE_DIR"] = "/data/local/tmp/existing"
        (run.phone / "existing").mkdir()
        (run.phone / "existing/keep").touch()
    backend = "gpu" if mode == "gpu" else "cpu"
    proc = subprocess.run(phone_command(run, backend), env=env, text=True, capture_output=True, timeout=15)
    assert proc.returncode == (0 if mode == "ok" else 1), proc.stderr
    expected = {"unrelated", "existing"} if mode == "collision" else {"unrelated"}
    assert {p.name for p in run.phone.iterdir()} == expected
    assert run.ran.exists() == (mode in ("runner", "pull", "wrong", "ok"))
    report = phone_result(run, backend)
    assert report["passed"] == (mode == "ok")
    if mode == "gpu":
        assert "CPU only" in proc.stderr and "GPU is unverified" in proc.stderr and "Pixel" not in proc.stderr
        assert not run.log.exists()
        return
    log = run.log.read_text()
    assert ("rm -rf" in log) == (mode not in ("missing", "collision"))
    if mode == "collision":
        assert (run.phone / "existing/keep").is_file() and "push " not in log
    if mode == "runner":
        assert report["runner"] == "rc=1"
    if mode in ("ok", "wrong"):
        assert "mkdir /data/local/tmp/trelis-" in log
        assert report["runner"] == "rc=0" and set(report["images"]) == set(run.cases)
        first = report["images"][run.cases[0]]
        assert first["word_edits"] == int(mode == "wrong") and first["identical_token_ids"]
        assert first["seconds_per_audio_second"] == 0.5


def test_staged_phone_run(phone_run):
    run = phone_run
    stage = run.root / "staged"
    stage.mkdir()
    os.link(run.out / "head.tflite", stage / "head.tflite")
    for name in ("audio.tflite", "embed.tflite", *(f"block{i}.tflite" for i in range(7)),
                 "tables.bin", "tokens.bin", "convert_report.json", run.lock):
        shutil.copyfile(run.out / name, stage / name)
    shutil.copytree(run.check, stage / "check")
    runner = run.root / "external android runner"
    run.kit.joinpath("runner").rename(runner)
    libs = run.root / "external libs"
    run.kit.rename(libs)
    run.out = stage
    remote = "/data/local/tmp/autoloop-tflite-a0"
    env = dict(run.env, TRELIS_REMOTE_DIR=remote, TRELIS_RUNNER=str(runner), TRELIS_RUNNER_LIBS=str(libs))
    proc = subprocess.run(phone_command(run), cwd=run.root, env=env, text=True, capture_output=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    assert phone_result(run)["passed"] and not (run.check / "phone_int8_cpu.json").exists()
    log = run.log.read_text()
    assert f"mkdir {remote}\n" in log and f"rm -rf {remote}\n" in log
    assert f"push {runner} {remote}/runner\n" in log
    assert f"push {libs}/libLiteRt.so {remote}/libLiteRt.so\n" in log
    assert not (run.phone / Path(remote).name).exists()


@pytest.mark.parametrize("remote", ["", "/data/local/tmp/", "/data/local/tmp/..", "/data/local/tmp/a/b",
                                   "/data/local/tmp/a;echo x", "/data/local/tmp/a\n", "/tmp/trelis"])
def test_invalid_remote(phone_run, remote):
    run = phone_run
    proc = subprocess.run(phone_command(run), env=dict(run.env, TRELIS_REMOTE_DIR=remote),
                          text=True, capture_output=True, timeout=15)
    assert proc.returncode == 1 and "TRELIS_REMOTE_DIR" in proc.stderr
    assert not run.log.exists() and not phone_result(run)["passed"]


@pytest.mark.parametrize("name,variable", [("runner", "TRELIS_RUNNER"), ("libLiteRt.so", "TRELIS_RUNNER_LIBS")])
@pytest.mark.parametrize("override", [None, "", "missing override"])
def test_missing_runtime(phone_run, name, variable, override):
    run = phone_run
    env = run.env.copy()
    if override is None:
        (run.kit / name).unlink()
    else:
        env[variable] = str(run.root / override) if override else ""
    proc = subprocess.run(phone_command(run), env=env, text=True, capture_output=True, timeout=15)
    assert proc.returncode == 1 and not run.log.exists()
    assert not phone_result(run)["passed"]
    assert ("phone/build.sh" if override is None else variable) in proc.stderr


@pytest.mark.parametrize("broken_wslpath", [False, True])
def test_windows_adb(phone_run, broken_wslpath):
    run = phone_run
    run.adb.rename(run.adb.with_name("adb.exe"))
    wslpath = run.adb.with_name("wslpath")
    wslpath.write_text('#!/bin/bash\n[[ "$1" == -w && "$2" == /* && "$2" != /data/local/tmp/* ]] || exit 1\n'
                       + ('exit 2\n' if broken_wslpath else 'printf "WIN:%s\\n" "$2"\n'))
    wslpath.chmod(0o755)
    proc = subprocess.run(phone_command(run), env=run.env, text=True, capture_output=True, timeout=15)
    assert proc.returncode == int(broken_wslpath), proc.stderr
    assert phone_result(run)["passed"] == (not broken_wslpath)
    log = run.log.read_text()
    assert "rm -rf /data/local/tmp/trelis-" in log
    if not broken_wslpath:
        assert f"push WIN:{run.out}/audio.tflite /data/local/tmp/" in log
        assert "/result.jsonl WIN:" in log


def test_adb_missing_from_path(phone_run):
    run = phone_run
    run.adb.unlink()
    proc = subprocess.run(phone_command(run), env=run.env, text=True, capture_output=True, timeout=15)
    assert proc.returncode == 1 and "adb or adb.exe is required on PATH" in proc.stderr
    assert not run.log.exists() and not phone_result(run)["passed"]


@pytest.mark.parametrize("phase,marker", [("mkdir", "created"), ("runner", "ran")])
@pytest.mark.parametrize("process_group", [False, True])
def test_sigterm(phone_run, phase, marker, process_group):
    run = phone_run
    remote = "/data/local/tmp/term-check"
    env = dict(run.env, MODE=f"term_{phase}", TRELIS_REMOTE_DIR=remote)
    with subprocess.Popen(phone_command(run), env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True) as proc:
        try:
            deadline = time.monotonic() + 10
            while not (run.root / marker).exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert (run.root / marker).is_file() and (run.phone / "term-check").is_dir()
            if process_group:
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.send_signal(signal.SIGTERM)
            (run.root / "resume").touch()
            _, stderr = proc.communicate(timeout=10)
        finally:
            (run.root / "resume").touch()
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
    assert proc.returncode == 1 and "SIGTERM" in stderr
    assert f"rm -rf {remote}\n" in run.log.read_text()
    assert {p.name for p in run.phone.iterdir()} == {"unrelated"}
    report = phone_result(run)
    assert report.pop("runner") in ("not run", "rc=-15")
    assert report == dict(backend="cpu", variant="int8", passed=False, images={}, error="interrupted by SIGTERM")


@pytest.mark.parametrize("verdict,code,status", [
    (True, 0, "converted_pass"), (False, 1, "converted_gate_failed"), (None, 0, "built"),
])
def test_status_and_replay(tmp_path, verdict, code, status):
    import trelis_stream_route as route
    import verify_lock
    snapshot = tmp_path / "source"
    snapshot.mkdir()
    for name in ("LICENSE", "streaming_config.json"):
        (snapshot / name).touch()

    def execute(cmd, **kwargs):
        if route.WORK / "export.py" in cmd:
            cmd[-2].write_bytes(b"graph")
        if "litert" in cmd:
            (cmd[-2] / "asr_gate.json").write_text(json.dumps({"summary": {
                "pass": verdict, "litert_wer": 0.03, "wer_vs_original": 0.01, "lost_text": int(not verdict)}}))
        return SimpleNamespace(returncode=0)

    out = tmp_path / "out"
    with (patch.object(route, "source", return_value=(snapshot, {"LICENSE": "0", "streaming_config.json": "0"})),
          patch.object(route, "archive", return_value="fixture") as clips,
          patch.object(convert, "converter_info", return_value={"repo_commit": "abc"}),
          patch.object(route.subprocess, "run", side_effect=execute)):
        rc, report = cli(out, *(["--no-gate"] if verdict is None else []))
    assert clips.call_count == int(verdict is not None)
    assert rc == code and report["status"] == status
    if code:
        assert report["failure"]["line"].startswith("FAIL gate:")
    assert report["lock"] == "streaming-transcription-1.lock.json"
    lock = json.loads((out / report["lock"]).read_text())
    assert lock["converter"]["repo_commit"] == "abc"
    assert verify_lock.conversion_args(lock["command"]) == [MODEL, "--revision", PIN, "--task", "asr", "--recipe", "int8"]
    assert sum(k.endswith(".tflite") for k in lock["artifacts"]) == 10
    for name, spec in lock["artifacts"].items():
        assert Path(name).name == name and spec["sha256"] == convert.sha256_file(out / name)
        assert spec["size"] == (out / name).stat().st_size


def test_corrupt_clip_cache(tmp_path, monkeypatch):
    import trelis_stream_route as route
    monkeypatch.setattr("huggingface_hub.constants.HF_HOME", str(tmp_path))
    cache = tmp_path / "trelis-stream"
    cache.mkdir()
    (cache / "test-clean.tar.gz").write_bytes(b"corrupt")
    with (patch.object(convert, "_REPORT", None), patch.object(route, "urlopen", side_effect=AssertionError),
          pytest.raises(SystemExit) as stop):
        route.archive(convert)
    assert stop.value.code == 3

"""Check the converter entry point, packaged files and retained comparison data offline."""
import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
ASR = "automatic-speech-recognition"
RNNT = b"decoder:\n  _target_: nemo.collections.asr.modules.RNNTDecoder\n"


def test_payload_import(tmp_path):
    payload, manifest = runpy.run_path(str(ROOT / "pypi/build.py"))["payload_zip"]()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(tmp_path)
    subprocess.run([sys.executable, "-I", "-c", """
import sys
sys.path[:0] = ["scripts", "."]
import convert, haas_route
from haas_work import archive, build, check, phone
assert haas_route.WORK == convert.REPO_ROOT / "haas_work"
assert archive.shapes(["default"], False)
"""], cwd=tmp_path, check=True)
    for pattern in ("*", "reference/*"):
        for path in (ROOT / "haas_work").glob(pattern):
            if path.is_file():
                assert path.relative_to(ROOT).as_posix() in manifest["files"]


def write_nemo(path, config, prefix="", extra=None):
    with tarfile.open(path, "w") as tar:
        files = {"model_config.yaml": config, "model_weights.ckpt": b"", "tokenizer.model": b""}
        for name, content in (files | (extra or {})).items():
            entry = tarfile.TarInfo(prefix + name)
            entry.size = len(content)
            tar.addfile(entry, io.BytesIO(content))


def convert_nemo(tmp_path, *args, tags=(), pipeline=ASR, config=RNNT, prefix="", preflight=0,
                 sidecars=(), extra=None, damaged=False):
    import convert
    import huggingface_hub

    name = "weights.nemo"
    path = tmp_path / name
    write_nemo(path, config, prefix, extra)
    if damaged:
        # Corrupt the compressed weights after the config and checkpoint header.
        path.write_bytes(gzip.compress(path.read_bytes()[:1536]) + gzip.compress(b"")[:10] + b"\x07")
    info = SimpleNamespace(sha="a"*40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=f) for f in [name, *sidecars]],
                           tags=tags, pipeline_tag=pipeline)
    events = []
    run = subprocess.run

    def invoke(command, *a, **kw):
        if "--preflight" in command:
            events.append("preflight")
            return subprocess.CompletedProcess(command, preflight, "", "FAIL smoke: preflight")
        return run(command, *a, **kw)

    def download(report, model, sha, names):
        events.append(("download", names))
        return tmp_path, set()

    def verify(report, api, model, sha, snap, names, cached):
        events.append(("verify", names))
        return [{"path": name}]

    with (patch.object(huggingface_hub.HfApi, "model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=None),
          patch.object(convert, "_REPORT", None), patch.object(subprocess, "run", invoke),
          patch.object(convert, "download_source", download), patch.object(convert, "verify_source", verify),
          patch.object(sys, "argv", ["convert.py", "sample/arbitrary", "--out", str(tmp_path), *args]),
          pytest.raises(SystemExit) as stop):
        convert.main()
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text()), events


@pytest.mark.parametrize("prefix", ["", "dir/"])
def test_japanese_rnnt_check(tmp_path, prefix):
    rc, report, events = convert_nemo(tmp_path, "--check", tags=["ja", ASR], prefix=prefix)
    assert (rc, report["status"], events) == (0, "accepted", [])
    assert report["decisions"]["model_type"] == "parakeet_tdt"
    assert "download" not in report


@pytest.mark.parametrize("tag,pipeline", [("ja", None), ("kda", "text-generation")])
def test_unclassified_nemo(tmp_path, tag, pipeline):
    rc, report, events = convert_nemo(tmp_path, tags=[tag], pipeline=pipeline, prefix="dir/")
    assert (rc, report["refusal"]["reason"], events) == (2, "no_weights", [])


def test_english_parakeet_preflight(tmp_path):
    rc, report, events = convert_nemo(tmp_path, tags=["en", ASR], preflight=1)
    assert (rc, report["failure"]["stage"], events) == (3, "engine-load", ["preflight"])


FETCH = ["preflight", ("download", ["weights.nemo"]), ("verify", ["weights.nemo"])]


@pytest.mark.parametrize("prefix", ["", "dir/"])
def test_legacy_nemo_reader(tmp_path, prefix):
    # Use the real reader. The alias is valid for NeMo, and the missing durations should be its refusal.
    extra = {f"asset{i}": b"" for i in range(65)}
    rc, report, events = convert_nemo(tmp_path, tags=["en", ASR], prefix=prefix, extra=extra,
                                      sidecars=["other.ort"], config=RNNT + b"labels: &labels [x]\ncopy: *labels\n")
    assert (rc, report["refusal"]["reason"], events) == (2, "asr_unsupported", FETCH)
    assert "no TDT durations" in report["refusal"]["detail"]
    record = json.loads((tmp_path / "asr_work/hf/nemo.json").read_text())
    assert record["picked"]["config"] == prefix + "model_config.yaml"


def test_damaged_rnnt(tmp_path):
    rc, report, events = convert_nemo(tmp_path, damaged=True, extra={"model_weights.ckpt": bytes(16384)})
    assert (rc, report["failure"]["stage"], events) == (3, "convert", FETCH)
    assert "nemo_to_hf.py" in report["failure"]["line"]


@pytest.mark.parametrize("flags,reason", [
    (["--recipe", "float32"], "unsupported_recipe"),
    (["--task", "asr", "--recipe", "float32"], "asr_recipe"),
    (["--recipe", "fp16"], "unsupported_recipe"),
    (["--recipe", "int4"], "asr_recipe"),
])
def test_nemo_recipe_refusal(tmp_path, flags, reason):
    rc, report, events = convert_nemo(tmp_path, *flags, tags=["ja", "kda"])
    assert (rc, report["refusal"]["reason"], events) == (2, reason, [])


def kda_config():
    cfg = json.loads((ROOT / "haas_work/layout.json").read_text())
    cfg["tokenizer"] = dict(type="bpe", model_path="nemo:tokenizer.model")
    return json.dumps(cfg).encode()


@pytest.mark.parametrize("flags,pipeline", [([], ASR), (["--task", "asr"], None)])
def test_kda_after_verification(tmp_path, flags, pipeline):
    import haas_route
    with patch.object(haas_route, "run", return_value=0) as route:
        rc, _, events = convert_nemo(tmp_path, *flags, pipeline=pipeline, config=kda_config())
    assert (rc, events) == (0, FETCH)
    route.assert_called_once()
    assert route.call_args.args[-2:] == (tmp_path / "weights.nemo", [{"path": "weights.nemo"}])


@pytest.mark.parametrize("file", ["model.ort", "model.PTE", "other.mlmodel", "model.bin", "weights.unknown"])
@pytest.mark.parametrize("inside", [False, True])
def test_converted_sidecar(tmp_path, file, inside):
    sidecar = dict(extra={file: b""}) if inside else dict(sidecars=["sub/" + file])
    rc, report, _ = convert_nemo(tmp_path, config=kda_config(), **sidecar)
    assert rc == 2
    assert file in report["refusal"]["detail"]
    assert "converted" in report["refusal"]["detail"]


def test_second_archive(tmp_path):
    rc, report, _ = convert_nemo(tmp_path, config=kda_config(), sidecars=["weights.NEMO"])
    assert (rc, report["refusal"]["reason"]) == (2, "haas_converted")
    assert "weights.NEMO" in report["refusal"]["detail"]


def test_comparison_digest(tmp_path, monkeypatch):
    import haas_route
    from haas_work import archive, build

    path = tmp_path / "check/comparison.json"

    def compare(*args):
        path.parent.mkdir()
        path.write_text('{"passed": true}\n')
        return {"pass": True}

    monkeypatch.setattr(archive, "read", lambda *args: ({}, b"", {}))
    monkeypatch.setattr(build, "shared", lambda *args: None)
    monkeypatch.setattr(haas_route, "compare", compare)
    rc, report, _ = convert_nemo(tmp_path, config=kda_config())
    assert rc == 0
    lock = json.loads(Path(report["lock"]).read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["gate"]["comparison_sha256"] == lock["gate"]["comparison_sha256"] == digest


def test_stale_pass(tmp_path, monkeypatch):
    monkeypatch.delenv("HAAS_RUNNER", raising=False)
    target = tmp_path / "check/phone_fp16_cpu.json"
    target.parent.mkdir()
    target.write_text('{"passed": true}')
    cmd = [sys.executable, ROOT / "haas_work/phone.py", "stub", tmp_path, "cpu", "fp16"]
    assert subprocess.run(cmd).returncode == 2
    assert not target.exists()


def test_launcher_failure(tmp_path, monkeypatch):
    target = tmp_path / "check/phone_fp16_cpu.json"
    target.parent.mkdir()
    target.write_text('{"passed": true}')
    launcher = tmp_path / "uv"
    monkeypatch.setenv("STALE", str(target))
    launcher.write_text('#!/bin/sh\nif [ -e "$STALE" ]; then touch "$STALE.seen"; fi\nexit 1\n')
    launcher.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    result = subprocess.run([ROOT / "haas_work/phone_check.sh", "stub", tmp_path, "cpu", "fp16"],
                            capture_output=True, text=True)
    assert not target.exists() and not Path(f"{target}.seen").exists()
    assert result.returncode == 2 and result.stderr.startswith("FAIL ")


def test_no_f32_phone(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    result = subprocess.run([ROOT / "haas_work/phone_check.sh", "stub", tmp_path, "cpu", "f32"],
                            capture_output=True, text=True)
    assert result.returncode == 2 and "FAIL usage" in result.stderr
    from haas_work import phone
    with pytest.raises(ValueError, match="fp16\\|int8"):
        phone.run("stub", tmp_path, "cpu", "f32")


@pytest.mark.parametrize("replace", ["input", "reference", "both", "report", "lock", "duplicate"])
def test_phone_substitution(tmp_path, monkeypatch, replace):
    from haas_work import phone
    from haas_work import transcribe

    monkeypatch.setitem(sys.modules, "transcribe", transcribe)
    monkeypatch.setattr(transcribe, "Text", lambda path: str)
    graphs = ["mel10_f32.tflite", "encoder10_fp16.tflite", "decoder_fp16.tflite"]
    decisions = dict(task="asr", route="haas_kda_tdt", phone_graphs=graphs, modes=["first", "second"])
    report = dict(status="converted_pass", recipe="fp16", decisions=decisions, lock="test.lock.json")
    artifacts = {}
    for name in [*graphs, "tokenizer.model"]:
        (tmp_path / name).touch()
        artifacts[name] = dict(sha256=hashlib.sha256(b"").hexdigest())
    lock = dict(artifacts=artifacts)
    check = tmp_path / "check"
    check.mkdir()
    names = list(map(str, range(10)))
    clips, rows = [], []
    for i, name in enumerate(names):
        x = np.full(320, i / 10, dtype="f")
        clips.append(dict(id=name, pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        rows.append(dict(id=name, litert_ids=[i]))
        np.save(check / f"{name}.input.npy", x)
        np.save(check / f"{name}.reference.npy", np.array([i], "i"))
    wrong = dict(rows=[dict(id=n, litert_ids=[0]) for n in names])
    comparisons = {"f32/first": wrong, "fp16/second": wrong, "fp16/first": dict(rows=rows[::-1])}

    def save(update):
        path = check / "comparison.json"
        path.write_text(json.dumps(dict(phone=names, clips=clips, comparisons=comparisons)))
        for key, record in (("report", report), ("lock", lock)):
            if key in update:
                record["gate"] = dict(comparison_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (tmp_path / "convert_report.json").write_text(json.dumps(report))
        (tmp_path / report["lock"]).write_text(json.dumps(lock))

    save(["report", "lock"])
    phone.prepare(tmp_path, "fp16", tmp_path)
    for kind in ([replace] if replace in ("input", "reference") else ["input", "reference"]):
        (check / f"9.{kind}.npy").write_bytes((check / f"0.{kind}.npy").read_bytes())
    error = "9"
    if replace in ("report", "lock", "duplicate"):
        clips[9]["pcm_sha256"] = clips[0]["pcm_sha256"]
        rows[9]["litert_ids"] = rows[0]["litert_ids"]
        save(["report", "lock"] if replace == "duplicate" else [replace])
        error = "duplicate" if replace == "duplicate" else "comparison.json"
    with pytest.raises(ValueError, match=error):
        phone.prepare(tmp_path, "fp16", tmp_path)


def test_notice_before_failed_gate(tmp_path, monkeypatch):
    import haas_route
    from haas_work import build, check

    work = tmp_path / "work"
    work.mkdir()
    clips = [dict(id=str(i), window=10, sources=[i], reference="x") for i in range(68)]
    (work / "clips.json").write_text(json.dumps(clips))
    monkeypatch.setattr(haas_route, "original", lambda *args: None)
    monkeypatch.setattr(haas_route, "stage", lambda *args: None)

    folder = tmp_path / "check"
    notice = folder / "NOTICE.txt"
    for clip in clips[:10]:
        np.save(work / clip["id"], np.zeros(320, "f"))

    def decoder(work, weights, precision):
        if precision == "f32":
            assert list(folder.iterdir()) == [notice]
        (work / f"decoder_{precision}.tflite").touch()

    def encoder(work, weights, precision, seconds):
        rows = [dict(id=c["id"], litert_ids=[1]) for c in clips] if seconds == 10 else []
        bucket = dict(rows=dict(default=rows), neutral=None, voiceprint_cosine=None)
        (work / f"{precision}{seconds}.json").write_text(json.dumps(bucket))
        graph = work / f"encoder{seconds}_{precision}.tflite"
        graph.touch()
        return graph

    monkeypatch.setattr(build, "decoder", decoder)
    monkeypatch.setattr(build, "encoder", encoder)
    monkeypatch.setattr(subprocess, "call", lambda *a, **kw: 0)
    verdicts = iter((True, True, False))
    monkeypatch.setattr(check, "score", lambda *a: dict(passed=next(verdicts)))
    result = haas_route.compare(None, {}, work, tmp_path, {}, dict(speaker=False, modes=["default"]), "int8", {})
    assert not result["pass"]
    assert (folder / "comparison.json").exists()
    assert len(list(folder.glob("*.input.npy"))) == len(list(folder.glob("*.reference.npy"))) == 10
    assert "FLEURS" in notice.read_text() and "CC BY 4.0" in notice.read_text()

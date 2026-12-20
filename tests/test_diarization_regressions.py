"""Exercise real CLI dispatch with an offline Hub, plus the comparison and phone boundaries."""

import datetime
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import convert

SEG = "pyannote.audio.models.segmentation.PyanNet"
PIPE = """pipeline:
  name: pyannote.audio.pipelines.SpeakerDiarization
  params: {segmentation: segmentation, embedding: embedding, plda: plda}
params:
  clustering: {threshold: 0.6, Fa: 0.07, Fb: 0.8}
  segmentation: {min_duration_off: 0.0}
"""
BUNDLE = ["segmentation/pytorch_model.bin", "embedding/pytorch_model.bin",
          "plda/xvec_transform.npz", "plda/plda.npz"]


def hub(monkeypatch, tmp_path, files, yaml=None, library=None, check=True):
    from huggingface_hub import HfApi

    calls = []
    if yaml is not None:
        (tmp_path / "config.yaml").write_text(yaml)
        files = [*files, "config.yaml"]
    info = SimpleNamespace(
        sha="a" * 40, last_modified=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        library_name=library, pipeline_tag="automatic-speech-recognition", tags=[],
        siblings=[SimpleNamespace(rfilename=f) for f in files],
    )

    def fetch(repo, name, **kwargs):
        calls.append(name)
        if name == "config.json":
            raise FileNotFoundError(name)
        if name != "config.yaml":
            pytest.fail(f"unexpected download {calls}")
        return tmp_path / name

    def no_worker(*args, **kwargs):
        pytest.fail("started reference worker")

    out = tmp_path / "out"
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **k: info)
    monkeypatch.setattr(HfApi, "list_repo_tree", no_worker)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    monkeypatch.setattr(convert.asr_route, "side_env", lambda cmd: ["uv"])
    monkeypatch.setattr(subprocess, "run", no_worker)
    monkeypatch.setattr(sys, "argv", ["convert.py", "test/unseen", "--out", str(out),
                                      *(["--check"] if check else [])])
    with pytest.raises(SystemExit) as stop:
        convert.main()
    report = json.loads((out / "convert_report.json").read_text())
    print("Hub trace", calls, stop.value.code, report["status"], report.get("refusal"))
    return calls, stop.value.code, report


@pytest.mark.parametrize("files,config,library,check", [
    (["single.ckpt"], None, None, True),
    (["single.ckpt", "README.md"], None, None, False),
    (["other.nemo"], "model: other # pyannote comparison", None, True),
    (["other.nemo"], "model: other", None, True),
    (["other.nemo", "pytorch_model.bin"], "model: " + SEG, "pyannote-audio", True),
    ([], "model: NotSpeakerDiarization", None, True),
    (["pytorch_model.bin"], "model: other # pyannote comparison", None, True),
    (["pytorch_model.bin"], "model: [bad yaml", "other", True),
])
def test_main_dispatch(monkeypatch, tmp_path, files, config, library, check):
    calls, code, report = hub(monkeypatch, tmp_path, files, config, library, check)
    assert calls == ["config.json"]
    assert report["decisions"].get("task") != "diarization"
    if "other.nemo" in files:
        assert (code, report["status"], report["decisions"]["source_format"]) == (0, "accepted", "nemo")
    elif "pytorch_model.bin" in files:
        assert code == 2 and report["failure"]["stage"] == "fetch"
    else:
        assert code == 2 and report["refusal"]["reason"] == "no_weights"


@pytest.mark.parametrize("files,config,library", [
    (["single.ckpt"], None, "pyannote-audio"),
    (["pytorch_model.bin"], "model: " + SEG, "pyannote.audio"),
    (BUNDLE, PIPE, None),
])
def test_metadata_only(monkeypatch, tmp_path, files, config, library):
    calls, code, report = hub(monkeypatch, tmp_path, files, config, library)
    assert (code, report["status"]) == (0, "accepted")
    assert report["decisions"]["route"] == "pyannote_diarization"
    assert set(calls) <= {"config.json", "config.yaml"}


@pytest.mark.parametrize("config", [
    "model: other # pyannote comparison", "model: otherSpeakerDiarization",
    "model: prefix." + SEG, "version: pyannote.audio", "# " + SEG,
])
def test_yaml_is_not_a_declaration(config):
    from diarization_work.source import parse

    assert parse({"config.yaml", "pytorch_model.bin"}, config) is None


@pytest.mark.parametrize("extra", [
    "model.litertlm", "embedding.engine", "other.torchscript", "model.ptl", "model.jit",
    "model.mlpackage/Manifest.json", "model.onnx.data", "model.trt", "model.pth.tar.tflite",
    "model.pte", "model.ort", "model.gguf", "model.onnx", "model.pt2", "model.mlmodelc/weights/x",
    "model.q8_0.bin", "Q4_K_M/model.bin", "q5_1.bin", "model-iq2_xxs.bin", "model.fp8.bin",
    "model.int2.bin", "model.awq.safetensors", "model.nf4.bin", "model-4bit.bin",
])
def test_sidecar(extra):
    from diarization_work.source import parse

    with pytest.raises(ValueError, match="converted|quantized"):
        parse({"pytorch_model.bin", extra}, "model: " + SEG)


@pytest.mark.parametrize("key,dtype", [
    ("bn.weight", "float8_e5m2"), ("bn.weight", "float8_e4m3fn"),
    ("bn.num_batches_tracked", "int8"), ("bn.num_batches_tracked", "float32"),
    ("other.num_batches_tracked", "int64"),
])
def test_source_dtype(tmp_path, key, dtype):
    import torch
    from diarization_work.checkpoint import checked_model

    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm1d(2)
            self.other = torch.nn.Module()
            self.other.register_buffer("num_batches_tracked", torch.zeros(()))

        def on_load_checkpoint(self, checkpoint):
            pass

    state = Plain().state_dict()
    path = tmp_path / "model.ckpt"
    arch = {"class": "Plain", "module": Plain.__module__}
    checkpoint = {"pyannote.audio": {"architecture": arch}, "state_dict": state}
    torch.save(checkpoint, path)
    assert isinstance(checked_model(path, Plain, []), Plain)
    state[key] = state[key].to(getattr(torch, dtype))
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="invalid tensor"):
        checked_model(path, Plain, [])


@pytest.mark.parametrize("miss", [0.0, 0.30, 0.3001, 1.0])
def test_standalone_soundness(miss):
    from diarization_work import audio
    from diarization_work.score import compare
    from diarization_work.decision import decide

    cfg = dict(pipeline=False, powerset=False, threshold=0.5)
    raw = np.zeros((1, 8, 1), "f")
    turns = [(miss, 1, "speech")] if miss < 1 else []
    rows = {name: compare(name, cfg, raw, raw, turns, turns, [(0, 1, "A")]) for name in audio.NAMES}
    result = decide(rows, audio.NAMES, False, "fp16")
    assert result["passed"] == (miss <= 0.30)
    assert result["reason"] == ("pass" if miss <= 0.30 else "inconclusive")
    assert result["totals"]["reference_activity_error"] == pytest.approx(miss)


@pytest.mark.parametrize("extra", [0.005, 0.0051])
def test_standalone_overlap(extra):
    from diarization_work.score import compare
    from diarization_work.decision import decide

    cfg = dict(pipeline=False, powerset=False, threshold=0.5)
    raw = np.ones((1, 8, 1), "f")
    turns = [(0, 1, "speech"), (0, 1, "overlap")]
    row = compare("a", cfg, raw, raw, [(0, 1, "speech"), (2 * extra, 1, "overlap")],
                  turns, [(0, 1, "A"), (0, 1, "B")])
    assert decide({"a": row}, ["a"], False, "f32")["passed"] == (extra <= 0.005)


@pytest.mark.parametrize("missing", ["serial", "uv"])
def test_launcher(tmp_path, missing):
    check = tmp_path / "check"
    check.mkdir()
    old = check / "phone_fp16_gpu.json"
    old.write_text('{"passed":true}')
    for cmd in ("rm", "dirname"):
        (tmp_path / cmd).symlink_to(shutil.which(cmd))
    proc = subprocess.run([shutil.which("bash"), ROOT / "diarization_work/phone_check.sh",
                           "" if missing == "serial" else "fake", tmp_path, "gpu", "fp16"],
                          env={"PATH": str(tmp_path)})
    assert proc.returncode == 2 and not old.exists()


def test_reference_env(monkeypatch, tmp_path):
    import diarization_route as route

    class Stopped(Exception):
        pass

    def worker(cmd, env, **kwargs):
        assert not {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"} & env.keys()
        assert env["PYANNOTE_METRICS_ENABLED"] == "0"
        raise Stopped

    for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(subprocess, "run", worker)
    (tmp_path / "config.yaml").write_text("model: " + SEG)
    (tmp_path / "pytorch_model.bin").touch()
    args = SimpleNamespace(task=None, model=str(tmp_path), recipe_given=False, check=False, build_only=True,
                           reference=None, source_check=None, check_script=None)
    report = dict(revision="local", decisions={}, output_dir=str(tmp_path))
    with pytest.raises(Stopped):
        route.dispatch(convert, args, report, tmp_path, {"config.yaml", "pytorch_model.bin"})


def conversion(tmp_path, monkeypatch, passed=True):
    import diarization_route as route
    from diarization_work import check, phone, run
    from scipy.io import wavfile

    root = tmp_path / "staging"
    out = tmp_path / "out"
    root.mkdir()
    out.mkdir()
    name = phone.NAME
    cfg = dict(pipeline=True, classes=["A"], samples=960000, hop=960000,
               powerset=False, threshold=0.5, exclude_overlap=False, pool_frames=1)
    (root / "parameters.json").write_text(json.dumps(cfg))
    for filename in ("run.py", "tables.npz", "ATTRIBUTION.md"):
        (root / filename).write_bytes(b"original")

    def evaluate(root, folder, cfg, precision, replay):
        for graph in ("segmentation", "embedding"):
            (folder / (graph + ".tflite")).write_bytes(b"original")
        data = folder / "check"
        data.mkdir()
        (data / "diarization_check.json").write_text("{}")
        wavfile.write(data / (name + ".wav"), 16000, np.ones(960000, "int16"))
        np.save(data / (name + ".reference.npy"), np.ones((1, 1, 1), "f"))
        x = np.ones((1, 1, 1), "f")
        np.savez(data / (name + ".inputs.npz"), features=x, weights=x, target=x)
        for kind in ("reference", "truth"):
            (data / (name + "." + kind + ".rttm")).write_text(run.rttm(name, [(0, 60, "A")]))
        return dict(passed=passed, layout="time_major", reason="gate")

    monkeypatch.setattr(check, "evaluate", evaluate)
    monkeypatch.setattr(convert, "toolchain_info", lambda: {})
    monkeypatch.setattr(convert, "converter_info", lambda: {})
    args = SimpleNamespace(recipe_given=True, recipe="fp16", build_only=False, model="test/fresh")
    report = dict(output_dir=str(out), revision="a" * 40, decisions=dict(route="pyannote_diarization"))
    if passed:
        assert route.convert(convert, args, report, root, out, []) == 0
    else:
        monkeypatch.setattr(convert, "_REPORT", report)
        with pytest.raises(SystemExit) as stop:
            route.convert(convert, args, report, root, out, [])
        assert stop.value.code == 1
    return out


@pytest.mark.parametrize("passed", [False, True])
def test_evaluation_notice(tmp_path, monkeypatch, passed):
    original = shutil.copyfile
    notice = (ROOT / "diarization_work/ATTRIBUTION.md").read_bytes()
    check = tmp_path / "out/check"

    def copy(src, dst, **kwargs):
        if check in Path(dst).parents and Path(dst).name != "ATTRIBUTION.md":
            assert (check / "ATTRIBUTION.md").read_bytes() == notice
        return original(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", copy)
    conversion(tmp_path, monkeypatch, passed)
    assert (check / "ATTRIBUTION.md").read_bytes() == notice
    assert list(check.glob("*.wav"))


def phone_setup(tmp_path, monkeypatch):
    from ai_edge_litert import schema_py_generated as fb

    out = conversion(tmp_path, monkeypatch)
    for name in ("runner", "libLiteRt.so"):
        (tmp_path / name).touch()
    monkeypatch.setenv("DIARIZATION_RUNNER", str(tmp_path / "runner"))
    monkeypatch.setenv("DIARIZATION_RUNNER_LIBS", str(tmp_path))
    monkeypatch.setattr(shutil, "which", lambda cmd: "mock")
    monkeypatch.setattr(fb.Model, "GetRootAsModel", lambda *a: SimpleNamespace(
        Subgraphs=lambda i: SimpleNamespace(OperatorsLength=lambda: 1)))
    return out


@pytest.mark.parametrize("changed", [
    "parameters.json", "tables.npz", "segmentation.tflite", "embedding.tflite",
    "check/bjruf.wav", "check/bjruf.reference.npy", "check/bjruf.reference.rttm",
    "check/bjruf.truth.rttm", "check/bjruf.inputs.npz", None,
])
def test_phone_evidence(tmp_path, monkeypatch, changed):
    from diarization_work import phone

    out = phone_setup(tmp_path, monkeypatch)
    calls = []

    def transport(cmd, **kwargs):
        if not calls:
            for f in list(out.glob("*.tflite")) + [out / "tables.npz", *out.glob("check/*.rttm")]:
                f.write_bytes(b"substitution")
        calls.append(cmd)
        if cmd[3] == "push" and str(cmd[4]).endswith(".tflite"):
            assert Path(cmd[4]).read_bytes() == b"original"
        if cmd[3] == "pull":
            np.ones(1, "f").tofile(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, "calls=1 median_ms=1")

    def score(check, *args):
        assert check != out / "check"
        assert (check.parent / "tables.npz").read_bytes() == b"original"
        for kind in ("reference", "truth"):
            assert (check / f"{phone.NAME}.{kind}.rttm").read_text().startswith("SPEAKER")
        return dict(passed=True)

    monkeypatch.setattr(subprocess, "run", transport)
    monkeypatch.setattr(phone, "score", score)
    if changed is None:
        assert phone.main("mock", out, "cpu", "fp16") == 0
        assert calls
    else:
        f = out / changed
        content = f.read_bytes()
        f.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        with pytest.raises((ValueError, FileNotFoundError), match="differs from lock"):
            phone.main("mock", out, "cpu", "fp16")
        assert not calls



def test_runner_output_is_not_named_like_a_model(tmp_path, monkeypatch):
    # Phone guards size every file a shell command names with a model extension
    # before it runs; the runner's output does not exist yet, so it must not look like one.
    from diarization_work import phone

    out = phone_setup(tmp_path, monkeypatch)
    starts = []

    def transport(cmd, **kwargs):
        if cmd[3] == "shell" and "./runner" in cmd[4]:
            starts.append(cmd[4].split())
        if cmd[3] == "pull":
            np.ones(1, "f").tofile(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, "calls=1 median_ms=1")

    monkeypatch.setattr(subprocess, "run", transport)
    monkeypatch.setattr(phone, "score", lambda *a: dict(passed=True))
    assert phone.main("mock", out, "cpu", "fp16") == 0
    assert starts
    model = re.compile(r"\.(?:litertlm|tflite|task|bin|gguf|pte|onnx|safetensors)$")
    for words in starts:
        assert model.search(words[-3]) and model.search(words[-4]), words
        assert not model.search(words[-2]), words

def test_local_yaml(monkeypatch, tmp_path):
    from huggingface_hub import HfApi

    monkeypatch.setattr(HfApi, "model_info", lambda *a, **k: pytest.fail("local model queried Hub"))
    (tmp_path / "config.yaml").write_text(f"model: {SEG} # compared with int8 and WavLM")
    (tmp_path / "pytorch_model.bin").touch()
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["convert.py", str(tmp_path), "--out", str(out), "--check"])
    with pytest.raises(SystemExit) as stop:
        convert.main()
    assert stop.value.code == 0
    assert json.loads((out / "convert_report.json").read_text())["status"] == "accepted"


def test_local_lightning_metadata(tmp_path):
    import torch
    from diarization_work.source import has_metadata

    path = tmp_path / "single.ckpt"
    torch.save({"note": "based on pyannote.audio"}, path)
    assert not has_metadata(path)
    torch.save({"pyannote.audio": {"architecture": {"module": SEG, "class": "PyanNet"}}}, path)
    assert has_metadata(path)


@pytest.mark.parametrize("files", [[], ["model.safetensors"], ["nested/single.ckpt"], BUNDLE[:-1]])
def test_no_candidate_no_yaml(monkeypatch, tmp_path, files):
    calls, code, report = hub(monkeypatch, tmp_path, files, "model: other", "pyannote.audio")
    assert calls == ["config.json"]
    assert code == 2 and report["decisions"].get("task") != "diarization"
    if any(f.endswith((".bin", ".safetensors")) for f in files):
        assert report["failure"]["stage"] == "fetch"
    else:
        assert report["refusal"]["reason"] == "no_weights"


@pytest.mark.parametrize("files,config", [
    (["pytorch_model.bin"], "model: other"),
    (["single.ckpt"], "model: {name: other}"),
    (BUNDLE, "pipeline: {name: other.module}"),
])
def test_unrelated_declaration(monkeypatch, tmp_path, files, config):
    calls, code, report = hub(monkeypatch, tmp_path, files, config, "pyannote.audio")
    assert calls[-1] == "config.yaml"
    assert code == 2 and report["decisions"].get("task") != "diarization"
    if files == ["single.ckpt"]:
        assert report["refusal"]["reason"] == "no_weights"
    else:
        assert report["failure"]["stage"] == "fetch"


@pytest.mark.parametrize("yaml", [False, True])
def test_local_archive(tmp_path, yaml):
    import torch
    import diarization_route as route

    path = tmp_path / "single.ckpt"
    files = {path.name}
    if yaml:
        files.add("config.yaml")
        (tmp_path / "config.yaml").write_text("model: " + SEG)
    torch.save({"labels": ["pyannote.audio", "architecture", "module", SEG, "class", "PyanNet"]}, path)
    args = SimpleNamespace(task=None, model=str(tmp_path), check=True, recipe_given=False,
                           reference=None, source_check=None, check_script=None)
    report = dict(revision="local", decisions={}, output_dir=str(tmp_path))
    assert route.dispatch(convert, args, report, tmp_path, files) is None
    assert not report["decisions"]


def test_local_archive_restricted(tmp_path):
    import torch
    from diarization_work.source import has_metadata

    path = tmp_path / "single.ckpt"
    meta = {"architecture": {"module": SEG, "class": "PyanNet"}}
    checkpoint = {"pyannote.audio": meta, "state_dict": {"bias": torch.ones(1)}}
    torch.save(checkpoint, path)
    assert has_metadata(path)
    torch.save({**checkpoint, "unsupported": datetime.date(2026, 1, 1)}, path)
    assert not has_metadata(path)


@pytest.mark.parametrize("files,config,extra", [
    (BUNDLE, PIPE, "model.fp8e4m3fn.ckpt"),
    (BUNDLE, PIPE, "model.quant.ckpt"),
    (BUNDLE, PIPE, "extra/model.ckpt"),
    (BUNDLE, PIPE, "pytorch_model.bin"),
    (["pytorch_model.bin"], "model: " + SEG, "embedding/pytorch_model.bin"),
    (["single.ckpt"], "", "plda/plda.npz"),
])
def test_extra_weights(files, config, extra):
    from diarization_work.source import parse

    with pytest.raises(ValueError, match="model file"):
        parse({*files, extra}, config, "pyannote.audio")


@pytest.mark.parametrize("cached", [False, True])
def test_cache_notice(monkeypatch, tmp_path, cached):
    import hub_retry
    from diarization_work import audio

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = tmp_path / "diarization"
    notice = (audio.HERE / "ATTRIBUTION.md").read_bytes()
    data = tmp_path / "example.wav"
    data.write_bytes(b"recording")
    if cached:
        cache.mkdir()
        shutil.copyfile(data, cache / data.name)

    def download(*args, **kwargs):
        assert not cached
        assert (cache / "ATTRIBUTION.md").read_bytes() == notice
        return io.BytesIO(data.read_bytes())

    monkeypatch.setattr(hub_retry, "urlopen", download)
    assert audio.fetch("unused", data.name, audio.digest(data)) == cache / data.name
    assert (cache / "ATTRIBUTION.md").read_bytes() == notice


@pytest.mark.parametrize("failure,status", [("push", "not run"), ("pull", "rc=0"), ("embedding", "rc=7")])
def test_runner_status(monkeypatch, tmp_path, failure, status):
    from diarization_work import phone

    out = phone_setup(tmp_path, monkeypatch)
    stages = []

    def transport(cmd, **kwargs):
        if cmd[3] == "shell" and "./runner " in cmd[4]:
            stages.append("embedding" if "embedding.tflite" in cmd[4] else "segmentation")
            if stages[-1] == failure:
                return subprocess.CompletedProcess(cmd, 7, "")
        if cmd[3] == failure and (failure == "push" or len(stages) == 2):
            return subprocess.CompletedProcess(cmd, 1, "")
        if cmd[3] == "pull":
            np.ones(1, "f").tofile(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, "calls=1 median_ms=1")

    monkeypatch.setattr(subprocess, "run", transport)
    assert phone.main("mock", out, "cpu", "fp16") == 1
    report = json.loads((out / "check/phone_fp16_cpu.json").read_text())
    assert not report["passed"] and failure in report["images"][phone.NAME]["error"]
    assert report["runner"] == status


def test_unmarked_other_pipeline_falls_through():
    from diarization_work import source

    text = "pipeline:\n  name: pyannote.audio.pipelines.VoiceActivityDetection\n"
    assert source.parse({"config.yaml", "pytorch_model.bin"}, text) is None

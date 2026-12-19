"""Offline route, gate, port and phone checks."""

import datetime
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import convert
from diarization_work import phone, run, source
from diarization_work.checkpoint import checked_model
from diarization_work.decision import decide
from diarization_work.score import der


@pytest.mark.parametrize("kind", ["pipeline", "standalone", "lightning", "unrelated", "json"])
def test_dispatch(monkeypatch, tmp_path, kind):
    from huggingface_hub import HfApi

    files = {"README.md"}
    config = ""
    if kind == "lightning":
        files.add("single.ckpt")
    elif kind == "pipeline":
        files.update(["config.yaml", *source.PIPE_FILES])
        config = f"""pipeline:
  name: {source.PIPE}
  params: {{segmentation: segmentation, embedding: embedding, plda: plda}}
params:
  clustering: {{threshold: 0.6, Fa: 0.07, Fb: 0.8}}
  segmentation: {{min_duration_off: 0.0}}
"""
    else:
        files.update(["config.yaml", "pytorch_model.bin"])
        config = "model: " + ("unrelated" if kind == "unrelated" else source.SEG)
    if kind == "json":
        files.add("config.json")
    (tmp_path / "config.yaml").write_text(config)
    (tmp_path / "README.md").write_text("license: mit")
    info = SimpleNamespace(
        sha="a" * 40,
        last_modified=datetime.datetime.now(datetime.timezone.utc),
        library_name="pyannote-audio" if kind in ("standalone", "lightning") else None,
        siblings=[SimpleNamespace(rfilename=f) for f in files],
    )
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **k: info)

    class Stop(Exception):
        pass

    downloads = []

    def fetch(repo, name, **kwargs):
        downloads.append(name)
        if name == "config.json":
            raise FileNotFoundError(name)
        if name not in ("config.yaml", "README.md"):
            raise Stop(name)
        return tmp_path / name

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    monkeypatch.setattr(sys, "argv", ["convert.py", "fresh/model", "--out", str(tmp_path / "out")])
    if kind in ("unrelated", "json"):
        with pytest.raises(SystemExit) as stop:
            convert.main()
        assert stop.value.code == 2 and downloads == ["config.json"]
    else:
        with pytest.raises(Stop) as stop:
            convert.main()
        assert str(stop.value) == {
            "pipeline": source.PIPE_FILES[0], "standalone": "pytorch_model.bin", "lightning": "single.ckpt",
        }[kind]


@pytest.mark.parametrize(
    "cfg,extra,message",
    [
        ("model: pyannote.audio.WavLM", "", "WavLM"),
        ("model: pyannote.audio.SSeRiouSS", "", "SSeRiouSS"),
        ("model: pyannote.audio.attacker", "", "allow-list"),
        ("pipeline: {name: other.module}", "", "allow-list"),
        ('model: !!python/object/apply:os.system ["false"]', "", "tags"),
        ("model: " + source.SEG, "model.onnx", "converted"),
        ("model: " + source.SEG, "model.tflite", "converted"),
        ("model: " + source.SEG, "int8.bin", "quantized"),
        (
            "pipeline: {name: " + source.PIPE + ", params: {segmentation: foo/bar, embedding: baz/qux}}",
            "",
            "foo/bar.*baz/qux",
        ),
        ("pipeline: {name: " + source.PIPE + ", params: {clustering: Other}}", "", "VBx"),
        ("pipeline: {name: " + source.PIPE + ", params: {embedding: Other}}", "", "Other"),
        ("", "another.ckpt", "one top-level"),
    ],
)
def test_refuse_layout(cfg, extra, message):
    with pytest.raises(ValueError, match=message):
        source.parse({"pytorch_model.bin", extra}, cfg, "pyannote-audio")


def test_lightning_version_string(tmp_path):
    class Plain(torch.nn.Module):
        def on_load_checkpoint(self, checkpoint):
            assert checkpoint["pyannote.audio"]["versions"]["torch"] == "2.2.2+cu118"

    path = tmp_path / "version.ckpt"
    meta = {
        "architecture": {"module": Plain.__module__, "class": Plain.__name__},
        "versions": {"torch": torch.torch_version.TorchVersion("2.2.2+cu118")},
    }
    torch.save({"pyannote.audio": meta, "state_dict": {}}, path)
    assert isinstance(checked_model(path, Plain, []), Plain)


def test_hostile_pickle(tmp_path):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return eval, (f"open({str(marker)!r},'w')",)

    path = tmp_path / "bad.ckpt"
    torch.save(Payload(), path)
    with pytest.raises(pickle.UnpicklingError):
        checked_model(path, None, [])
    assert not marker.exists()


@pytest.mark.parametrize("kind", ["wrong-shape", "quantized", "other-embedding", "wavlm"])
def test_bad_weights(tmp_path, kind):
    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(5))

        def on_load_checkpoint(self, checkpoint):
            pass

    arch = {
        "module": Plain.__module__,
        "class": Plain.__name__ if kind in ("wrong-shape", "quantized") else kind,
    }
    path = tmp_path / "bad.ckpt"
    torch.save(
        {
            "pyannote.audio": {"architecture": arch},
            "state_dict": {"bias": torch.zeros(3, dtype=torch.int8 if kind == "quantized" else torch.float)},
        },
        path,
    )
    with pytest.raises((ValueError, RuntimeError), match="size mismatch|quantized|unsupported architecture"):
        checked_model(path, Plain, [])


def row(**kw):
    return dict(
        dict(
            frames=100000,
            matched=100000,
            speech=True,
            reference_speech=True,
            embedding_cosine=1.0,
            embeddings=3,
            expected_embeddings=3,
            speakers=2,
            reference_speakers=2,
            der=0.0,
            der_error=0.0,
            reference_time=1.0,
            truth_time=1.0,
            truth_der_error=0.2,
            reference_der_error=0.2,
        ),
        **kw,
    )


@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize(
    "metric,limit",
    [
        ("frame_agreement", 99900),
        ("recording_frame_agreement", 99500),
        ("f32", 0.9999),
        ("fp16", 0.999),
        ("int8", 0.9999),
        ("gpu", 0.999),
        ("der", 0.005),
        ("recording_der", 0.01),
        ("truth", 0.205),
        ("sound_reference", 0.30),
    ],
)
def test_boundaries(metric, limit, delta):
    rows = {"one": row()}
    key = metric
    if "agreement" in metric:
        rows["one"]["matched"] = limit - delta
    elif metric in ("f32", "fp16", "int8", "gpu"):
        key = "embedding_cosine"
        rows["one"][key] = limit - delta * 1e-6
    else:
        field = dict(
            der="der_error",
            recording_der="der",
            truth="truth_der_error",
            sound_reference="reference_der_error",
        )[metric]
        rows["one"][field] = limit + delta * 1e-6
    result = decide(rows, ["one"], True, metric if metric in ("fp16", "int8") else "f32", metric == "gpu")
    assert result["rules"][key] == (delta <= 0)
    if metric == "sound_reference" and delta > 0:
        assert result["reason"] == "inconclusive"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        dict(speakers=1),
        dict(speech=False),
        dict(error="crashed"),
        dict(embeddings=2),
        dict(embedding_cosine=float("nan")),
    ],
)
def test_incomplete(bad):
    assert not decide({"a": row(**bad)} if bad else {}, ["a"], True, "f32")["passed"]


def test_ports_against_reference():
    with np.load(ROOT / "diarization_work/reference/test.npz") as data:
        np.testing.assert_allclose(
            run.fbank(data["wave"], data["window"], data["mel"]), data["features"], atol=0.002
        )
        q, prior = run.vbx(data["labels"], data["x"], data["phi"], 0.07, 0.8)
        np.testing.assert_allclose(q, data["q"], atol=1e-9)
        np.testing.assert_allclose(prior, data["prior"], atol=1e-9)
        for ref, hyp, value in json.loads(str(data["der"])):
            assert der(ref, hyp)[0] == pytest.approx(value)


@pytest.mark.parametrize("samples, length", [(1, 1), (160000, 1), (160001, 2), (1800 * 16000, 1791)])
def test_length(samples, length):
    cfg = dict(
        samples=160000,
        hop=16000,
        duration=10,
        step=1,
        frame_step=0.016875,
        frame_duration=0.0619375,
        min_duration_off=0,
        powerset=False,
        threshold=0.5,
    )
    x = run.chunks(np.ones(samples, "f"), cfg)
    assert x.shape == (length, 160000) and x[-1, -1] == (samples % 16000 == 0)
    primary, local = run.finish(np.ones((length, 589, 1), "f"), None, cfg, None, samples / 16000)
    assert bool(primary) == bool(local) == (samples > 1)
    if local:
        assert len(local) == length


def test_silent_pipeline():
    cfg = dict(powerset=False, threshold=0.5, params={"clustering": {}}, duration=2, step=1, frame_step=0.25)
    raw = np.zeros((1, 8, 3), "f")
    assert run.finish(raw, np.ones((1, 3, 4), "f"), cfg, {}, 2) == ([], [])


def test_phone_scoring(tmp_path):
    cfg = dict(
        pipeline=True,
        params={"clustering": {}},
        step=1,
        duration=2,
        frame_step=0.25,
        frame_duration=0.25,
        threshold=0.5,
        min_duration_off=0,
        powerset=False,
    )
    np.savez(tmp_path / "tables.npz", x=np.array([1]))
    check = tmp_path / "check"
    check.mkdir()
    raw = np.ones((1, 8, 1), "f")
    emb = np.ones((1, 1, 4), "f")
    wave = np.zeros(32000, "f")
    for key in ("reference", "truth"):
        (check / f"{phone.NAME}.{key}.rttm").write_text(run.rttm("a", [(0.125, 2.125, "speaker")]))

    def call(test):
        return phone.score(check, cfg, raw, raw, wave, test, emb, emb, "fp16", "cpu")

    assert call(emb)["passed"]
    assert not call(-emb)["passed"]

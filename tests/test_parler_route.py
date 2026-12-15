"""Parler dispatch, byte identities and per-utterance comparison boundaries."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert
import parler_route
import verify_lock
from parler_work.check import mel_distance, passes_pair, score_tokens
from parler_work.contract import PINS

MINI = "parler-tts/parler-tts-mini-v1.1"
CONFIG = {"model_type": "parler_tts", "architectures": ["ParlerTTSForConditionalGeneration"]}


@pytest.mark.parametrize("cfg", [None, {}, dict(CONFIG, model_type="parler_tts_decoder"),
                                 dict(CONFIG, architectures=["ParlerTTSForCausalLM"]),
                                 dict(CONFIG, architectures="ParlerTTSForConditionalGeneration")])
def test_exact_config(cfg):
    assert parler_route.supports(CONFIG)
    assert not parler_route.supports(cfg)


@pytest.mark.parametrize("repo", sorted(PINS))
@pytest.mark.parametrize("explicit", [False, True])
def test_dispatch(tmp_path, monkeypatch, repo, explicit):
    info = SimpleNamespace(sha=PINS[repo], last_modified=datetime.now(timezone.utc), siblings=[],
                           gated="auto" if repo.startswith("ai4bharat/") else False)
    argv = ["convert.py", repo, "--revision", info.sha, "--out", str(tmp_path), "--check"]
    monkeypatch.setattr(sys, "argv", argv + (["--task", "parler-tts"] if explicit else []))
    monkeypatch.setattr(convert, "_REPORT", None)
    with (patch("huggingface_hub.HfApi.model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=json.dumps(CONFIG)),
          patch.object(convert, "download_source") as download, pytest.raises(SystemExit) as stop):
        convert.main()
    assert stop.value.code == 0
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["decisions"]["task"] == "parler-tts"
    assert report["recipe"] == report["decisions"]["precision"] == "float32"
    download.assert_not_called()


@pytest.mark.parametrize("repo", sorted(PINS))
def test_int8_refused_before_export(tmp_path, monkeypatch, capsys, repo):
    monkeypatch.setattr(sys, "argv", ["convert.py", repo, "--recipe", "int8", "--out", str(tmp_path)])
    monkeypatch.setattr(convert, "_REPORT", None)
    with (patch.object(convert, "download_source") as download,
          patch.object(parler_route, "run") as run,
          pytest.raises(SystemExit) as stop):
        convert.main()
    assert stop.value.code == 2
    download.assert_not_called()
    run.assert_not_called()
    captured = capsys.readouterr()
    lines = (captured.out + captured.err).strip().splitlines()
    assert len(lines) == 1
    assert "the int8 decoder does not hold the source's tokens" in lines[0]
    assert "README.md#parler-tts-mini" in lines[0]
    assert json.loads((tmp_path / "convert_report.json").read_text())["status"] == "refused"


def test_build_only_lock(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer.json").write_bytes(b"tokenizer")
    out = tmp_path / "out"
    stale = out / "check/pair-0.npz"
    stale.parent.mkdir(parents=True)
    stale.touch()
    old_graph = out / "step-int8.tflite"
    old_graph.touch()
    unrelated = out / "prompt.npy"
    unrelated.touch()
    (out / "parler-tts-mini-v1.1.lock.json").write_text(json.dumps(
        {"task": "parler-tts", "artifacts": {old_graph.name: {}}}))
    args = SimpleNamespace(model=MINI, recipe="float32", recipe_given=True, check_script=None, source_check=False,
                           reference=None, smoke=False, check=False, build_only=True)
    report = dict(revision=PINS[MINI], output_dir=str(out), decisions={})

    def export(argv, **_):
        assert Path(argv[1]).name == "export.py"
        (Path(argv[-1]) / "dac.tflite").write_bytes(b"dac")

    with (patch.object(convert, "download_source", return_value=(source, set())),
          patch.object(convert, "verify_source", return_value=[]),
          patch.object(convert, "converter_info", return_value={}),
          patch.object(convert, "toolchain_info", return_value={}),
          patch.object(parler_route.subprocess, "run", side_effect=export) as run):
        assert parler_route.run(convert, args, report, None, out, CONFIG) == 0
    assert run.call_count == 1 and not stale.parent.exists()
    assert not old_graph.exists()
    assert unrelated.is_file()
    lock = json.loads(Path(report["lock"]).read_text())
    assert lock["recipe"]["id"] == "float32"
    assert lock["recipe"]["quantization"] == "none"
    assert lock["artifacts"]["dac.tflite"] == {"size": 3, "sha256": hashlib.sha256(b"dac").hexdigest()}
    assert lock["source"]["revision"] == PINS[MINI]
    assert lock["source"]["description_tokenizer"]["revision"] == parler_route.DESCRIPTION_REV
    assert lock["recipe"]["parler_commit"] == parler_route.SOURCE_COMMIT
    assert lock["recipe"]["transformers"] == "4.46.1"
    assert verify_lock.conversion_args(lock["command"]) == [MINI, "--revision", PINS[MINI],
                                                            "--task", "parler-tts", "--recipe", "float32"]


def test_local_indic_lock(tmp_path, monkeypatch):
    folder = tmp_path / "local checkpoint"
    desc = tmp_path / "desc"
    out = tmp_path / "out"
    for root, pins, names in ((folder, parler_route.INDIC_SHA256, parler_route.MODEL_FILES),
                              (desc, parler_route.DESCRIPTION_SHA256, parler_route.DESCRIPTION_FILES)):
        assert set(pins) == set(names)
        root.mkdir()
        for name in names:
            data = json.dumps(CONFIG).encode() if name == "config.json" else name.encode()
            (root / name).write_bytes(data)
            monkeypatch.setitem(pins, name, hashlib.sha256(data).hexdigest())
    (folder / "adapter_config.json").touch()
    revision = PINS[parler_route.INDIC]
    argv = ["convert.py", str(folder), "--revision", revision, "--task", "parler-tts"]
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(out), "--no-gate"])
    monkeypatch.setattr(convert, "_REPORT", None)

    def download(repo, name, **kwargs):
        assert repo == parler_route.DESCRIPTION_MODEL
        assert kwargs == dict(revision=parler_route.DESCRIPTION_REV, token=False)
        return str(desc / name)

    def export(command, **kwargs):
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert {p.name for p in Path(command[-2]).iterdir()} == set(parler_route.MODEL_FILES)
        (Path(command[-1]) / "dac.tflite").write_bytes(b"dac")

    with (patch("huggingface_hub.HfApi.model_info", side_effect=AssertionError),
          patch("huggingface_hub.hf_hub_download", side_effect=download),
          patch.object(convert, "download_source", side_effect=AssertionError),
          patch.object(convert, "converter_info", return_value={}),
          patch.object(convert, "toolchain_info", return_value={}),
          patch.object(parler_route.subprocess, "run", side_effect=export),
          pytest.raises(SystemExit) as stop):
        convert.main()
    assert stop.value.code == 0
    lock = json.loads((out / "indic-parler-tts.lock.json").read_text())
    assert verify_lock.conversion_args(lock["command"]) == argv[1:] + ["--recipe", "float32"]
    src = lock["source"]
    assert (src["repo"], src["revision"]) == (parler_route.INDIC, revision)
    for part, pins in ((src, parler_route.INDIC_SHA256),
                       (src["description_tokenizer"], parler_route.DESCRIPTION_SHA256)):
        assert {row["path"]: row["sha256"] for row in part["files"]} == pins


@pytest.mark.parametrize("revision", [None, "main", PINS[MINI], PINS[parler_route.INDIC]])
def test_local_indic_refuses_wrong_pin_or_changed_bytes(tmp_path, monkeypatch, revision):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    argv = ["convert.py", str(tmp_path), "--task", "parler-tts", "--check", "--out", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv + (["--revision", revision] if revision else []))
    monkeypatch.setattr(convert, "_REPORT", None)
    with (patch("huggingface_hub.HfApi.model_info", side_effect=AssertionError),
          patch("huggingface_hub.hf_hub_download", side_effect=AssertionError),
          pytest.raises(SystemExit) as stop):
        convert.main()
    assert stop.value.code == 2
    detail = json.loads((tmp_path / "out/convert_report.json").read_text())["refusal"]["detail"]
    assert ("config.json" if revision == PINS[parler_route.INDIC] else "revision") in detail


def reference(frames=20):
    return {"codes": np.zeros((9, frames), np.int32), "frame_indices": np.arange(frames),
            "margins": np.ones((frames+8, 9)), "winners": np.zeros((frames+8, 9), np.int32),
            "runners": np.ones((frames+8, 9), np.int32)}


def test_first_mismatch_uses_delayed_source_score():
    ref = reference()
    actual = ref["codes"].copy()
    actual[3, 2] = 1
    ref["margins"][5, 3] = 0.0001
    assert not score_tokens(actual, ref)["passed"]
    ref["margins"][5, 3] = 0.000099
    row = score_tokens(actual, ref)
    assert row["passed"] and row["accepted_tie"] and row["first_mismatch"]["delayed_step"] == 6
    actual[3, 2] = 2
    assert not score_tokens(actual, ref)["passed"]
    actual[3, 2] = 1
    actual[0, 3] = 1
    assert not score_tokens(actual, ref)["passed"]


def test_missing_frames_count_as_mismatches():
    ref = reference()
    row = score_tokens(ref["codes"][:, :-1], ref)
    assert row["agreement"] == 0.95
    assert not row["passed"]


def test_mel_compares_audio_beyond_eos():
    audio = np.sin(np.arange(2000) * .2)
    assert mel_distance(audio, audio) == 0
    assert mel_distance(audio[:500], audio) > 0


@pytest.mark.parametrize(("field", "value", "passed"), [
    ("encoder_max_abs", 1e-4, True),
    ("encoder_max_abs", 1.00001e-4, False),
    ("codec_max_abs", 1.00001e-3, False),
    ("mel_distance", 0.99999e-4, True),
    ("mel_distance", 1e-4, False),
    ("codec_max_abs", float("nan"), False),
    ("tokens_pass", False, False),
])
def test_acoustic_limits(field, value, passed):
    row = dict(tokens_pass=True, encoder_max_abs=0., codec_max_abs=1e-3, mel_distance=0.)
    row[field] = value
    assert passes_pair(row) == passed

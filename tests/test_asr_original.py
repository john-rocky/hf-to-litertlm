"""Offline checks for the Speech2TextMetadata comparison."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import asr_route as route
import convert


def example(*pairs):
    rows, originals = [], []
    for i, (label, original, text) in enumerate(pairs):
        rows.append(dict(id=str(i), text=text, reference=label))
        originals.append(dict(id=str(i), original=original, original_s=0.1))
    return dict(clips=rows), dict(clips=originals)


def compare(*pairs):
    bundle, source = example(*pairs)
    route.score_bundle(bundle, source, len(pairs))
    return bundle


@pytest.mark.parametrize("extra,passes", [(9, True), (10, True), (11, False)])
def test_paired_limit(extra, passes):
    result = compare(("a " * 1000, "a " * 800, "a " * (800 - extra)))
    en = result["languages"]["en"]
    assert result["pass"] is passes
    assert result["wer"] == (200 + extra) / 1000 and result["bar"] == 0.21
    assert en["vs_original"] == extra and en["identical"] == 0
    assert result["clips"][0]["edits"] == 200 + extra


@pytest.mark.parametrize("errors,passes", [(29, True), (30, True), (31, False)])
def test_original_limit(errors, passes):
    hyp = "a " * (100 - errors)
    assert compare(("a " * 100, hyp, hyp))["pass"] is passes


@pytest.mark.parametrize("hf,lite,passes", [
    ("a a", "a a a", True), ("a a", "a a", True), ("a a", "a", False), ("a", "a", True),
    ("a", "", False), ("a", "...", False), (".", " ", False), ("...", "a a a a", False), ("", "", False)])
def test_clip_limit_and_empty(hf, lite, passes):
    filler = "a " * 400
    result = compare(("a a a a", hf, lite), (filler, filler, filler))
    assert result["pass"] is passes
    en = result["languages"]["en"]
    assert en["identical"] >= 1
    if hf in ("", ".", "..."):
        assert en["failures"][0] == {"id": "0", "reason": "original transcript has no words for clip 0"}


@pytest.mark.parametrize("issue", ["missing", "both", "duplicate", "wrong"])
def test_incomplete_pairs(issue):
    bundle, source = example(*[("a", "a", "a")] * 2)
    if issue in {"missing", "both"}:
        bundle["clips"].pop()
        if issue == "both":
            source["clips"].pop()
    else:
        source["clips"][1]["id"] = "0" if issue == "duplicate" else "other"
    with pytest.raises(ValueError, match="clips"):
        route.score_bundle(bundle, source, 2)


def test_replaced_bundle_text():
    bundle, source = example(*[("Mister A", "Mr. A", "Mr. A")] * 73)
    route.score_bundle(bundle, source, 73)
    assert bundle["pass"] and bundle["languages"]["en"]["exact_text"] == 73
    # Leave all the cached edit counts and the old pass bit in place.
    bundle["clips"][0]["text"] = "completely wrong"
    route.score_bundle(bundle, source, 73)
    assert not bundle["pass"]
    assert bundle["languages"]["en"]["failures"] == [dict(id="0", reason="crossed 0.5")]
    assert bundle["clips"][0]["vs_original"] == 2


def entry(tmp_path, mt, *flags, gated=False, config=None, missing=()):
    names = {"config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja",
             "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"} - set(missing)
    info = SimpleNamespace(sha="a" * 40, gated=gated, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in names])
    cfg = json.dumps(dict(model_type=mt, **(config or {}))) if "config.json" in names else None
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", return_value=cfg), patch.object(convert, "_REPORT", None), \
            patch.object(convert, "download_source") as fetch, patch.object(route, "side_env", return_value=["uv"]), \
            patch.object(sys, "argv", ["convert.py", "test/speech", "--out", str(tmp_path), "--check", *flags]), \
            pytest.raises(SystemExit) as stop:
        convert.main()
    fetch.assert_not_called()
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text())


@pytest.mark.parametrize("mt,env", [("whisper", "root"), ("cohere_asr_v2", "cohere-v2"),
                                     ("parakeet_tdt", "audio"), ("cohere_asr", "audio")])
@pytest.mark.parametrize("flags", [[], ["--task", "asr"]])
def test_original_dispatch(tmp_path, mt, env, flags):
    code, report = entry(tmp_path, mt, *flags)
    assert code == 0 and report["status"] == "accepted"
    decisions = report["decisions"]
    assert decisions["original_environment"] == env
    assert ("alignment_tokenizer/tokenizer.json" in decisions["source_files"]) == (mt == "cohere_asr_v2")
    code, report = entry(tmp_path, mt, "--no-gate", *flags)
    assert code == 0 and report["decisions"]["original_environment"] is None
    assert "chat_template.jinja" not in report["decisions"]["source_files"]


@pytest.mark.parametrize("mt,flags,kwargs,reason", [
    ("whisper", [], dict(gated=True), "gated"),
    ("whisper", [], dict(missing=["config.json"]), "asr_no_config"),
    ("unknown", [], dict(config={"auto_map": {"AutoModel": "x.Model"}}), "remote_code"),
    ("cohere_asr", [], dict(config={"quantization_config": {"bits": 4}}), "pre_quantized"),
    ("parakeet_ctc", [], {}, "asr_unsupported"),
    ("parakeet_tdt", ["--int4"], {}, "asr_recipe"),
    ("whisper", [], dict(missing=["model.safetensors"]), "no_weights"),
    ("cohere_asr_v2", [], dict(missing=["tokenizer.json"]), "asr_no_tokenizer"),
])
def test_refusal_precedes_original(tmp_path, mt, flags, kwargs, reason):
    with patch.object(route, "run_original") as original:
        code, report = entry(tmp_path, mt, "--task", "asr", *flags, **kwargs)
    original.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == reason
    assert report["failure"]["line"].startswith("FAIL ")


@pytest.mark.parametrize("outcome,code,status", [
    ("faithful", 0, "converted_pass"), ("damaged", 1, "converted_gate_failed"),
    ("unavailable", 3, "failed"), ("replay", 0, "built")])
def test_conversion_verdict(tmp_path, monkeypatch, capsys, outcome, code, status):
    mt = "cohere_asr_v2"
    info = SimpleNamespace(sha="a" * 40, gated=False, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in
                                     ("config.json", "model.safetensors", "tokenizer.json")])
    bundle, source = example(*[("a b c d e", "a b c d", "a b c d")] * 73)
    if outcome == "damaged":
        bundle["clips"][0]["text"] = "broken"

    def run(cmd, **kwargs):
        if "--json" in cmd:
            Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(bundle))
        elif any(str(p).endswith("pack_speech2text.py") for p in cmd):
            (tmp_path / "speech_int8.litertlm").touch()
        return subprocess.CompletedProcess(cmd, 0, "{}", "")

    def original(*args):
        assert outcome != "replay"
        if outcome == "unavailable":
            raise RuntimeError("no processor")
        return source

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", lambda *a, **k: info)
    monkeypatch.setattr(convert, "_REPORT", None)
    monkeypatch.setattr(convert, "hub_text", lambda *a: json.dumps(dict(model_type=mt)))
    monkeypatch.setattr(convert, "download_source", lambda *a: (tmp_path, set()))
    monkeypatch.setattr(convert, "verify_source", lambda *a: [])
    monkeypatch.setattr(convert, "bundle_identity", lambda *a: dict(sha256="test", size=1, sections=[]))
    monkeypatch.setattr(convert, "converter_info", lambda: {})
    monkeypatch.setattr(route, "clip_file", lambda: "clips")
    monkeypatch.setattr(route, "run_original", original)
    monkeypatch.setattr(subprocess, "call", lambda *a, **k: 0)
    monkeypatch.setattr(subprocess, "run", run)
    flags = ["--no-gate"] if outcome == "replay" else []
    (tmp_path / "asr_gate.json").write_text('{"pass": true}')
    monkeypatch.setattr(sys, "argv", ["convert.py", "test/speech", "--task", "asr", "--out", str(tmp_path), *flags])
    with pytest.raises(SystemExit) as stop:
        convert.main()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    lock = json.loads((tmp_path / "speech.lock.json").read_text())
    assert stop.value.code == code and report["status"] == status
    if outcome == "replay":
        assert lock["gate"] is None and not (tmp_path / "asr_gate.json").exists()
        return
    gate = json.loads((tmp_path / "asr_gate.json").read_text())
    assert lock["gate"] == report["gate"]
    assert gate["pass"] is (code == 0) and report["check"]["pass"] == gate["pass"]
    if code:
        assert "FAIL gate:" in capsys.readouterr().err
    if code == 3:
        assert gate["comparison"] == report["gate"]["comparison"] == "not_compared"
        assert "no comparison" in report["failure"]["line"]
    else:
        assert gate["languages"]["en"]["original_rate"] == 0.2


@pytest.mark.parametrize("mt", route.EXPORTERS)
def test_original_checkpoint_contains_only_verified_files(tmp_path, monkeypatch, mt):
    snapshot = tmp_path / "snapshot"
    names = ["config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors"]
    if mt == "cohere_asr_v2":
        names.append("alignment_tokenizer/tokenizer.json")
    for name in [*names, "model.safetensors"]:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    bundle, source = example(("a", "a", "a"))

    def run(cmd, **kwargs):
        Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(bundle))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def original(mt, checkpoint, metadata, work):
        files = {path.relative_to(checkpoint).as_posix() for path in checkpoint.rglob("*") if path.is_file()}
        assert files == set(names)
        for name in names:
            link = checkpoint / name
            assert link.is_symlink() and link.resolve() == snapshot / name
        return source

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(route, "side_env", lambda cmd: cmd)
    monkeypatch.setattr(route, "run_original", original)
    data, code, _ = route.paired_gate(mt, snapshot, tmp_path / "metadata.json", tmp_path / "bundle.litertlm",
                                      1, tmp_path / "clips.parquet", tmp_path / "asr_gate.json",
                                      verified_files=[{"path": name} for name in names])
    assert code == 0 and data["pass"], data


@pytest.mark.parametrize("mt,extra", [("whisper", None), ("cohere_asr", "audio"),
                                       ("cohere_asr_v2", "cohere-v2"), ("parakeet_tdt", "audio")])
def test_original_environment(tmp_path, monkeypatch, mt, extra):
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "parent")
    monkeypatch.setenv("VIRTUAL_ENV", "parent")
    (tmp_path / "original.json").write_text('{"clips":[]}')
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run:
        route.run_original(mt, tmp_path, tmp_path / "metadata.json", tmp_path)
    cmd = run.call_args.args[0]
    env = run.call_args.kwargs["env"]
    assert "VIRTUAL_ENV" not in env
    assert cmd[-4] == mt
    if extra:
        assert "--frozen" in cmd and cmd[cmd.index("--extra") + 1] == extra
        assert Path(env["UV_PROJECT_ENVIRONMENT"]).name == extra
    else:
        assert cmd[0] == sys.executable and "UV_PROJECT_ENVIRONMENT" not in env


@pytest.mark.parametrize("v2", [False, True])
def test_cohere_prompt(tmp_path, v2):
    import torch
    from asr import original
    from unittest.mock import Mock

    model = Mock()
    model.generate.return_value = torch.tensor([[10, 11, 12]])
    processor = Mock()
    prepare = processor.apply_transcription_request if v2 else processor
    prepare.return_value = {"decoder_input_ids": torch.tensor([[10, 11]])}
    processor.decode.return_value = "hello"
    with patch.object(original.transformers.AutoProcessor, "from_pretrained", return_value=processor):
        transcribe = original.cohere(tmp_path, model, [10, 11], v2)
        assert transcribe("audio") == "hello"
        prepare.assert_called_once_with("audio", language="en", **({} if v2 else {"sampling_rate": 16000}))
        assert model.generate.call_args.kwargs["num_beams"] == 1
        assert not model.generate.call_args.kwargs["do_sample"]
        with pytest.raises(ValueError, match="prompt"):
            original.cohere(tmp_path, model, [10, 13], v2)("audio")

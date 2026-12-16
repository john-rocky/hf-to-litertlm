"""Exercise family dispatch, publication and verifier replay with a tiny real container."""
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import verify_lock

REV = "a" * 40
BASE_REV = "b" * 40
MODEL = "fixture/Tiny"


def cli(argv):
    with patch.object(sys, "argv", ["convert.py", *argv]), pytest.raises(SystemExit) as stopped:
        convert.main()
    return stopped.value.code


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    from litert_lm_builder import LitertLmFileBuilder, litertlm_builder

    # Pin just this fixture's header. Each simulated export writes these complete bytes.
    pb = tmp_path / "metadata.pbtext"
    pb.write_text('jinja_prompt_template: "hello"')
    packed = tmp_path / "fixture.litertlm"
    with patch.object(litertlm_builder, "populate_system_metadata"), packed.open("wb") as out:
        convert.pin_system_metadata("f" * 32, "1970-01-01T00:00:00Z")
        LitertLmFileBuilder().add_llm_metadata(str(pb)).build(out)
    monkeypatch.setattr(convert, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(convert, "_REPORT", None)
    monkeypatch.setattr(convert, "toolchain_info", lambda: dict.fromkeys(
        ("id", "python", "pinned_env", "uv_lock_sha256"), "fixture"))
    return packed


def verify(path, tmp_path):
    # Re-enter convert.py with the verifier's actual replay argv, retaining only the
    # same fixture exporters and Hub inputs. The rebuild must produce its own lock.
    run = subprocess.run

    def replay(cmd, *args, **kwargs):
        if cmd[:2] == [sys.executable, str(convert.REPO_ROOT / "scripts/convert.py")]:
            return SimpleNamespace(returncode=cli(cmd[2:]))
        return run(cmd, *args, **kwargs)

    result = tmp_path / "comparison.json"
    with patch.object(subprocess, "run", replay), patch.object(
            sys, "argv", ["verify_lock.py", str(path), "--json", str(result)]):
        assert verify_lock.main() == 0
    verdict = json.loads(result.read_text())
    assert verdict["verdict"] == "MATCH"
    assert "source_differs" not in verdict and "recipe_differs" not in verdict


def check_build(model, revision, recipe, options, bundle, tmp_path):
    out = tmp_path / "out"
    assert cli([model, "--out", str(out), "--recipe", recipe, *options]) == 0
    report = json.loads((out / "convert_report.json").read_text())
    path = Path(report["lock"])
    lock = json.loads(path.read_bytes())
    actual = out / lock["bundle"]["file"]
    assert actual == Path(report["bundle"])
    assert actual.read_bytes() == bundle.read_bytes()
    assert lock["bundle"]["size"] == actual.stat().st_size
    assert lock["bundle"]["sha256"] == hashlib.sha256(actual.read_bytes()).hexdigest()
    assert lock["source"]["repo"] == model
    assert lock["source"]["revision"] == revision
    assert lock["recipe"]["id"] == recipe
    assert lock["converter"]["repo_commit"] == subprocess.check_output(
        ["git", "-C", str(convert.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    verify(path, tmp_path)
    return lock


@pytest.fixture
def hub(tmp_path, monkeypatch):
    from huggingface_hub import HfApi

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").touch()
    template = "fixture chat"
    cfg = {}
    info = SimpleNamespace(sha=REV, last_modified=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename="model.safetensors")], gated=False)

    def metadata(model, name, revision):
        if name == "config.json":
            return json.dumps(cfg)
        if name == "chat_template.jinja":
            return template
        return None

    monkeypatch.setattr(HfApi, "model_info", lambda self, model, **kwargs: info)
    monkeypatch.setattr(convert, "hub_text", metadata)
    monkeypatch.setattr(convert, "gemma4_config_compat", lambda report: None)
    for name in ("ensure_thought_channel", "ensure_turn_end_stop", "ensure_no_spurious_start_token"):
        monkeypatch.setattr(convert, name, lambda *args, **kwargs: None)
    (snapshot / "chat_template.jinja").write_text(template)
    return cfg, snapshot, info


@pytest.mark.parametrize(("family", "options"), [
    *((family, ["--no-gate"]) for family in sorted(convert.HYBRID_RECIPE)),
    ("falcon_h1", ["--gate-script", "fixture-check"]),
    ("falcon_h1", ["--smoke"]),
])
def test_hybrid(family, options, hub, bundle, tmp_path, monkeypatch):
    cfg, snapshot, _ = hub
    cfg["model_type"] = family
    recipe = convert.HYBRID_RECIPE[family]
    (tmp_path / "litert_torch").mkdir()
    monkeypatch.setattr(convert, "recipe_checkout", lambda recipe: tmp_path)

    monkeypatch.setenv(convert.CAPPED_CHILD_ENV, "1")
    monkeypatch.setattr("check_bundle.check", lambda *args, **kwargs: {
        "engine": "fixture", "backend": "cpu", "seconds": 0, "answer_head": "hello",
        "arithmetic": {}, "prompt": "hello", "pass": True})

    def download(report, model, revision, names):
        assert (model, revision, names) == (MODEL, REV, ["model.safetensors"])
        return snapshot, set()

    monkeypatch.setattr(convert, "download_source", download)
    run = subprocess.run

    def export(cmd, **kwargs):
        if cmd[1] == str(convert.REPO_ROOT / recipe["script"]):
            src, out = map(Path, cmd[2:])
            assert src.resolve() == snapshot
            shutil.copyfile(bundle, out / (src.name + "_int8.litertlm"))
        elif cmd[1] == "fixture-check":
            return SimpleNamespace(returncode=0)
        elif Path(cmd[1]).name == "chat_turns.py":
            result = {"passed": True, "turns": [{}, {}, {}]}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(result), "")
        elif recipe.get("drop_start_token") and cmd[1] == str(convert.REPO_ROOT / recipe["drop_start_token"]):
            shutil.copyfile(cmd[2], cmd[3])
        else:
            return run(cmd, **kwargs)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", export)
    lock = check_build(MODEL, REV, "int8", options, bundle, tmp_path)
    assert lock["recipe"]["export"] == recipe["script"]
    if "--gate-script" in options:
        legacy = json.loads((tmp_path / "out/Tiny.lock.json").read_bytes())
        assert legacy["kind"] == "identity-only"
        assert legacy["bundle"]["sha256"] == lock["bundle"]["sha256"]
        assert (tmp_path / "out/Tiny_int8.lock.json").is_file()


@pytest.mark.parametrize("family", sorted(convert.remote_code.RECIPES))
def test_remote(family, hub, bundle, tmp_path, monkeypatch):
    cfg, snapshot, _ = hub
    cfg["model_type"] = family
    template = (snapshot / "chat_template.jinja").read_text()
    entry = replace(convert.remote_code.RECIPES[family],
                    template_sha256=hashlib.sha256(template.encode()).hexdigest())

    def vet(report, api, model, revision, cfg, pipeline_tag):
        report["decisions"]["remote_recipe"] = {"model_type": cfg["model_type"]}
        return entry, template

    def snapshot_download(model, revision, **kwargs):
        assert (model, revision) == (MODEL, REV)
        return str(snapshot)

    monkeypatch.setattr(convert, "native_model_type", lambda model_type: False)
    monkeypatch.setattr(convert, "vet_remote_recipe", vet)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    run = subprocess.run

    def export(cmd, **kwargs):
        if cmd[1] == str(convert.REPO_ROOT / entry.script):
            assert Path(cmd[2]) == snapshot
            shutil.copyfile(bundle, Path(cmd[3]) / "Tiny_int8.litertlm")
            return SimpleNamespace(returncode=0)
        return run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", export)
    lock = check_build(MODEL, REV, "int8", ["--no-gate"], bundle, tmp_path)
    assert lock["recipe"]["export"] == entry.script


@pytest.mark.parametrize("route", ["adapter", "hunyuan_v1_dense", "qwen3_vl"])
def test_prepared_stock_source(route, hub, bundle, tmp_path, monkeypatch):
    cfg, snapshot, info = hub
    cfg["model_type"] = route
    if route == "adapter":
        cfg["model_type"] = "llama"
        info.siblings.append(SimpleNamespace(rfilename="adapter_config.json"))
        monkeypatch.setattr(convert, "vet_adapter_base", lambda *args: (
            "fixture/Base", SimpleNamespace(sha=BASE_REV), cfg, None))
        monkeypatch.setattr(convert, "download_and_merge_adapter", lambda *args: snapshot)
    elif route == "qwen3_vl":
        monkeypatch.setattr(convert, "extract_qwen3vl_text", lambda *args: snapshot)
    else:
        monkeypatch.setattr(convert, "normalize_static_alpha_rope", lambda *args, **kwargs: snapshot)

    monkeypatch.setattr(convert, "prepare_template", lambda *args: (None, None))
    for name in ("builder_compat", "pin_system_metadata", "install_uniform_sliding", "install_static_longrope",
                 "install_moe_sequential", "install_tokenizer_null_guard", "install_tokenizer_json_for_added"):
        monkeypatch.setattr(convert, name, lambda *args: None)
    monkeypatch.setattr(convert.StageTracker, "install", lambda self: None)

    def export(model, output_dir, **kwargs):
        assert Path(model) == snapshot
        shutil.copyfile(bundle, Path(output_dir) / "model.litertlm")

    monkeypatch.setattr("litert_torch.generative.export_hf.export.export", export)
    lock = check_build(MODEL, REV, "int8", ["--no-gate"], bundle, tmp_path)
    if route == "adapter":
        assert lock["source"]["base"] == {"repo": "fixture/Base", "revision": BASE_REV}


@pytest.mark.parametrize("adapter", [False, True], ids=["checkpoint", "lora"])
def test_local_gemma4(adapter, bundle, tmp_path, monkeypatch):
    base = tmp_path / "local base"
    base.mkdir()
    cfg = dict(model_type="gemma4", hidden_size=1536, num_hidden_layers=35, hidden_size_per_layer_input=1)
    (base / "config.json").write_text(json.dumps(cfg))
    (base / "model.safetensors").write_bytes(b"checkpoint")
    source = base
    if adapter:
        source = tmp_path / "local adapter"
        source.mkdir()
        (source / "adapter_model.bin").touch()
        (source / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
    monkeypatch.setattr(convert, "in_gemma4_env", lambda: True)
    monkeypatch.setattr(convert.gemma4_v2, "supported_platform", lambda: True)
    monkeypatch.setattr(convert.gemma4_v2, "available_ram_bytes", lambda: 32 * 2**30)
    monkeypatch.setattr(convert.gemma4_v2, "prepare_template", lambda *args: {"pass": True})
    monkeypatch.setattr(convert, "ensure_thought_channel", lambda *args: None)
    monkeypatch.setenv("LITERT_LM_CLI", "fixture")
    run = subprocess.run

    def export(cmd, **kwargs):
        if len(cmd) > 2 and cmd[2] == "export":
            shutil.copyfile(bundle, Path(cmd[4]) / "model.litertlm")
        elif len(cmd) > 2 and cmd[2] == "merge":
            shutil.copytree(cmd[3], cmd[5], dirs_exist_ok=True)
        elif len(cmd) > 2 and cmd[2] == "fix":
            shutil.copyfile(cmd[3], cmd[4])
            Path(cmd[4]).with_suffix(".bf16to32.json").write_text("{}")
        else:
            return run(cmd, **kwargs)
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", export)
    files = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(source.iterdir())]
    fingerprint = hashlib.sha256(json.dumps(files, separators=(",", ":")).encode()).hexdigest()
    lock = check_build(str(source), "sha256:" + fingerprint, "int4", ["--no-gate"], bundle, tmp_path)
    assert lock["recipe"]["export"] == "gemma4_v2"


def test_occupied_model_lock_and_failed_write(bundle, tmp_path, monkeypatch):
    report = dict(model=MODEL, recipe="int8", status="built", decisions={}, output_dir=str(tmp_path))
    source = {"repo": MODEL, "revision": REV}
    args = SimpleNamespace(recipe="int8")
    existing = tmp_path / "Tiny.lock.json"
    existing.write_bytes(b"old lock\n")
    path = convert.write_family_lock(args, report, bundle, source)
    assert path == bundle.with_suffix(".lock.json")
    convert.retire_report_identities(report, keep_build_locks=True)
    assert path.is_file()
    convert.retire_report_identities({**report, "recipe": "int4"})
    assert path.is_file()
    convert.retire_report_identities(report)
    assert not path.exists()

    def interrupted(report):
        raise OSError("report interrupted")

    monkeypatch.setattr(convert, "write_report", interrupted)
    with pytest.raises(OSError, match="report interrupted"):
        convert.write_family_lock(args, report, bundle, source)
    assert "lock" not in report and not path.exists()
    assert list(tmp_path.glob(".*.lock.json.*")) == []
    assert existing.read_bytes() == b"old lock\n"


def test_packaged_converter_commit(bundle, tmp_path, monkeypatch):
    import zipfile

    monkeypatch.syspath_prepend(str(convert.REPO_ROOT / "pypi"))
    from hf_to_litertlm import cli as launcher

    # Use the wheel's normal extraction path, outside any converter checkout.
    manifest = {"commit": "c" * 40, "files": {"LICENSE": hashlib.sha256(b"fixture").hexdigest()}}
    payload = tmp_path / "payload.zip"
    with zipfile.ZipFile(payload, "w") as z:
        z.writestr("MANIFEST.json", json.dumps(manifest))
        z.writestr("LICENSE", b"fixture")
    monkeypatch.setattr(launcher, "home", lambda: tmp_path / "installed")
    monkeypatch.setattr(launcher, "PAYLOAD", payload)
    monkeypatch.setattr(convert, "REPO_ROOT", launcher.unpack())
    monkeypatch.setattr(convert, "PACKAGE", "fixture")
    report = dict(status="built", output_dir=str(tmp_path), decisions={})
    path = convert.write_family_lock(SimpleNamespace(recipe="int4"), report, bundle,
                                     {"repo": MODEL, "revision": REV})
    assert json.loads(path.read_text())["converter"]["repo_commit"] == manifest["commit"]

"""Regressions for packaging, dispatch, the comparison and the phone handoff."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import convert
from w2v_ctc_work.test_route import CFG, FIX, entry, rows


def test_payload():
    payload = runpy.run_path(str(ROOT / "pypi/build.py"))["PAYLOAD"]
    required = {"scripts/w2v_ctc_route.py", "asr/fleurs_test.json", "asr/qwen3_asr_clips.py",
                "asr/smoke.py", "scripts/paired_asr.py", "tts/voxcpm2/graph.py", "irodori_tts_work/phone/dit.cc"}
    required.update("w2v_ctc_work/" + f for f in (
        "check.py", "decision.py", "export.py", "languages.py", "layout.py", "original.py", "run.py",
        "reference/pyproject.toml", "reference/uv.lock", "NOTICE.txt", "phone.py", "phone_check.sh",
        "runner.cc", "build.sh"))
    assert required <= set(payload)
    assert all((ROOT / f).is_file() for f in required)


@pytest.mark.parametrize("case", ["adapter", "whisper_arch", "whisper_hint", "conformer", "mixed", "relative"])
def test_existing_dispatch(tmp_path, case):
    # Exercise the actual main entry point, including base validation and Hub read order.
    cfg = dict(CFG)
    flags = []
    files = ["config.json", "model.safetensors", "tokenizer.json"]
    expected = [("org/model", "config.json")]
    task = "text"
    if case == "adapter":
        files = ["config.json", "adapter_config.json", "adapter_model.safetensors"]
        expected += [("org/model", "adapter_config.json"), ("org/base", "config.json")]
    elif case.startswith("whisper"):
        task = "asr"
        cfg["model_type"] = "whisper"
        if case == "whisper_hint":
            cfg["architectures"] = ["WhisperForConditionalGeneration"]
            flags = ["--task", "asr"]
        else:
            expected *= 2
    elif case == "conformer":
        cfg.update(model_type="wav2vec2-conformer", architectures=["Wav2Vec2ConformerForCTC"])
    elif case == "mixed":
        cfg["architectures"] = ["Wav2Vec2ForCTC", "Wav2Vec2ForSequenceClassification"]
    else:
        cfg["model_type"] = "wav2vec2-bert"
    info = SimpleNamespace(sha="7" * 40, last_modified=datetime.now(timezone.utc), config=CFG,
                           siblings=[SimpleNamespace(rfilename=n) for n in files])
    base = SimpleNamespace(sha="8" * 40, siblings=[])
    reads = []

    def read(repo, file, revision):
        reads.append((repo, file))
        if repo == "org/base":
            assert revision == base.sha
            return json.dumps(dict(model_type="llama"))
        assert revision == info.sha
        return json.dumps(cfg if file == "config.json" else dict(base_model_name_or_path="org/base"))

    with patch("huggingface_hub.HfApi.model_info", side_effect=[info, base]) as hub, \
            patch.object(convert, "hub_text", side_effect=read), patch.object(convert, "_REPORT", None), \
            patch.object(convert, "download_source", side_effect=AssertionError("weights")), \
            patch.object(sys, "argv", ["convert.py", "org/model", "--check", "--out", str(tmp_path), *flags]), \
            pytest.raises(SystemExit) as stopped:
        convert.main()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    if case in ("conformer", "mixed", "relative"):
        assert stopped.value.code == 2 and report["status"] == "refused", report
        assert report["refusal"]["reason"] == "no_causal_lm"
    else:
        assert stopped.value.code == 0 and report["status"] == "accepted", report
    assert report["decisions"]["task"] == task
    assert report["decisions"].get("route") != "wav2vec2_ctc"
    if case == "adapter":
        assert report["decisions"]["adapter_base_revision"] == base.sha
    assert reads == expected and hub.call_count == 1 + (case == "adapter")


def test_pinned_ctc_without_matching_hint(tmp_path):
    rc, report = entry(tmp_path, flags=["--task", "asr"], hint={"model_type": "whisper"})
    assert rc == 0 and report["decisions"]["route"] == "wav2vec2_ctc"


@pytest.mark.parametrize("codes", ["eo", ["fr", "eo"], ["en", "fr", "de", "pt", "es", "it", "eo"]])
def test_unknown_language(tmp_path, codes):
    rc, report = entry(tmp_path, card={"language": codes})
    assert rc == 2 and "eo" in report["refusal"]["detail"]


@pytest.mark.parametrize("codes,expected", [
    (["fr", "de"], ["fr_fr", "de_de"]),
    (["multilingual", "fr", "de", "es", "ru", "pt", "it", "en", "nl"],
     ["en_us", "fr_fr", "de_de", "es_419", "pt_br", "it_it"]),
    (["fra", "fr", "ar"], ["fr_fr"]),
    (None, ["en_us", "sw_ke", "hu_hu", "tr_tr", "vi_vn", "id_id"]),
])
def test_plan(tmp_path, codes, expected):
    rc, report = entry(tmp_path, card={"language": codes})
    assert rc == 0 and report["decisions"]["languages"] == expected


@pytest.mark.parametrize("counts", [(50, 10), (51, 9), (60, 0), (30, 30)])
def test_coverage(counts):
    from w2v_ctc_work.decision import decide
    data = rows()
    for r in data[counts[0]:60]:
        r["language"] = "fr_fr"
    ids = [r["id"] for r in data]
    assert decide(data, ids, ["en_us", "fr_fr"])["passed"] == (min(counts) >= 10)
    assert not decide(data, ids, ["en_us", "fr_fr", "de_de"])["passed"]
    assert not decide(data, ids, ["en_us", "de_de"])["passed"]


def test_silence_cannot_supply_the_text():
    from w2v_ctc_work.decision import decide
    data = rows()
    for r in data:
        r["chars"] = int(r["kind"] == "silence")
    ids = [r["id"] for r in data]
    assert not decide(data, ids, ["en_us"])["passed"]
    data[0]["chars"] = 1
    assert decide(data, ids, ["en_us"])["passed"]


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def identity(path):
    return dict(size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def desk(tmp_path, monkeypatch):
    from w2v_ctc_work import phone, run
    mock = tmp_path / "bin"
    mock.mkdir()
    for file in ("runner", "libLiteRt.so", "adb"):
        (mock / file).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(mock))
    monkeypatch.setenv("W2V_CTC_RUNNER", str(mock / "runner"))
    monkeypatch.setenv("W2V_CTC_RUNNER_LIBS", str(mock))
    check = tmp_path / "check"
    check.mkdir()
    p = dict(FIX["params"], stride=1, receptive_field=1, window=8, group=False, do_normalize=False,
             vocab_size=4, graphs=["graph.tflite", "head.tflite"])
    for name in p["graphs"]:
        (tmp_path / name).write_bytes(b"graph")
    convert.write_json(tmp_path / "params.json", p)
    convert.write_json(tmp_path / "vocab.json", FIX["vocab"])
    clips, selected = [], {}
    for i, name in enumerate(phone.NAMES):
        audio = np.arange(8, dtype=np.float32) + i
        logits = np.array(FIX["logits"], np.float32) + i
        inputs = run.inputs(audio, p)
        np.savez(check / f"{name}.input.npz", **inputs)
        np.save(check / f"{name}.reference.npy", logits)
        clips.append(dict(id=f"en_us/{i}", transcript=FIX["text"], kind="speech", frames=8, samples=8))
        selected[name] = dict(id=clips[-1]["id"], waveform_sha256=digest(audio),
                              logits_sha256=digest(logits), frames=8)
    gate = dict(passed=True, reference=dict(phone=selected))
    convert.write_json(check / "comparison.json", dict(gate, rows=clips))
    lock = dict(kind="wav2vec2_ctc", source=dict(repo="org/model", revision="abc"), recipe=dict(id="fp16"),
                artifacts={f.name: identity(f) for f in tmp_path.iterdir() if f.is_file()},
                gate=gate, checks={f.name: identity(f) for f in check.iterdir()})
    report = dict(status="converted_pass", model="org/model", revision="abc", lock="model.lock.json",
                  recipe="fp16", decisions=dict(route=lock["kind"], task="asr", phone_graphs=p["graphs"]))
    convert.write_json(tmp_path / report["lock"], lock)
    convert.write_json(tmp_path / "convert_report.json", report)
    return check


@pytest.mark.parametrize("change", ["pair", "comparison", "input", "reference", "identity", "duplicate",
                                    "short", "mask", "row_frames", "wrong_model"])
def test_no_transfer_on_invalid_fixture(desk, change):
    from w2v_ctc_work import phone
    lockfile = desk.parent / "model.lock.json"
    lock = json.loads(lockfile.read_text())
    comparison = desk / "comparison.json"
    data = json.loads(comparison.read_text())
    row = data["rows"][4]
    inputs = desk / "clip4.input.npz"
    reference = desk / "clip4.reference.npy"
    if change == "pair":
        shutil.copyfile(desk / "clip0.input.npz", inputs)
        shutil.copyfile(desk / "clip0.reference.npy", reference)
    elif change == "comparison":
        row["transcript"] = "B"
    elif change == "input":
        shutil.copyfile(desk / "clip1.input.npz", inputs)
    elif change == "reference":
        shutil.copyfile(desk / "clip1.reference.npy", reference)
    else:
        # Even a freshly hashed malformed fixture must fail structural checks.
        selected = data["reference"]["phone"]
        if change == "identity":
            row["id"] = "other"
        elif change == "duplicate":
            shutil.copyfile(desk / "clip0.input.npz", inputs)
            selected["clip4"]["waveform_sha256"] = selected["clip0"]["waveform_sha256"]
        elif change == "short":
            short = np.load(reference)[:-1]
            np.save(reference, short)
            selected["clip4"]["logits_sha256"] = digest(short)
        elif change == "row_frames":
            row["frames"] -= 1
        elif change == "wrong_model":
            lock["source"]["repo"] = "different"
        else:
            with np.load(inputs) as f:
                bad = dict(f)
            bad["valid"][0] = 0
            np.savez(inputs, **bad)
        lock["gate"]["reference"] = data["reference"]
    convert.write_json(comparison, data)
    if change not in ("pair", "comparison", "input", "reference"):
        lock["checks"] = {f.name: identity(f) for f in desk.iterdir()}
        convert.write_json(lockfile, lock)
    with patch.object(phone.subprocess, "run", side_effect=AssertionError("started transfer")):
        assert phone.main("serial", desk.parent, "cpu", "fp16") == 2


DELEGATE = "CTC delegate 12 14 1 CPU\n"
INVOKE = "CTC invoke 0.013000 12345\n"


@pytest.mark.parametrize("failure", ["cleanup", "pull", "runner", "replace"])
def test_phone_outcomes(desk, failure):
    from w2v_ctc_work import phone

    def simulate(cmd, **kwargs):
        operation = cmd[3]
        rc = 0
        text = ""
        if operation == "shell" and "./run " in cmd[4]:
            text = "CTC runner rc=7\n" if failure == "runner" else DELEGATE + INVOKE + "CTC runner rc=0\n"
        elif operation == "shell" and cmd[4].startswith("rm ") and failure == "cleanup":
            rc = 9
        elif operation == "pull":
            np.array(FIX["logits"], np.float32).tofile(cmd[-1])
            if failure == "pull" and cmd[-1].endswith("clip4.raw"):
                rc = 8
        elif operation == "push" and failure == "replace":
            (desk / "clip4.reference.npy").write_bytes(b"changed")
            (desk.parent / "graph.tflite").write_bytes(b"changed")
            if cmd[4].endswith(".tflite"):
                assert Path(cmd[4]).read_bytes() == b"graph"
        return subprocess.CompletedProcess(cmd, rc, stdout=text)

    with patch.object(phone.subprocess, "run", side_effect=simulate):
        rc = phone.main("serial", desk.parent, "cpu", "fp16")
    result = json.loads((desk / "phone_fp16_cpu.json").read_text())
    assert result["runner"] == ("rc=7" if failure == "runner" else "rc=0")
    assert result["transport"] == ("rc=8" if failure == "pull" else "rc=0")
    assert result["cleanup"] == ("rc=9" if failure == "cleanup" else "rc=0")
    assert result["passed"] == (failure == "replace") and rc == int(failure != "replace")
    if failure != "runner":
        assert all(clip["passed"] for clip in result["images"].values())


@pytest.mark.parametrize("missing", ["serial", "python", "broken_uv"])
def test_stale_report(tmp_path, missing):
    check = tmp_path / "check"
    check.mkdir()
    report = check / "phone_fp16_cpu.json"
    report.write_text('{"passed": true}')
    other = check / "phone_fp16_gpu.json"
    other.touch()
    if missing == "broken_uv":
        (tmp_path / "dirname").symlink_to(shutil.which("dirname"))
        (tmp_path / "uv").symlink_to(shutil.which("false"))
    proc = subprocess.run([shutil.which("bash"), str(ROOT / "w2v_ctc_work/phone_check.sh"),
                           "" if missing == "serial" else "serial", tmp_path, "cpu", "fp16"],
                          env=dict(os.environ, PATH=str(tmp_path)))
    assert proc.returncode == 2 and not report.exists() and other.exists()


@pytest.mark.parametrize("variant,passed", [("fp16", True), ("fp16", False), ("int8", False)])
def test_notice_before_data_and_locked_checks(tmp_path, monkeypatch, variant, passed):
    import w2v_ctc_route as route
    from w2v_ctc_work import check
    out = tmp_path / "out"
    out.mkdir()
    args = SimpleNamespace(model="org/model", check=False, recipe=variant, recipe_given=True, no_gate=False)
    report = dict(revision="a" * 40, decisions=dict(languages=["en_us"], dropped_languages=[]))
    plan = dict(files=["vocab.json"], notices=[], license="", params=dict(graphs=[]), config=dict(
        num_hidden_layers=1, do_stable_layer_norm=True, hidden_act="gelu", feat_extract_activation="gelu"))
    convert.write_json(tmp_path / "vocab.json", FIX["vocab"])

    def notice(folder):
        text = (folder / "NOTICE.txt").read_text()
        assert "Google" in text and "FLEURS" in text and "google/fleurs" in text
        assert "https://creativecommons.org/licenses/by/4.0/" in text and "padding" in text

    def stage(cv, report, name, cmd):
        if name == "reference":
            tmp = cmd[-1]
            notice(tmp / "check")
            for i in range(5):
                for suffix in ("input.npz", "reference.npy"):
                    (tmp / "check" / f"clip{i}.{suffix}").write_bytes(b"fixture")
            cv.write_json(tmp / "original.json", dict(clips=[]))
            cv.write_json(tmp / "expected.json", [])

    replace = Path.replace

    def publish(src, dst):
        if dst.parent == out / "check" and dst.name != "NOTICE.txt":
            notice(dst.parent)
        return replace(src, dst)

    monkeypatch.setattr(Path, "replace", publish)
    with patch.object(route, "inspect", return_value=plan), patch.object(route, "child", stage), \
            patch.object(convert, "download_source", return_value=(tmp_path, False)), \
            patch.object(convert, "verify_source", return_value=[]), patch.object(convert, "write_report"), \
            patch.object(convert, "toolchain_info", return_value={"id": "test"}), \
            patch.object(check, "hf_hub_download", return_value="file"), patch.object(check.run, "Runner"), \
            patch.object(check, "decide", return_value=dict(passed=passed)):
        rc = route.run(convert, args, report, SimpleNamespace(), None, out, set(), CFG)
    assert rc == int(not passed)
    folder = out / "check"
    notice(folder)
    if variant == "int8":
        assert "lock" not in report
    else:
        lock = json.loads((out / report["lock"]).read_text())
        assert len(lock["checks"]) == 11
        assert lock["checks"] == {f.name: identity(f) for f in folder.iterdir() if f.name != "NOTICE.txt"}


@pytest.mark.parametrize("language,letters", [
    ("ja_jp", "日本語 カタカナ"), ("ja_jp", "カタカナ"), ("ja_jp", "日本語"), ("ja_jp", "ｶﾅ"),
    ("sr_rs", "pismo"), ("pa_in", "پنجابی"), ("uz_uz", "ўзбек"), ("mn_mn", "ᠮᠣᠩᠭᠣᠯ"),
])
def test_alternative_scripts(language, letters):
    from w2v_ctc_work import languages, run
    from w2v_ctc_work.decision import decide
    pins = json.loads((ROOT / "asr/fleurs_test.json").read_text())
    vocab = FIX["vocab"].copy()
    for c in letters.replace(" ", ""):
        vocab.setdefault(c, len(vocab))
    assert run.normalize(letters, vocab, FIX["params"])[0]
    chosen, dropped = languages.languages({"language": ["en", language.split("_")[0]]}, pins, vocab)
    assert (chosen, dropped) == (["en_us", language], [])
    assert languages.languages({"language": language}, pins, set(letters)) == ([language], [])
    data = rows()
    assert "language coverage" in decide(data, [r["id"] for r in data], chosen)["failures"]


@pytest.mark.parametrize("output,missing", [
    ("", "delegates"), (INVOKE, "delegates"), (DELEGATE + "CTC invoke  12345\n", "seconds"),
    (DELEGATE + "CTC invoke 0.013000\n", "peak_rss_kib"), (DELEGATE + "CTC invoke 0.013000 0\n", "peak_rss_kib"),
])
def test_missing_measurement(desk, output, missing):
    from w2v_ctc_work import phone

    def simulate(cmd, **kwargs):
        text = ""
        if cmd[3] == "shell" and "./run " in cmd[4]:
            text = (output if "graph.tflite clip3 " in cmd[4] else DELEGATE + INVOKE) + "CTC runner rc=0\n"
        elif cmd[3] == "pull":
            np.array(FIX["logits"], np.float32).tofile(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout=text)

    with patch.object(phone.subprocess, "run", side_effect=simulate):
        rc = phone.main("serial", desk.parent, "cpu", "fp16")
    result = json.loads((desk / "phone_fp16_cpu.json").read_text())
    assert result["runner"] == result["transport"] == result["cleanup"] == "rc=0"
    assert rc == 1 and not result["passed"]
    assert all(part in result["error"] for part in ("clip3", "graph.tflite", missing))


@pytest.mark.parametrize("license_id,supplied", [
    ("apache-2.0", ["LICENSE.md", "Licence.txt", "COPYING.LESSER", "notice.rst"]),
    ("mit", ["NOTICE.txt"]), ("apache-2.0", []), ("mit", []), ("cc-by-4.0", []),
])
def test_checkpoint_license(tmp_path, license_id, supplied):
    import w2v_ctc_route as route
    from w2v_ctc_work.test_route import FILES, tensors
    out = tmp_path / "out"
    out.mkdir()
    args = SimpleNamespace(model="org/model", check=False, recipe_given=False, no_gate=True)
    report = dict(revision="b" * 40, decisions={})
    info = SimpleNamespace(card_data={"language": "en", "license": license_id})
    for name in supplied:
        (tmp_path / name).write_bytes(name.encode() + b"\r\n")
    convert.write_json(tmp_path / "vocab.json", FIX["vocab"])

    def read(repo, name, sha):
        return json.dumps(FIX["vocab"] if name == "vocab.json" else {})

    with patch.object(route, "header", return_value=tensors()), patch.object(route, "child"), \
            patch.object(convert, "hub_text", side_effect=read), patch.object(convert, "write_report"), \
            patch.object(convert, "download_source", return_value=(tmp_path, False)), \
            patch.object(convert, "verify_source", return_value=[]), patch.object(convert, "toolchain_info", return_value={}):
        assert route.run(convert, args, report, info, None, out, FILES | set(supplied), CFG) == 0
    lock = json.loads((out / report["lock"]).read_text())
    for name in supplied or ["LICENSE"]:
        assert name in lock["artifacts"] and lock["artifacts"][name] == identity(out / name)
    if supplied:
        assert not (out / "LICENSE").exists()
        for name in supplied:
            assert (out / name).read_bytes() == (tmp_path / name).read_bytes()
    else:
        path = {"apache-2.0": "LICENSE", "mit": "w2v_ctc_work/MIT.txt",
                "cc-by-4.0": "w2v_ctc_work/CC-BY-4.0.txt"}[license_id]
        assert path in runpy.run_path(str(ROOT / "pypi/build.py"))["PAYLOAD"]
        text = (out / "LICENSE").read_text()
        assert args.model in text and report["revision"] in text
        assert text.endswith((ROOT / path).read_text())


LATE_LOG = "INFO: [accelerator_registry.cc:43] DestroyAccelerator: name=CpuAccelerator\n"


@pytest.mark.parametrize("output,transport,passed", [
    (DELEGATE + INVOKE + "CTC runner rc=0\r\n" + LATE_LOG, "rc=0", True),
    ("CTC runner rc=0\n" + DELEGATE + INVOKE + LATE_LOG, "rc=0", True),
    (DELEGATE + INVOKE + LATE_LOG, "missing runner exit status", False),
    (DELEGATE + INVOKE + "CTC runner rc=0\nCTC runner rc=0\n", "missing runner exit status", False),
    (DELEGATE + INVOKE + "CTC runner rc=0 more\n", "missing runner exit status", False),
    (DELEGATE + INVOKE + "INFO: CTC runner rc=0\n" + LATE_LOG, "missing runner exit status", False),
    ("CTC runner rc=3\n" + LATE_LOG, "rc=0", False),
])
def test_runner_marker_before_late_stderr(desk, output, transport, passed):
    from w2v_ctc_work import phone

    def simulate(cmd, **kwargs):
        text = ""
        if cmd[3] == "shell" and "./run " in cmd[4]:
            text = output
        elif cmd[3] == "pull":
            np.array(FIX["logits"], np.float32).tofile(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout=text)

    with patch.object(phone.subprocess, "run", side_effect=simulate):
        rc = phone.main("serial", desk.parent, "cpu", "fp16")
    result = json.loads((desk / "phone_fp16_cpu.json").read_text())
    assert result["transport"] == transport and result["cleanup"] == "rc=0"
    assert result["passed"] is passed and rc == int(not passed)

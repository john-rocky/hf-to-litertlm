"""Regressions for the handoff from shared dispatch and the two runtime readers."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import convert
import ocr_check as ocr
import paddleocr_vl_route as route
from ocr_pages import phone_check
import verify_lock
from test_ocr_check import table
from test_paddleocr_vl_route import FILES, checkpoint, invoke


def test_paddle_before_stock_gate_and_finer_int8(tmp_path):
    from int8_picked import staged_outputs

    cfg, tensors = checkpoint()
    nested = (FILES - {"model.safetensors"}) | {"sub/model.safetensors"}
    code, report = invoke(tmp_path / "stock", {}, tensors, nested)
    assert code == 2 and report["refusal"]["reason"] == "no_model_type"

    out = tmp_path / "ocr"
    stage = out / ".finer-retry"
    with (staged_outputs(stage),
          patch.object(convert, "base_model_decision") as stock_gate,
          patch.object(convert, "needs_finer_int8") as retry,
          patch.object(convert, "lock_finer_output") as lock,
          patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2]))):
        code, report = invoke(out, cfg, tensors)
    stock_gate.assert_not_called()
    retry.assert_not_called()
    lock.assert_not_called()
    assert code == 0 and report["status"] == "accepted"
    assert report["decisions"]["route"] == route.ROUTE and "finer_int8" not in report
    assert list(out.iterdir()) == [out / "convert_report.json"]


def test_report_interrupt_precedes_hub(tmp_path):
    with (patch.object(sys, "argv", ["convert.py", "org/model", "--out", str(tmp_path)]),
          patch.object(convert, "_REPORT", None),
          patch.object(convert, "write_report", side_effect=SystemExit(0)),
          patch("huggingface_hub.HfApi.model_info", side_effect=OSError) as info,
          pytest.raises(SystemExit)):
        convert.main()
    info.assert_not_called()


@pytest.mark.parametrize("change", ["same", "crlf", "compact", "timestamp", "duplicate", "extra", "symlink", "absent"])
def test_report_handoff(tmp_path, change):
    write = convert.write_report
    path = tmp_path / "convert_report.json"
    accepted = change in {"same", "crlf", "compact"}
    observed = []

    def intercept(report):
        write(report)
        if report["revision"] is not None:
            return
        initial = path.read_text(encoding="utf-8")
        observed.append(initial)
        if change == "crlf":
            path.write_text(initial.replace("\n", "\r\n"), encoding="utf-8", newline="\n")
            assert b"\r\n" in path.read_bytes()
        elif change == "compact":
            path.write_text(json.dumps(report, sort_keys=True), encoding="utf-8", newline="\n")
        elif change == "timestamp":
            write(dict(report, timestamp="2000-01-01T00:00:00"))
        elif change == "duplicate":
            data = '{"status":"changed",' + initial[1:]
            path.write_text(data, encoding="utf-8", newline="\n")
        elif change == "extra":
            (tmp_path / "unrelated").touch()
        elif change == "symlink":
            target = tmp_path.parent / (tmp_path.name + ".json")
            path.rename(target)
            try:
                path.symlink_to(target)
            except (OSError, NotImplementedError) as exc:
                pytest.skip(f"Cannot create a symlink on this platform: {exc}")
        elif change == "absent":
            path.unlink()

    with (patch.object(convert, "write_report", intercept),
          patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])) as prompts):
        if change == "absent":
            with pytest.raises(FileNotFoundError):  # invoke also reads the missing report
                invoke(tmp_path, *checkpoint())
        else:
            code, report = invoke(tmp_path, *checkpoint())
            assert (code, report["status"]) == ((0, "accepted") if accepted else (2, "started"))
    assert len(observed) == 1
    assert prompts.called == accepted


@pytest.mark.parametrize("extra", [
    "LICENSE", "LICENSE-APACHE", "NOTICE.safetensors", "NOTICE", "NOTICE.en", "docs/guide/diagram.svg",
    "PP-DocLayoutV2/inference.pdiparams", "PP-DocLayoutV2/inference.pdmodel",
    "PP-DocLayoutV2/config.json", "PP-DocLayoutV2/inference.yml", ".eval_results/report.json",
])
def test_ignored_companions_never_downloaded(tmp_path, extra):
    with patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])):
        # Exercise the real download selector, intercept only its file transfer.
        cfg, tensors = checkpoint()
        cv = MagicMock()
        cv.refuse.side_effect = lambda report, reason, detail, hint: pytest.fail(detail)

        def download(report, repo, revision, names):
            assert names == sorted(FILES - {"model.safetensors"})
            return tmp_path, set()

        cv.download_source.side_effect = download
        args = SimpleNamespace(model="org/ocr", recipe_given=False, check=True, smoke=False,
                               reference=None, source_check=False, gate_script=None)
        report = dict(revision="a"*40, decisions={})
        info = SimpleNamespace(card_data={})
        with patch.object(route, "header", return_value=tensors) as header:
            assert route.run(cv, args, report, info, None, tmp_path, cfg, FILES | {extra}) == 0
        header.assert_called_once_with(args.model, report["revision"], "model.safetensors")
        cv.download_source.assert_called_once()


@pytest.mark.parametrize("extra", ["unknown.py", "archive/ocr.mnn", "other/NOTICE", "other/LICENSE-MIT",
                                   "PP-DocLayoutV20/config.json", "sub/PP-DocLayoutV2/config.json",
                                   "archive/ocr.mnn.txt", "docs/archive.rst", "assets/image.svg"])
def test_unlisted_path_in_report(tmp_path, extra):
    code, report = invoke(tmp_path, *checkpoint(), FILES | {extra})
    assert code == 2 and extra in report["refusal"]["detail"]


@pytest.mark.parametrize("bound", [512, 639, 640, 0, None])
def test_runtime_limit_after_prefill(monkeypatch, tmp_path, bound):
    lm = MagicMock()
    monkeypatch.setitem(sys.modules, "litert_lm", lm)
    engine = lm.Engine.return_value.__enter__.return_value
    engine.eos_token_ids = [[2]]
    chat = engine.create_conversation.return_value.__enter__.return_value
    chat.send_message.return_value.contents = "Harbor"
    chat.get_benchmark_info.return_value = SimpleNamespace(last_prefill_token_count=420, last_decode_token_count=92)
    monkeypatch.setattr(ocr, "runtime_context", lambda conv: bound, raising=False)
    settings = dict(languages=[], stops=[2], ids={"OCR:": [1]*420}, cache=4096)
    scores = ocr.compare("model", [table("Harbor", "OCR:")], settings, tmp_path, .01, .005, 512)
    assert scores["context"] == (bound or None)
    assert scores["passed"] == (bound == 640)
    assert scores["pages"][0]["bundle"]["finish"] == ("stop" if bound == 640 else "unknown")


@pytest.mark.parametrize("count", [92, 513])
def test_unidentified_reader_is_not_audited(count):
    result = ocr.runtime_reply(lambda n: dict(tokens=min(n, count), prompt_tokens=420, context=4096), 512)
    assert result["finish"] == "unknown"


@pytest.mark.parametrize("version,context,valid", [
    (None, 4096, False), ("0.20.2", 4096, True), ("0.20.1", 4096, False),
    ("0.20.1", 512, True), ("0.20.1", None, True), ("0.20.1", 640, True),
])
def test_native_reader_requires_version_and_actual_limit(tmp_path, monkeypatch, version, context, valid):
    for name in ("page", "liblitert-lm.so"):
        (tmp_path / name).touch()
    monkeypatch.setenv("OCR_READER_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["phone_check.py", "--local", "linux", str(tmp_path), "cpu"])
    refs = dict(max_new_tokens=512, context=4096, pages=[table("Harbor", "OCR:")], page_limit=.01,
                pool_limit=.005, card_languages=[], model_sha256="test")
    monkeypatch.setattr(phone_check, "inputs", lambda out: (out / "model", refs))
    monkeypatch.setattr(phone_check, "audited_build", lambda *args: valid, raising=False)
    data = dict(response=dict(content="Harbor"), prefill_count=420, decode_count=92,
                prefill_tps=2, decode_tps=1, version=version, context=context)
    with patch.object(phone_check.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(data).encode())):
        code = phone_check.main()
    result = json.loads((tmp_path / "check/linux_f32_cpu.json").read_text(encoding="utf-8"))
    expected = valid and version == "0.20.1" and context == 640
    assert code == (0 if expected else 1)
    assert result["passed"] is expected
    row, = result["pages"]
    assert row["prompt"] == "OCR:"
    assert row["bundle"]["finish"] == ("stop" if expected else "unknown")
    assert result["context"] == context


def test_unverified_native_files(tmp_path, monkeypatch):
    for name in ("page", "liblitert-lm.so"):
        (tmp_path / name).write_bytes(b"another build")
    assert not phone_check.audited_build(tmp_path, True)
    lib = tmp_path / "liblitert-lm.so"
    digests = {p.name: phone_check.sha256(p) for p in (tmp_path / "page", lib, ROOT / "ocr_pages/page.c")}
    record = dict(version="0.20.1", arch="linux_x86_64", sha256=digests)
    (tmp_path / "build.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")
    assert not phone_check.audited_build(tmp_path, True)  # self-declared version, wrong release bytes
    monkeypatch.setitem(phone_check.LIBRARIES, "linux_x86_64", digests[lib.name])
    assert phone_check.audited_build(tmp_path, True)
    (tmp_path / "page").write_bytes(b"replacement")
    assert not phone_check.audited_build(tmp_path, True)


@pytest.mark.parametrize("task", [" --task document", ""])
def test_paddle_replay_uses_auto_dispatch(tmp_path, task):
    model, revision = "org/page", "a"*40
    path = tmp_path / "page.lock.json"
    lock = dict(kind=route.ROUTE, task="document", source=dict(repo=model, revision=revision),
                command=f"{convert.COMMAND} {model} --revision {revision}{task} --recipe fp16",
                recipe=dict(id="fp16"), converter=dict(sha256="test"), toolchain={}, bundle=dict(sha256="same", size=4, file="page.litertlm"))
    path.write_text(json.dumps(lock), encoding="utf-8", newline="\n")

    def rebuild(cmd):
        assert cmd[2:cmd.index("--out")] == [model, "--revision", revision, "--recipe", "fp16"]
        rebuilt = Path(cmd[cmd.index("--out")+1]) / path.name
        rebuilt.write_text(path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        return SimpleNamespace(returncode=0)

    with (patch.object(sys, "argv", ["verify_lock.py", str(path)]),
          patch.object(convert, "OUT_ROOT", tmp_path), patch.object(convert, "toolchain_info", return_value={}),
          patch.object(convert, "converter_info", return_value=lock["converter"]),
          patch.object(verify_lock.subprocess, "run", side_effect=rebuild)):
        assert verify_lock.main() == 0


def test_audited_prefix_replay():
    calls = []

    def generate(budget):
        calls.append(budget)
        return dict(text="a" * budget, tokens=budget, prompt_tokens=420, context=1024, reader_version="0.20.1")

    reply = ocr.runtime_reply(generate, 512)
    assert calls == [513, 512] and reply["finish"] == "length" and len(reply["text"]) == 512

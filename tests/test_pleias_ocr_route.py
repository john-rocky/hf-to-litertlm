"""Offline dispatch, parity, padding and cache checks for the pinned OCR route."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import convert
import pleias_ocr_route as route
import verify_lock
from pleias_ocr_work.check import compare, score
from pleias_ocr_work.engine import Session
from pleias_ocr_work.shapes import DEC_BATCH, LINES, STEPS


def invoke(out, *flags):
    argv = ["convert.py", route.MODEL, "--out", str(out), *flags]
    with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), pytest.raises(SystemExit) as stop:
        convert.main()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("flags,reason", [
    ([], "pleias_source"),
    (["--revision", "main"], "pleias_source"),
    (["--revision", route.PIN, "--int4"], "pleias_precision"),
    (["--revision", route.PIN, "--recipe", "int8"], "pleias_precision"),
    (["--revision", route.PIN, "--gate-script", "external.py"], "pleias_check"),
])
def test_refuse_before_network(tmp_path, flags, reason):
    with patch.object(route, "fetch") as fetch:
        code, report = invoke(tmp_path, *flags)
    fetch.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == reason


def test_preflight_and_digest(tmp_path, monkeypatch):
    source = tmp_path / "snapshot"
    (source / "torch").mkdir(parents=True)
    for name in ("README.md", "torch/manifest.json"):
        (source / name).write_text(name)
    hashes = {name: convert.sha256_file(source / name) for name in ("README.md", "torch/manifest.json")}
    hashes["torch/models.py"] = "0" * 64
    (source / "torch/models.py").write_text("raise AssertionError()")
    (tmp_path / "source.json").write_text(json.dumps(hashes))
    monkeypatch.setattr(route, "WORK", tmp_path)
    monkeypatch.setenv("PLEIAS_OCR_SNAPSHOT", str(source))
    code, report = invoke(tmp_path, "--revision", route.PIN, "--check")
    assert code == 0 and report["recipe"] == "float32" and report["status"] == "accepted"
    assert report["decisions"]["task"] == "document"
    with patch.object(route, "stage") as stage:
        code, report = invoke(tmp_path, "--task", "document", "--revision", route.PIN)
    stage.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == "pleias_digest"


@pytest.mark.parametrize("passed,code,status", [
    (False, 0, "converted_check_failed"), (True, 1, "converted_check_failed"),
    (True, 0, "converted_pass"), (None, 0, "built"),
])
def test_checked_status_and_artifact_lock(tmp_path, passed, code, status):
    def fetch(cv, report, source, command, preflight):
        (source / "pleias_ocr").mkdir(parents=True)
        (source / "README.md").write_text("card")
        return {}

    def stage(cv, report, name, source, folder, *args):
        if name == "export":
            folder.mkdir()
            (folder / "det.tflite").write_bytes(b"model")
            return 0
        assert name == "check" and passed is not None
        args[0].mkdir()
        (args[0] / "comparison.json").write_text(json.dumps(dict(passed=passed)))
        return code

    flags = ["--no-gate"] if passed is None else []
    with patch.object(route, "fetch", fetch), patch.object(route, "stage", stage):
        rc, report = invoke(tmp_path, "--revision", route.PIN, *flags)
    assert report["status"] == status
    if status == "converted_check_failed":
        assert rc == 1 and "lock" not in report
        return
    assert rc == 0
    lock = json.loads(Path(report["lock"]).read_text())
    assert verify_lock.conversion_args(lock["command"]) == [
        route.MODEL, "--revision", route.PIN, "--task", "document", "--recipe", "float32"]
    assert lock["artifacts"]["det.tflite"]["sha256"] == convert.sha256_file(tmp_path / "det.tflite")


def test_exact_cer_boundary_and_lines():
    ref = "語" * 100
    assert score(ref, ref[:-1])["passed"]
    assert not score(ref, ref[2:])["passed"]
    assert not score(ref, ref[:50] + "\n" + ref[50:])["passed"]
    assert score("ab", "ba")["edits"] == 2
    assert score("", "")["passed"]


def test_metrics():
    assert compare(np.zeros(3), np.zeros(3)) == (0., 1.)
    assert compare(np.array([1., 0.]), np.array([0., 1.])) == (1., 0.)
    with pytest.raises(ValueError, match="non-finite"):
        compare(np.ones(1), np.array([np.nan]))
    with pytest.raises(ValueError, match="shapes"):
        compare(np.zeros(2), np.zeros(1))


def test_preserve_successor_end_and_trim_pairs(tmp_path):
    session = Session(tmp_path, "rel2", 1)
    outputs = [np.zeros((1, LINES, LINES + 1)), np.zeros((1, LINES))]
    outputs[0][0, :, -1] = 12
    outputs += [np.zeros((1, LINES, d)) for d in (LINES, LINES, 25, LINES, LINES, LINES, 3, 2)]
    with patch.object(session, "invoke", return_value=outputs) as call:
        result = session(np.zeros((1, 5, 34)))
    assert result[0].shape == (1, 5, 6) and np.all(result[0][0, :, -1] == 12)
    assert result[7].shape == (1, 5, 5) and result[4].shape == (1, 5, 25)
    assert np.all(call.call_args.args[-1][5:] == -1e9)


@pytest.mark.parametrize("t", [0, 7, STEPS - 1])
def test_append_only_current_key_and_value(tmp_path, t):
    session = Session(tmp_path, "math_dec", 1)
    b = DEC_BATCH + 1

    def step(key, tokens, pos, sk, sv, ck, cv, cross, mask):
        assert key == "step" and np.all(mask[:t] == 0) and mask[-1] == 0
        assert np.all(mask[t:-1] == -1e9) and np.all(cross[:, 4:] == -1e9)
        new = np.broadcast_to(tokens[None, :, None, None, None], (3, DEC_BATCH, 8, 1, 24))
        return tokens[:, None], new, -new

    history = np.ones((3, b, 8, t, 24), "f")
    memory = np.ones((3, b, 8, 4, 24), "f")
    with patch.object(session, "invoke", step):
        logits, k, v = session(np.arange(b), np.array([t]), history, history, memory, memory, np.zeros((b, 4)))
    assert k.shape[3] == t + 1 and np.all(k[:, :, :, :t] == 1)
    np.testing.assert_array_equal(k[0, :, 0, -1, 0], logits[:, 0])
    np.testing.assert_array_equal(v[0, :, 0, -1, 0], -np.arange(b))


def test_unsupported_canvas_stops_before_invocation(tmp_path):
    with pytest.raises(RuntimeError, match="det.*canvas"):
        Session(tmp_path, "det", 1)(np.zeros((1, 1, 32, 64)))


def test_mask_restores_original_batch_edge():
    import torch
    from pleias_ocr_work.export import masked

    stem = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 2, 2), torch.nn.Conv2d(1, 1, 3, padding=1)).eval()
    with torch.no_grad():
        for p in stem.parameters():
            p.fill_(1.)
    x = torch.ones(1, 1, 8, 12)
    padded = torch.nn.functional.pad(x, (0, 4))
    mod = masked(stem, (padded,), "rec_base")
    y, = mod(padded, (torch.arange(16) < 12).float())
    torch.testing.assert_close(y[..., :6], stem(x))

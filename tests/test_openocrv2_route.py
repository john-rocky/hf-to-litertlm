"""Nested dispatch, tensor contracts, small LiteRT graphs and offline runner replay."""

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "openocr_work"
sys.path.insert(0, str(ROOT / "scripts"))
import convert
import openocrv2_route as route

sys.path.insert(0, str(WORK))
import contract
import export_det
import export_rec

sys.path.pop(0)


def configs():
    det = dict(
        model_type="openocrv2_det",
        architecture="hgnetv2_b4",
        image_size=1600,
        stride=4,
        upsample=4,
        num_coefficients=14,
        deformable=True,
        score_threshold=0.2,
        nms_threshold=0.5,
        max_candidates=2000,
    )
    enc = dict(
        dims=[32, 32, 32],
        num_heads=[1, 1, 1],
        depths=[6, 6, 6],
        out_channels=16,
        sub_k=[[1, 1], [2, 1], [-1, -1]],
        last_stage=True,
        mixer=[["Conv"] * 6, ["Conv"] * 2 + ["Global"] * 4, ["Global"] * 6],
    )
    rec = dict(
        model_type="openocrv2_rec",
        variant="ctc",
        characters=["blank", "a", "字"],
        vocab_size=3,
        architecture=dict(
            model_type="rec",
            algorithm="SVTRv2",
            Transform=None,
            in_channels=3,
            Encoder=enc,
            Decoder=dict(out_channels=3),
        ),
        preprocess=dict(
            base_shape=[[64, 64], [96, 48], [112, 40], [128, 32]], base_h=32, ceil=False, max_ratio=20
        ),
    )
    return det, rec


def test_nested_only():
    det, rec = configs()
    reads = []

    def read(name):
        reads.append(name)
        return json.dumps(det if name.startswith("det/") else rec)

    assert not route.detect(route.FILES[:-1], read)
    assert not reads
    assert route.detect(route.FILES, read) == (det, rec)
    assert reads == ["det/config.json", "rec_ctc/config.json"]
    rec["variant"] = "ar"
    assert not route.detect(route.FILES, read)
    rec["variant"] = "ctc"
    det["model_type"] = "unrelated"
    reads.clear()
    assert not route.detect(route.FILES, read)
    assert reads == ["det/config.json"]
    assert not route.detect(route.FILES, lambda _: "{")


def test_second_probe_rate_limit(capsys):
    def read(name):
        if name == "det/config.json":
            return json.dumps(configs()[0])
        convert.hub_retry._retry("GET", urlsplit("https://huggingface.co/config.json"), {}, 0)

    with patch.object(convert.hub_retry.time, "sleep") as sleep:
        assert route.detect(route.FILES, read) is None
        sleep.assert_not_called()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("change", ["none", "blob", "stride", "languages"])
def test_dispatch(tmp_path, change):
    det, rec = configs()
    if change == "stride":
        det["stride"] = 8
    blobs = dict(contract.CODE)
    if change == "blob":
        blobs[next(iter(blobs))] = "bad"
    files = {**dict.fromkeys(route.FILES), **blobs}
    info = SimpleNamespace(
        sha="a" * 40,
        last_modified=datetime.datetime.now(datetime.UTC),
        siblings=[SimpleNamespace(rfilename=k) for k in files],
        card_data={"language": ["fr" if change == "languages" else "Chinese"]},
    )
    argv = ["convert.py", "test/other-alphabet", "--check", "--out", str(tmp_path)]
    with (
        patch.object(sys, "argv", argv),
        patch.object(convert, "_REPORT", None),
        patch("huggingface_hub.HfApi.model_info", return_value=info),
        patch(
            "huggingface_hub.HfApi.list_repo_tree",
            return_value=[SimpleNamespace(path=k, blob_id=v) for k, v in blobs.items()],
        ),
        patch.object(
            route, "read_config", side_effect=lambda m, k, s: json.dumps(det if k.startswith("det/") else rec)
        ),
        patch.object(convert, "hub_text", return_value=None),
        patch.object(convert, "download_source") as fetch,
        pytest.raises(SystemExit) as stop,
    ):
        convert.main()
    fetch.assert_not_called()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["decisions"]["route"] == "openocrv2"
    assert stop.value.code == (0 if change == "none" else 2)
    if change != "none":
        reason = {"blob": "reviewed first", "stride": "stride=8", "languages": "cover none"}
        assert reason[change] in report["refusal"]["detail"]
    else:
        assert report["decisions"]["coverage"] == contract.coverage(["Chinese"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("image_size", 1024),
        ("upsample", 2),
        ("deformable", False),
        ("num_coefficients", 8),
        ("architecture", "other"),
    ],
)
def test_bad_detector(key, value):
    det, rec = configs()
    det[key] = value
    with pytest.raises(ValueError, match=key):
        contract.validate(det, rec)


@pytest.mark.parametrize(
    "key,value", [("depths", [6, 6, 5]), ("num_heads", [1, 2, 1]), ("sub_k", [[2, 2]]), ("last_stage", False)]
)
def test_bad_recognizer(key, value):
    det, rec = configs()
    rec["architecture"]["Encoder"][key] = value
    with pytest.raises(ValueError, match="head width" if key == "num_heads" else key):
        contract.validate(det, rec)


def test_weight_coverage(tmp_path):
    p = tmp_path / "model.safetensors"
    save_file({"a": np.ones(3, np.float32)}, p)
    for expected, reason in [({}, "unused"), ({"b": (3,)}, "missing"), ({"a": (2,)}, "expected")]:
        with pytest.raises(ValueError, match=reason):
            contract.check_weights(tmp_path, expected)


def random_weights(path, shapes):
    path.mkdir()
    rng = np.random.default_rng(42)
    weights = {
        name: (
            np.array(0, dtype=np.int64)
            if not shape
            else np.ones(shape, np.float32)
            if name.endswith("running_var")
            else rng.standard_normal(shape, dtype=np.float32) * 0.01
        )
        for name, shape in shapes.items()
    }
    save_file(weights, path / "model.safetensors")
    contract.check_weights(path, shapes)


def test_small_graphs(tmp_path):
    det, rec = configs()
    contract.validate(det, rec)
    random_weights(tmp_path / "det", contract.detector_shapes(det))
    random_weights(tmp_path / "rec", contract.recognizer_shapes(rec))
    shapes = {"scene": (32, 32), "document": (64, 32), "full": (64, 64)}
    export_det.export(tmp_path / "det", tmp_path, det, shapes)
    path = tmp_path / "det.tflite"
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(path.read_bytes()))
    assert len(model.subgraphs) == 3
    buffers = [
        {t.name: t.buffer for t in sg.tensors if t.name.endswith(b".kernel")} for sg in model.subgraphs
    ]
    assert buffers[0] and buffers[0] == buffers[1] == buffers[2]
    interp = Interpreter(model_path=str(path))
    for key, (h, w) in shapes.items():
        pred = interp.get_signature_runner(key)(rgb=np.zeros((1, h, w, 3), np.float32))["predictions"]
        assert pred.shape == (1, h // 4, w // 4, 30) and np.isfinite(pred).all()
    export_rec.export(tmp_path / "rec", tmp_path / "rec.tflite", rec, "fp16", {})
    # The host dependency set is isolated from the main converter.
    subprocess.run(
        [
            "uv",
            "run",
            "--frozen",
            "--project",
            str(WORK),
            "python",
            "-c",
            """
import numpy as np
import ocr
from ai_edge_litert.interpreter import Interpreter
crops=[np.ones((32,w,3),np.uint8) for w in (64,96,640)]
batches=list(ocr.batches(crops))
assert len(batches)==2
batch,args=batches[1]
assert batch==[(1,0,40,112),(0,124,48,96)]
assert not args['mask4'][0,:,28:31].any()
assert set(args['lines1'])=={0,1,2}
run=Interpreter(model_path='rec.tflite',num_threads=1).get_signature_runner('ctc')
y=ocr.run(run,args)
assert y.shape==(1,160,3)
np.testing.assert_allclose(y.sum(-1),1,atol=1e-5)
probs=np.eye(3,dtype=np.float32)[[[1,1,0,1,2,2]]]
assert ocr.read_strip(probs,[(0,0,32,24)],['blank','a','字'])==[('aa字',1.)]
""",
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(WORK)),
        check=True,
    )


FAKE = r"""#!/usr/bin/env bash
set -eu
[[ $1 == -s && $2 == fake && /dev/stdin -ef /dev/null ]]
shift 2
echo "$@" >> "$TRACE"
case "$1" in
    shell)
        if [[ $2 == "rm -rf "* && $FAULT == cleanup ]]; then exit 17; fi
        bash -ec "$2" ;;
    push) [[ $# == 3 && -f $2 ]]; cp "$2" "$3" ;;
    pull)
        if [[ $2 == */rec_0.f32 && $FAULT == missing ]]; then exit 0; fi
        cp "$2" "$3"
        if [[ $2 == */rec_0.f32 && $FAULT == wrong ]]; then
            python3 -c 'import sys; p=sys.argv[1]; open(p,"r+b").write(bytes(__import__("os").stat(p).st_size))' "$3"
        fi ;;
    *) exit 2 ;;
esac
"""


def synthetic(out, runner, libs, variant="mixed"):
    check = out / "check"
    check.mkdir(parents=True)
    libs.mkdir()
    (libs / "libLiteRt.so").touch()
    runner.write_text('#!/bin/sh\ncp "$SYNTHETIC/$5" "$5"\n')
    report = dict(status="converted_pass", recipe=variant, lock="ocr.lock.json", decisions=dict(examples={}), artifacts={})
    for file in ("rec.tflite", "det.tflite"):
        (out / file).write_bytes(b"test")
    (out / "characters.json").write_text('["blank","a"]')
    (out / "ocr.json").write_text(
        json.dumps(
            dict(
                decode=dict(
                    stride=4, score_threshold=0.2, max_candidates=2, nms_threshold=0.5, min_box_side=4
                )
            )
        )
    )
    basis = np.zeros((14, 28), np.float32)
    basis[0, :8] = [-2, -1, 2, -1, 2, 1, -2, 1]
    np.save(out / "basis.npy", basis)
    for stem in ("det_scene", "det_document", "rec_0", "rec_1", "rec_2"):
        rec = stem.startswith("rec")
        meta = (
            dict(file="rec.tflite", signature="ctc", batch=[[0, 0, 32, 4]])
            if rec
            else dict(file="det.tflite", signature=stem[4:], scale=[1, 1], hw=[32, 32], shape=[32, 32, 3])
        )
        meta["count"] = 1
        report["decisions"]["examples"][stem] = meta
        y = np.float32([[[0, 1]]]) if rec else np.full((1, 8, 8, 30), -5, np.float32)
        if not rec:
            y[0, 4, 4, :3] = [5, 5, 1]
        y.tofile(out / (stem + ".f32"))
        np.save(check / (stem + ".reference.npy"), y)
        keys = ["rgb"]
        if rec:
            keys += ["mask2", "mask4", "pool"] + [
                f"{s}{i}" for i in [1, 2] for s in ["lines", "positions", "inverse", "local"]
            ]
        inputs = dict.fromkeys(keys, np.zeros(1, np.float32))
        if rec:
            inputs["pool"] = np.full((1, 4, 1, 1), 0.25, np.float32)
        np.savez(check / (stem + ".input.npz"), **inputs)
    for name in route.ARTIFACTS:
        report["artifacts"][name] = dict(sha256=hashlib.sha256((out / name).read_bytes()).hexdigest())
    lock = dict(kind="openocrv2", artifacts=report["artifacts"],
                recipe=dict(id=variant, examples=report["decisions"]["examples"]))
    (out / report["lock"]).write_text(json.dumps(lock))
    (out / "convert_report.json").write_text(json.dumps(report))


@pytest.mark.parametrize("fault", [
    "none", "wrong", "missing", "exit", "hash", "empty", "decoder", "cleanup", "count", "short", "zero",
    "variant", "float32", "characters.json", "basis.npy", "check/rec_0.input.npz", "check/det_scene.reference.npy",
])
def test_fake_adb(tmp_path, fault):
    out = tmp_path / "out"
    runner = tmp_path / "runner"
    libs = tmp_path / "libs"
    variant = "float32" if fault in ("float32", "variant") else "mixed"
    if "OPENOCR_TEST_OUT" in os.environ and fault in ("none", "wrong", "missing", "exit", "hash", "cleanup"):
        shutil.copytree(os.environ["OPENOCR_TEST_OUT"], out)
        variant = json.loads((out / "convert_report.json").read_text())["recipe"]
        runner = Path(os.environ["OPENOCR_RUNNER"])
        libs = Path(os.environ["OPENOCR_RUNNER_LIBS"])
    else:
        synthetic(out, runner, libs, "float32" if fault == "float32" else "mixed")
    if fault in ("empty", "count", "short", "zero"):
        path = out / "convert_report.json"
        report = json.loads(path.read_text())
        examples = report["decisions"]["examples"]
        if fault == "empty":
            np.zeros((1, 1, 2), np.float32).tofile(out / "rec_0.f32")
            examples["rec_0"]["batch"] = []
        elif fault == "short":
            del examples["rec_2"]
        else:
            examples["det_scene"]["count"] = 0 if fault == "zero" else 2
            lock = json.loads((out / report["lock"]).read_text())
            lock["recipe"]["examples"] = examples
            (out / report["lock"]).write_text(json.dumps(lock))
        path.write_text(json.dumps(report))
    if fault == "decoder":
        path = out / "ocr.json"
        settings = json.loads(path.read_text())
        settings["decode"]["score_threshold"] = 1
        path.write_text(json.dumps(settings))
    if "." in fault:
        (out / fault).write_bytes(b"bad")
    if fault == "exit":
        runner = tmp_path / "fail"
        runner.write_text("#!/bin/sh\nexit 1\n")
    if fault == "hash":
        (out / "rec.tflite").write_bytes(b"bad")
    fake = tmp_path / "adb"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    remote = tmp_path / "remote"
    trace = tmp_path / "trace"
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        TRACE=str(trace),
        FAULT=fault,
        OPENOCR_RUNNER=str(runner),
        OPENOCR_RUNNER_LIBS=str(libs),
        SYNTHETIC=str(out),
        OPENOCR_REMOTE_DIR=str(remote),
    )
    proc = subprocess.run(["bash", str(WORK / "phone_check.sh"), "fake", str(out), "cpu", variant], env=env)
    assert remote.exists() == (fault == "cleanup")
    if fault in ("hash", "decoder", "empty", "short", "variant", "zero") or "." in fault:
        assert proc.returncode == 2 and not trace.exists()
        return
    success = fault in ("none", "float32")
    assert proc.returncode == (0 if success else 1)
    report = json.loads((out / f"check/phone_{variant}_cpu.json").read_text())
    assert report["passed"] == success
    assert report["cleanup"] == ("rc=17" if fault == "cleanup" else "rc=0")
    if success:
        assert all(row["same"] == row["total"] > 0 for row in report["images"].values())
    assert report["runner"] == ("rc=1" if fault == "exit" else "rc=0")
    assert len(report["images"]) == 5
    if fault in ("wrong", "missing"):
        assert not report["images"]["rec_0"]["passed"]
    assert not any(token.endswith(".bin") for token in trace.read_text().split())
    calls = [line for line in trace.read_text().splitlines() if " ./dit " in line]
    if success:
        assert len(calls) == 5
        for stem in ("det_scene", "det_document", "rec_0", "rec_1", "rec_2"):
            assert any(line.endswith(f" .{stem}.raw") for line in calls)
            assert f"/rgb.{stem}.raw" in trace.read_text()
    assert ".det_scene.raw" in trace.read_text()
    assert trace.read_text().splitlines()[-1] == f"shell rm -rf {remote}"


@pytest.fixture(scope="module")
def base_converter():
    revision = "f3838aae8662fe2231cc0452ae42e90457288b97"
    try:
        code = subprocess.check_output(["git", "show", f"{revision}:scripts/convert.py"], cwd=ROOT)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("base converter unavailable in this checkout")
    module = ModuleType("convert_before_openocr")
    module.__file__ = convert.__file__
    sys.modules[module.__name__] = module
    try:
        exec(compile(code, module.__file__, "exec"), module.__dict__)
        yield module
    finally:
        del sys.modules[module.__name__]


@pytest.mark.parametrize("case", ["root", "unrelated", "oserror", "timeout", "limit", "both"])
def test_dispatch_parity(base_converter, tmp_path, capsys, case):
    def dispatch(cv, root):
        files = ["config.json"] if root else []
        if case != "root":
            files.extend(route.FILES)
        info = SimpleNamespace(sha="a" * 40, last_modified=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
                               siblings=[SimpleNamespace(rfilename=n) for n in files])
        reads = []

        def read(repo, name, revision):
            reads.append((name, revision))
            if name == "config.json":
                return '{"model_type":"paddleocr_vl"}' if root else None
            if case == "oserror":
                raise OSError(name)
            if case == "timeout":
                raise httpx.ReadTimeout(name)
            if case == "limit":
                raise cv.hub_retry.HubRateLimit(name)
            if case == "unrelated":
                return "{}"
            return json.dumps(configs()[int(name.startswith("rec"))])

        argv = ["convert.py", "test/pair", "--out", str(tmp_path), "--check"]
        capsys.readouterr()
        with (
            patch.object(sys, "argv", argv),
            patch.object(cv, "_REPORT", None),
            patch.object(cv, "_T0", 0),
            patch.object(cv, "time", SimpleNamespace(time=lambda: 1, strftime=lambda fmt: "fixed")),
            patch.object(cv, "hub_text", read),
            patch.object(route, "read_config", read),
            patch("huggingface_hub.HfApi.model_info", return_value=info),
            patch.object(cv.paddleocr_vl_route, "run", return_value=0) as paddle,
            pytest.raises(SystemExit) as stopped,
        ):
            cv.main()
        return (stopped.value.code, paddle.call_count, capsys.readouterr(),
                (tmp_path / "convert_report.json").read_text(), reads)

    old = dispatch(base_converter, True)
    assert old[:2] == (0, 1) and old[-1] == [("config.json", "a" * 40)]
    assert dispatch(convert, True) == old
    if case not in ("root", "both"):
        old, new = dispatch(base_converter, False), dispatch(convert, False)
        assert new[:-1] == old[:-1]
        assert new[-1] == old[-1] + [("det/config.json", "a" * 40)]


def test_coverage():
    assert contract.coverage(None)["pages"] == contract.coverage(["multilingual"])["pages"]
    assert contract.coverage("Chinese")["pages"] == ["chinese.png"]
    assert contract.coverage(["zh", "Arabic"])["pages"] == ["chinese.png", "arabic.png"]
    with pytest.raises(ValueError, match="cover none"):
        contract.coverage(["fr"])


@pytest.mark.parametrize("case", ["check", "refusal", "failed", "pass", "foreign", "limit", "partial"])
def test_previous_outputs(tmp_path, case):
    from openocr_work import contract as worker_contract

    out = tmp_path / "out"
    (out / "check").mkdir(parents=True)
    phones = ["check/phone_mixed_gpu.json", "check/phone_float32_cpu.json"]
    foreign = ["check/phone_f32_cpu.json", "check/line.input.npz", "reader-f32.tflite", "notes"]
    for name in [*route.ARTIFACTS, *phones, *foreign]:
        (out / name).write_text("old")
    old = out / "older.lock.json"
    old.write_text(json.dumps(dict(task="other" if case == "foreign" else route.TASK)))
    other = out / "other.lock.json"
    other.write_text('{"task":"ocr-line-reader"}')
    pair = configs()
    if case in ("refusal", "foreign"):
        pair[0]["stride"] = 8
    for part, cfg in zip(("det", "rec_ctc"), pair):
        (tmp_path / part).mkdir()
        (tmp_path / part / "config.json").write_text(json.dumps(cfg))
    args = SimpleNamespace(model="test/pair", recipe="int8", no_gate=False, check=case == "check",
                           reference=None, check_script=None)
    report = dict(revision="a" * 40, decisions={}, output_dir=str(out))
    blobs = [SimpleNamespace(path=k, blob_id=v) for k, v in contract.CODE.items()]

    def tree(*args, **kwargs):
        if case == "limit":
            raise convert.hub_retry.HubRateLimit("required read")
        return blobs

    def worker(cmd, **kwargs):
        if cmd[-1].endswith("reference.json"):
            return
        work, kit = map(Path, cmd[-2:])
        (kit / "check").mkdir()
        for name in route.ARTIFACTS:
            (kit / name).write_text("new")
        if case == "partial":
            (kit / route.ARTIFACTS[-1]).unlink()
        metrics = dict(passed=case != "failed", reason="page comparison failed",
                       precision="fp32", default="scene", divisors={}, examples={})
        (work / "metrics.json").write_text(json.dumps(metrics))
        (work / "packages.json").write_text("{}")

    def run():
        return route.run(convert, args, report, SimpleNamespace(list_repo_tree=tree),
                         out, pair, {"language": ["zh"]})

    with (
        patch.object(convert, "download_source", return_value=(tmp_path, set())),
        patch.object(convert, "verify_source", return_value=[]),
        patch.object(convert, "toolchain_info", return_value={"id": "test"}),
        patch.object(convert, "converter_info", return_value={}),
        patch.object(worker_contract, "check_weights"),
        patch.object(subprocess, "run", worker),
    ):
        if case in ("refusal", "foreign"):
            with pytest.raises(SystemExit) as stopped:
                run()
            assert stopped.value.code == 2 and "stride=8" in report["refusal"]["detail"]
        elif case == "limit":
            with pytest.raises(convert.hub_retry.HubRateLimit):
                run()
        elif case == "partial":
            with pytest.raises(FileNotFoundError):
                run()
        else:
            assert run() == (1 if case == "failed" else 0)
    keep = case in ("check", "foreign")
    assert old.exists() == keep
    for name in phones:
        assert (out / name).exists() == keep
    for name in route.ARTIFACTS:
        assert (out / name).exists() == (keep or case == "pass")
        if (out / name).exists():
            assert (out / name).read_text() == ("old" if keep else "new")
    assert other.read_text() == '{"task":"ocr-line-reader"}'
    assert all((out / name).read_text() == "old" for name in foreign)
    lock = out / "pair.lock.json"
    assert lock.exists() == (case == "pass")
    if case == "pass":
        recipe = json.loads(lock.read_text())["recipe"]
        assert recipe["id"] == report["recipe"] == "float32"
        assert recipe["coverage"] == report["decisions"]["coverage"] == contract.coverage(["zh"])


def test_page_checks(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    subprocess.run(["uv", "run", "--frozen", "python", str(ROOT / "tests/openocrv2_worker.py"), str(tmp_path)],
                   cwd=WORK, env=env, check=True)


def test_precision_needs_a_canvas_within_one_point():
    truth = dict(edits=0, chars=38)
    results = {"scene": dict(truth=dict(edits=1)), "full": dict(truth=dict(edits=0))}
    assert contract.within(results, truth) == ["full"]
    results["full"]["truth"]["edits"] = 1
    assert contract.within(results, truth) == []

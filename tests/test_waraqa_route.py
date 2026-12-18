"""Header-only dispatch, an alternate reader, quality boundaries and phone transport."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert
import hub_retry
import waraqa_route as route
from waraqa_work.export import build, export, inspect
from waraqa_work.reader import Reader
from waraqa_work.read_lines import decode, run
from waraqa_work.score import normalized, summarize

CONFIG = dict(d=32, layers=2, heads=4, n_classes=4, line_height=32)
ALPHABET = ["ا", "ب", "ت"]


@pytest.fixture
def source(tmp_path):
    torch.manual_seed(42)
    path = tmp_path / "nested.safetensors"
    metadata = dict(config=json.dumps(CONFIG), alphabet=json.dumps(ALPHABET), max_width="797")
    save_file(Reader(**CONFIG).state_dict(), path, metadata)
    with path.open("rb") as f:
        return path, json.loads(f.read(int.from_bytes(f.read(8), "little")))


def test_detect(source):
    _, header = source
    headers = {"unrelated.safetensors": {}, "some/fork.safetensors": header}
    name, spec = route.detect([*headers, "ref.onnx"], headers.__getitem__)
    assert name == "some/fork.safetensors"
    assert spec["signatures"] == {"line": [1, 1, 32, 512], "long_line": [1, 1, 32, 800]}
    del header["__metadata__"]["max_width"]
    assert route.classify(header)["max_width"] == 1024
    assert route.detect(["other.safetensors"], lambda _: {}) is None
    unrelated = {"__metadata__": {"alphabet": '["a"]', "config": '{"hidden_size": 32}'}}
    assert route.detect(["asr.safetensors", "ref.onnx"], lambda _: unrelated) is None
    with pytest.raises(ValueError, match="no matching"):
        route.detect([], None, required=True)
    with pytest.raises(ValueError, match="several"):
        route.detect(["a.safetensors", "b.safetensors", "ref.onnx"], lambda _: header)


@pytest.mark.parametrize("key,value", [
    ("n_classes", 3), ("heads", 3), ("line_height", 33), ("layers", 0), ("d", None),
])
def test_bad_config(source, key, value):
    _, header = source
    header["__metadata__"]["config"] = json.dumps({**CONFIG, key: value})
    with pytest.raises(ValueError, match=key):
        route.classify(header)


@pytest.mark.parametrize("change", ["missing", "extra", "shape", "dtype", "alphabet"])
def test_bad_header(source, change):
    _, header = source
    if change == "missing":
        del header["pos.bias"]
    elif change == "extra":
        header["extra"] = {}
    elif change == "alphabet":
        header["__metadata__"]["alphabet"] = "{}"
    else:
        header["enc.layers.1.linear2.weight"][change] = [4, 5] if change == "shape" else "I8"
    with pytest.raises(ValueError, match="no matching"):
        route.detect(["m.safetensors"], lambda _: header, required=True)
    if change == "alphabet":
        assert route.detect(["m.safetensors", "r.onnx"], lambda _: header) is None
    else:
        with pytest.raises(ValueError, match="no matching"):
            route.detect(["m.safetensors", "r.onnx"], lambda _: header)


@pytest.mark.parametrize("case,code", [("fork", 0), ("other", 2), ("no_onnx", 2), ("duplicate", 2)])
def test_dispatch(tmp_path, source, case, code, capsys):
    _, header = source
    files = ["config.json", "nested/model.safetensors"]
    if case != "no_onnx":
        files.append("oracle.onnx")
    if case == "duplicate":
        files.append("top.safetensors")
    info = SimpleNamespace(sha="a" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in files])
    cli = ["convert.py", "example/fork", "--check", "--out", str(tmp_path)]
    if case == "no_onnx":
        cli.extend(["--task", route.TASK])
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", return_value="{}"), \
            patch.object(route, "read_header", return_value={} if case == "other" else header), \
            patch.object(convert, "download_source") as fetch, patch.object(convert, "_REPORT", None), \
            patch.object(sys, "argv", cli), pytest.raises(SystemExit) as stop:
        convert.main()
    fetch.assert_not_called()
    assert stop.value.code == code
    report = json.loads((tmp_path / "convert_report.json").read_text())
    if case == "fork":
        assert report["decisions"]["route"] == "waraqa_reader"
    else:
        err = capsys.readouterr().err
        assert err.count("FAIL ") == 1 and " -> next: " in err
        message = {"other": "no_model_type", "no_onnx": "ONNX", "duplicate": "several"}[case]
        assert message in err


@pytest.mark.parametrize("case,code,reads", [
    ("versions", 0, 1), ("nested", 2, 0), ("limited", 2, 2), ("typed", 0, 0),
])
def test_unrelated_dispatch(tmp_path, capsys, case, code, reads):
    files = ["config.json", "model.safetensors", "other.onnx"]
    cfg = {"versions": {"default": {"line_height": 30}}}
    if case == "typed":
        cfg["model_type"] = "bert"
    if case in ("nested", "limited"):
        files = ["config.json", "a/first.safetensors", "b/second.safetensors"]
        if case == "limited":
            files.append("other.onnx")
    info = SimpleNamespace(sha="a" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in files])
    cli = ["convert.py", "example/unrelated", "--check", "--out", str(tmp_path)]
    generic = {"stem.0.weight": {}, "pos.weight": {}, "head.weight": {}}
    headers = [hub_retry.HubRateLimit("probe"), generic] if case == "limited" else [{"encoder.weight": {}}]

    def invoke():
        with patch("huggingface_hub.HfApi.model_info", return_value=info), \
                patch.object(convert, "hub_text", return_value=json.dumps(cfg)), \
                patch.object(convert.time, "strftime", return_value="fixed"), \
                patch.object(convert, "_REPORT", None), patch.object(sys, "argv", cli), \
                pytest.raises(SystemExit) as stop:
            convert.main()
        assert stop.value.code == code
        return capsys.readouterr()

    with patch.object(route, "run", return_value=None):
        expected = invoke()
    with patch.object(route, "read_header", side_effect=headers) as read:
        assert invoke() == expected
        assert read.call_count == reads


def test_probe_limit(source, capsys):
    _, header = source
    files = ["a.safetensors", "b.safetensors", "ref.onnx"]

    def read(name):
        if name == "a.safetensors":
            raise hub_retry.HubRateLimit("probe")
        return header

    with pytest.raises(ValueError, match="cannot establish a unique reader"):
        route.detect(files, read)
    with pytest.raises(hub_retry.HubRateLimit):
        route.detect(files, read, required=True)
    assert not capsys.readouterr().err


def test_candidates():
    cfg = {"book_models": {"layout": "page.onnx"},
           "versions": {"small": {"file": "q.onnx", "precision": "int8-dynamic"}}}
    assert route.candidates(["page.onnx", "q.onnx", "extra.onnx"], cfg) == ["extra.onnx"]


def test_random_export(tmp_path, source):
    from ai_edge_litert.interpreter import Interpreter

    path, header = source
    spec = route.classify(header)
    model = build(path, spec["config"])
    shapes = spec["signatures"]
    x = torch.rand(shapes["line"])
    width = torch.tensor([301], dtype=torch.int32)
    with patch.object(model.enc, "forward", wraps=model.enc.forward) as forward:
        expected = model(x, width).detach().numpy()[0, :76]
        mask = forward.call_args.kwargs["src_key_padding_mask"]
        assert mask.is_floating_point() and (mask[:, :76] == 0).all() and (mask[:, 76:] == -10000).all()
    stats = export(model, tmp_path, shapes)
    assert set(shapes) == {"line", "long_line"}
    for kind, graph in stats["graphs"].items():
        assert graph["max_abs_constant"] == 10000
        assert graph["shared_bytes"] > graph["constant_bytes"] // 2
        file = tmp_path / f"reader-{kind}.tflite"
        engine = Interpreter(model_path=str(file), num_threads=1)
        for key, shape in shapes.items():
            pixels = x.numpy() if key == "line" else np.zeros(shape, np.float32)
            scores = run(engine, key, dict(image=pixels, width=width.numpy()), 4)
            assert scores.shape == expected.shape and np.isfinite(scores).all()
            ids, text = decode(scores, ALPHABET)
            assert len(ids) == len(text)
            if key == "line" and kind == "f32":
                np.testing.assert_allclose(expected, scores, atol=1e-4)
        raw = file.read_bytes()
        for bad in (float("-inf"), 65505.0, float("nan")):
            file.write_bytes(raw.replace(struct.pack("<f", -10000), struct.pack("<f", bad)))
            with pytest.raises(ValueError, match="outside half range"):
                inspect(file)


def test_decode_and_lines():
    ids, text = decode(np.eye(4)[[1, 1, 0, 1, 2, 0]], ALPHABET)
    assert ids == [1, 1, 2] and text == "باا"
    assert normalized("كِتَابٌ") == "كتاب"
    rows = json.loads((route.WORK / "lines.json").read_text())
    assert len(rows) >= 14
    for name, row in rows.items():
        assert hashlib.sha256((route.WORK / "lines" / name).read_bytes()).hexdigest() == row["sha256"]


def test_thresholds():
    base = dict(ids=[1] * 100, text="abcdefg", finite=True, max_abs_error=1.0)
    row = dict(text="abcdefghij", original=base, f32=base, int8=dict(base, ids=[1] * 99))
    assert summarize([row], "original")["passed"]
    assert summarize([row], "f32")["passed"]
    high = dict(base, max_abs_error=1.0001)
    assert not summarize([dict(row, f32=high)], "f32")["passed"]
    assert summarize([dict(row, int8=high)], "int8")["passed"]
    assert summarize([row], "int8")["passed"]
    assert not summarize([row, row], "int8")["passed"]
    assert not summarize([dict(row, f32=row["int8"])], "f32")["passed"]
    assert not summarize([dict(row, original=dict(base, text="abcdef"))], "original")["passed"]
    assert not summarize([dict(row, int8=dict(base, ids=[1] * 98))], "int8")["passed"]
    assert not summarize([dict(row, int8=dict(base, finite=False))], "int8")["passed"]


FAKE = r"""#!/usr/bin/env bash
set -eu
[[ $1 == -s && $2 == local && /dev/stdin -ef /dev/null ]]
shift 2
case $1 in
    push)
        [[ $# == 3 && -f $2 ]]
        cp "$2" "$3"
        # Let the runner itself reject a short input.
        if [[ $3 == */width.line01.raw && $MODE == exit ]]; then truncate -s 0 "$3"; fi ;;
    shell)
        if [[ $MODE == cleanup && $2 == "rm -rf "* ]]; then exit 1; fi
        if [[ $MODE == changed && $2 == "rm -rf "* ]]; then
            # The evidence shrinks to one line between the run and the score.
            python3 -c 'import json, sys
p = sys.argv[1]
d = json.load(open(p))
d["images"] = {"line01": d["images"]["line01"]}
json.dump(d, open(p, "w"))' "$COMPARE"
        fi
        if [[ $2 == *"./dit "* ]]; then
            [[ $2 != *.bin* && $2 == *" m.tflite . "* && $2 == *.raw ]]
            echo "$2"
        fi
        bash -c "$2" ;;
    pull)
        if [[ $2 == */line01.f32 ]]; then
            if [[ $MODE == missing ]]; then exit 0; fi
            if [[ $MODE == nan ]]; then
                truncate -s "$((SIZE-4))" "$2"
                printf '\000\000\300\177' >> "$2"
            fi
            if [[ $MODE == wrong ]]; then truncate -s 0 "$2"; truncate -s "$SIZE" "$2"; fi
        fi
        cp "$2" "$3" ;;
    *) exit 2 ;;
esac
"""


@pytest.mark.parametrize("mode", [
    "ok", "wrong", "missing", "exit", "nan", "cleanup", "partial", "signature", "short_ref",
    "wrong_classes", "no_input", "no_reference", "incomplete", "bad_width", "changed", "unlocked", "failed",
])
def test_phone(tmp_path, mode):
    # With WARAQA_TEST_OUT, exercise the unchanged native Linux runner and an
    # actual conversion. Otherwise keep the transport test self-contained.
    adb = tmp_path / "adb"
    adb.write_text(FAKE)
    adb.chmod(0o755)
    out = tmp_path / "out"
    check = out / "check"
    check.mkdir(parents=True)
    if "WARAQA_TEST_OUT" in os.environ:
        original = Path(os.environ["WARAQA_TEST_OUT"])
        for name in ("convert_report.json", "alphabet.json", "reader-f32.tflite", "check/compare.json"):
            shutil.copyfile(original / name, out / name)
        for file in (original / "check").glob("*.np[yz]"):
            shutil.copyfile(file, check / file.name)
        runner, libs = os.environ["WARAQA_RUNNER"], os.environ["WARAQA_RUNNER_LIBS"]
    else:
        runner, libs = tmp_path / "runner", tmp_path
        runner.write_text('#!/bin/sh\n[ -s "width$7" ] || exit 1\nhead -c 16 "image$7" > "$5"\n')
        (libs / "libLiteRt.so").touch()
        (out / "reader-f32.tflite").touch()
        (out / "alphabet.json").write_text('["a"]')
        stems = [Path(n).stem for n in json.loads((route.WORK / "lines.json").read_text())]
        signatures = dict.fromkeys(stems, "line")
        images = {s: dict(signature="line", width=8, f32=dict(ids=[1])) for s in stems}
        (out / "convert_report.json").write_text(json.dumps(dict(status="converted_pass", decisions=dict(signatures=signatures))))
        (check / "compare.json").write_text(json.dumps(dict(images=images, signatures=signatures)))
        scores = np.array([[0, 1], [0, 1]], np.float32)
        for stem in stems:
            np.save(check / f"{stem}.reference.npy", scores)
            np.savez(check / f"{stem}.input.npz", image=np.resize(scores, (1, 1, 8, 8)), width=np.array([8], np.int32))
    with np.load(check / "line01.input.npz") as inputs:
        classes = 1 + len(json.loads((out / "alphabet.json").read_text()))
        size = inputs["image"].shape[-1] // 4 * classes * 4
    ref = check / "line01.reference.npy"
    if mode == "partial":
        report = json.loads((out / "convert_report.json").read_text())
        report["decisions"]["signatures"] = {"line01": "line"}
        (out / "convert_report.json").write_text(json.dumps(report))
    if mode in ("signature", "incomplete"):
        data = json.loads((check / "compare.json").read_text())
        if mode == "signature":
            data["images"]["line01"]["signature"] = "long_line"
        else:
            del data["images"]["line02"]
        (check / "compare.json").write_text(json.dumps(data))
    if mode == "short_ref":
        np.save(ref, np.load(ref)[:1])
    if mode == "wrong_classes":
        np.save(ref, np.load(ref)[:, :1])
    if mode == "no_input":
        (check / "line01.input.npz").unlink()
    if mode == "no_reference":
        ref.unlink()
    if mode == "bad_width":
        with np.load(check / "line01.input.npz") as inputs:
            image = inputs["image"]
        np.savez(check / "line01.input.npz", image=image, width=np.array([0], np.int32))
    if mode != "unlocked":
        listed = {n: dict(sha256=hashlib.sha256((out / n).read_bytes()).hexdigest())
                  for n in ("reader-f32.tflite", "check/compare.json")}
        (out / "reader.lock.json").write_text(json.dumps(dict(task=route.TASK, artifacts=listed)))
    if mode == "failed":
        report = json.loads((out / "convert_report.json").read_text())
        report["status"] = "converted_check_failed"
        (out / "convert_report.json").write_text(json.dumps(report))
    remote = tmp_path / "remote"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", MODE=mode, SIZE=str(size), COMPARE=str(check / "compare.json"),
               WARAQA_RUNNER=str(runner), WARAQA_RUNNER_LIBS=str(libs), WARAQA_REMOTE_DIR=str(remote))
    result = subprocess.run(["bash", route.WORK / "phone_check.sh", "local", out, "cpu", "f32"], env=env)
    assert result.returncode == int(mode != "ok")
    log = check / "phone-logs/f32_cpu/run.txt"
    if mode in ("partial", "signature", "incomplete", "short_ref", "wrong_classes",
                "no_input", "no_reference", "bad_width", "unlocked", "failed"):
        assert not remote.exists() and not log.exists()
        return
    assert remote.exists() == (mode == "cleanup") and log.is_file()
    report = json.loads((check / "phone_f32_cpu.json").read_text())
    assert report["passed"] == (mode == "ok")
    assert report["model_sha256"] == hashlib.sha256((out / "reader-f32.tflite").read_bytes()).hexdigest()
    assert report["cleanup"] == ("rc=1" if mode == "cleanup" else "rc=0")
    assert report["runner"] == ("rc=1" if mode == "exit" else "rc=0")
    row = report["images"]["line01"]
    if mode == "changed":
        assert row["passed"] and len(report["images"]) == 1
    if mode == "exit" and "WARAQA_TEST_OUT" in os.environ:
        assert "Missing or wrong-sized input width" in (check / "phone-logs/f32_cpu/run.txt").read_text()
    if mode == "wrong":
        assert not row["ids_equal"] and row["edits"] > 0
    if mode == "missing":
        assert row["error"] == "missing output"
    if mode == "nan":
        assert row["error"] == "non-finite scores"


def test_onnx_selection(tmp_path):
    # Build tiny ONNX candidates in the same locked environment as the selector.
    program = r"""
import json
from pathlib import Path
import sys
import onnx
from onnx import helper as h, TensorProto as T
from reference import select

root = Path(sys.argv[1])
alphabet = ["a"]
spec = {"line_height": 32, "signatures": {"long_line": [1, 1, 32, 8]},
        "sources": {"checkpoint": "weights/c.safetensors"}, "version": "v2", "max_width": 1024}


def write(name, typ, height=32, **metadata):
    image = h.make_tensor_value_info("image", T.FLOAT, [1, 1, height, "width"])
    widths = h.make_tensor_value_info("widths", T.INT64, [1])
    scores = h.make_tensor_value_info("logprobs", T.FLOAT, [1, 2, 2])
    valid = h.make_tensor_value_info("lengths", T.INT64, [1])
    w = h.make_tensor("w", typ, [1, 2, 2], [1, 0, 0, 1])
    n = h.make_tensor("n", T.INT64, [1], [2])
    graph = h.make_graph([h.make_node("Cast", ["w"], ["logprobs"], to=T.FLOAT),
                          h.make_node("Identity", ["n"], ["lengths"])],
                         "reader", [image, widths], [scores, valid], [w, n])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
    h.set_model_props(model, {"alphabet": json.dumps(alphabet), "line_height": "32", **metadata})
    onnx.save(model, root / name)


write("a.onnx", T.INT8)
write("b.onnx", T.FLOAT, 48)
write("c.onnx", T.FLOAT16)
write("z.onnx", T.FLOAT)
names = ["a.onnx", "b.onnx", "c.onnx", "z.onnx"]
assert "no usable" in select(root, names[:2], spec, alphabet)["error"]
assert select(root, names[:3], spec, alphabet)["onnx"] == "c.onnx"
assert select(root, names, spec, alphabet)["onnx"] == "z.onnx"
assert "error" in select(root, names, spec, ["b"])
write("old.onnx", T.FLOAT, version="v1")
write("wide.onnx", T.FLOAT, max_width="2048")
assert select(root, ["wide.onnx", "old.onnx", "c.onnx"], spec, alphabet)["onnx"] == "c.onnx"
assert select(root, ["wide.onnx"], dict(spec, max_width_defaulted=True), alphabet)["onnx"] == "wide.onnx"
write("v2.onnx", T.FLOAT, version="v2", max_width="1024")
tied = ["v2.onnx", "z.onnx"]
error = select(root, tied, spec, alphabet)["error"]
assert all(n in error for n in tied)
write("c.onnx", T.FLOAT)
assert select(root, [*tied, "c.onnx"], spec, alphabet)["onnx"] == "c.onnx"
(root / "nested").mkdir()
write("nested/c.onnx", T.FLOAT)
error = select(root, [*tied, "c.onnx", "nested/c.onnx"], spec, alphabet)["error"]
assert "c.onnx, nested/c.onnx" in error
"""
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    subprocess.run(["uv", "run", "--frozen", "python", "-c", program, str(tmp_path)],
                   cwd=route.WORK, env=env, check=True)


def test_exchanged_classes_and_unused_signature(tmp_path):
    program = r"""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import reference

root = Path(sys.argv[1])
(root / "lines").symlink_to(reference.WORK / "lines")
item = json.loads((reference.WORK / "lines.json").read_text())["line01.png"]
item["text"] = "a"
(root / "lines.json").write_text(json.dumps({"line01.png": item}))
spec = dict(line_height=96, max_width=1024, sources=dict(onnx="ref.onnx"),
            signatures=dict(line=[1, 1, 96, 1536], long_line=[1, 1, 96, 1024]))


def scores(image):
    return np.tile(np.array([-5, 0, -4, -16], np.float32), (1, image.shape[-1] // 4, 1))


def oracle(names, inputs):
    return scores(inputs["image"]), (inputs["widths"] + 3) // 4


def runner(key):
    def predict(image, width):
        values = scores(image)
        if key == "long_line":
            values[:, :, [2, 3]] = values[:, :, [3, 2]]
        return {"output": values}
    return predict


with patch.object(reference, "WORK", root), patch.object(reference, "session") as session, \
        patch.object(reference, "Interpreter") as engine:
    session.return_value.run.side_effect = oracle
    engine.return_value.get_signature_runner.side_effect = runner
    report = reference.compare(root, root, spec, ["a", "X", "Z"])
    assert report["signatures"] == {"line01": "line"} and set(report["images"]) == {"line01"}
    assert report["extra"]["long_line"]["stem"] == "line01"
    assert len(list((root / "check").iterdir())) == 2
    for kind in ("f32", "int8"):
        result = report["results"][kind]
        assert result["edits"] == 0 and result["max_abs_error"] == 12
        assert result["fixtures"]["passed"] and result["passed"] == (kind == "int8")
    assert not report["passed"]
    (root / "other").mkdir()
    failed = reference.compare(root, root / "other", spec, ["b", "X", "Z"])
    assert "the original does not read the check lines" in failed["reason"]
    assert "cannot write 1 " in failed["reason"]
"""
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    subprocess.run(["uv", "run", "--frozen", "python", "-c", program, str(tmp_path)],
                   cwd=route.WORK, env=env, check=True)


@pytest.mark.parametrize("owner", ["reader", "other"])
def test_failed_conversion_retires_own_outputs(tmp_path, source, owner):
    _, header = source
    out = tmp_path / "out"
    readers = ["reader-f32.tflite", "reader-int8.tflite", "reader.json"]
    phones = ["check/phone_f32_cpu.json", "check/phone_int8_gpu.json"]
    foreign = ["LICENSE", "check/phone_cpu_vision-cpu.json", "model.tflite"]
    (out / "check").mkdir(parents=True)
    for name in readers + phones + foreign:
        (out / name).touch()
    lock = dict(task=route.TASK if owner == "reader" else "document", source=dict(repo="example/fork"))
    (out / "fork.lock.json").write_text(json.dumps(lock))
    (out / "page.lock.json").write_text(json.dumps(dict(task="document")))
    before = {p for p in out.rglob("*")}
    # A request that this route never sees leaves its files alone.
    convert.retire_report_identities(dict(output_dir=str(out), model="example/fork", recipe="int8"))
    assert {p for p in out.rglob("*")} == before
    args = SimpleNamespace(model="example/fork", task=None, revision=None, recipe="int8", check=False,
                           gate_script=None, source_check=False, reference=None, smoke=False)
    report = dict(revision="a" * 40, decisions={}, output_dir=str(out))
    with patch.object(route, "read_header", return_value=header), \
            patch.object(convert, "download_source", side_effect=OSError("fetch failed")), \
            pytest.raises(OSError, match="fetch failed"):
        route.run(convert, args, report, None, out, ["model.safetensors", "reader.onnx"], {})
    left = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()} - {"convert_report.json"}
    keep = {*foreign, "page.lock.json"} | ({"fork.lock.json", *readers, *phones} if owner == "other" else set())
    assert left == keep


def test_publish_drops_an_older_int8_reader(tmp_path):
    kit, out = tmp_path / "kit", tmp_path / "out"
    (kit / "check").mkdir(parents=True)
    out.mkdir()
    for path in (kit / "reader-f32.tflite", kit / "check/compare.json"):
        path.write_text("new")
    for name in ("reader-f32.tflite", "reader-int8.tflite", "notes.txt"):
        (out / name).write_text("old")
    artifacts = route.publish(convert, kit, out)
    assert set(artifacts) == {"reader-f32.tflite", "check/compare.json"}
    assert {p.name: p.read_text() for p in out.rglob("*") if p.is_file()} == {
        "reader-f32.tflite": "new", "compare.json": "new", "notes.txt": "old"}

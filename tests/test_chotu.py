"""Synthetic Chotu headers and streaming checks. No checkpoint or ASR downloads."""

import datetime
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as Record
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import chotu_route as route
import convert
from chotu_tts_work.stream import chunks, encode

CARD = "---\nlicense: apache-2.0\n---\nReleased under **Apache 2.0**"
FILES = {"config.json", "README.md", "vocab.json", "voices/af_one.bin", "voices/am_two.bin",
         "voices/index.json", "source.onnx", "weights.pt", "example.py", "other_int8.onnx"}


def config():
    return dict(model="Chotu-TTS-v9", sample_rate=24000, voices=["af_one", "am_two"],
                predictor_config=dict(voice_dim=6, bos_id=0, eos_id=0), chunk_size_default=3,
                lookahead_halo_phonemes=2)


def test_schedule():
    cfg = config()
    assert route.sources(cfg, FILES) == ("source.onnx", sorted(FILES - {
        "source.onnx", "weights.pt", "example.py", "other_int8.onnx", "voices/index.json"}), cfg["voices"], 6)
    ids = encode("abbbb", {"a": 3, "b": 2}, cfg)
    assert ids == [0, 3, 2, 2, 2, 2, 0]
    assert [(a.size, b.item()) for a, b in chunks(ids, cfg)] == [(5, 3), (4, 3), (1, 1)]
    cfg.update(cfg.pop("predictor_config"))
    assert route.sources(cfg, FILES)[0] == "source.onnx"
    assert encode("abbbb", {"a": 3, "b": 2}, cfg) == ids
    cfg = dict(model_type="chotu-tts-v4", voices=cfg["voices"], voice_dim=6, sample_rate=24000,
               streaming=dict(first_chunk_commit=1, first_chunk_halo=1, steady_commit=3, steady_halo=2))
    assert route.sources(cfg, FILES)[0] == "source.onnx"
    assert encode("a", {"a": 3}, cfg) == [3]
    assert [(a.size, b.item()) for a, b in chunks(ids, cfg)] == [(2, 1), (5, 3), (3, 3)]


@pytest.mark.parametrize("change,missing,reason", [
    (dict(model="another"), "", "Chotu"), (dict(sample_rate=16000), "", "24000"),
    (dict(voices=[]), "", "voices"), (dict(auto_map={"model": "code"}), "", "remote"),
    (dict(chunk_size_default=0), "", "commit"), (dict(predictor_config={}), "", "voice_dim"),
    ({}, "source.onnx", "int8-only"), ({}, "voices/am_two.bin", "missing"),
    ({}, "vocab.json", "missing"),
])
def test_sources(change, missing, reason):
    with pytest.raises(ValueError, match=reason):
        route.sources(config() | change, FILES - {missing})


@pytest.mark.parametrize("flags,status", [
    ([], 2), (["--revision", "tag"], 0),
    (["--task", "tts", "--revision", "tag", "--recipe", "int8"], 0),
    (["--revision", "tag", "--recipe", "fp16"], 2), (["--revision", "tag", "--int4"], 2),
])
def test_dispatch(tmp_path, flags, status):
    info = Record(sha="a" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                  siblings=[Record(rfilename=n) for n in FILES])
    cli = ["convert.py", "unrelated/project", "--out", str(tmp_path), "--check", *flags]
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", side_effect=[json.dumps(config()), CARD]), \
            patch.object(convert, "download_source") as download, patch.object(convert, "_REPORT", None), \
            patch.object(sys, "argv", cli), pytest.raises(SystemExit) as stop:
        convert.main()
    download.assert_not_called()
    assert stop.value.code == status
    if not status:
        report = json.loads((tmp_path / "convert_report.json").read_text())
        assert report["decisions"]["route"] == "chotu_streaming"
        assert report["recipe"] == ("int8" if "int8" in flags else "float32")


def test_license():
    assert route.apache(CARD) and route.apache(CARD.replace("Released under", "- **License:**"))
    assert not route.apache(CARD.split("---")[-1])
    assert not route.apache(CARD.replace("Apache 2.0", "MIT"))
    assert not route.apache(CARD.replace("apache-2.0", "mit"))


def rows():
    return [dict(words=10, reference_errors=2, litert_errors=2 + i % 2,
                 reference_lengths=[100], litert_lengths=[100], ids=[1] * (201 if i else 6),
                 finite=True, runtime_peak=65504, constant_peak=10000, signal=1000, noise=1)
            for i in range(10)]


def test_thresholds():
    assert route.verdict(rows(), "int8") is None
    assert "SNR" in route.verdict(rows(), "float32")
    assert route.verdict([r | {"noise": .01} for r in rows()], "float32") is None


@pytest.mark.parametrize("key,value,reason", [
    ("litert_lengths", [40, 60], "lengths"), ("constant_peak", 65505, "range"),
    ("runtime_peak", float("nan"), "range"), ("finite", False, "finite"),
    ("reference_errors", 3, "inconclusive"), ("litert_errors", 3, "5%"),
    ("noise", 1.01, "SNR"), ("ids", [0] * 8, "short"),
])
def test_gate(key, value, reason):
    data = rows()
    data[0][key] = value
    assert reason in route.verdict(data, "int8")


@pytest.mark.parametrize("args", [[], ["x"], ["x", ".", "gpu", "int8"], ["x", ".", "cpu", "fp16"],
                                  ["", ".", "cpu"], ["x", ".", "cpu", "int8", "extra"]])
def test_phone_usage(args):
    result = subprocess.run(["bash", route.WORK / "phone_check.sh", *args], capture_output=True, text=True)
    assert result.returncode == 2 and "Usage" in result.stderr


def node(op, output, *inputs):
    return Record(op_type=op, input=inputs, output=[output], domain="")


def layout():
    cfg = config()
    cfg["predictor_config"].update(enc_dim=8, dec_dim=16)
    states = [("enc_kv", 1, [2, 2, 1, 2, 12, 4]), ("dec_kv", 1, [2, 2, 1, 2, 16, 8]),
              ("enc_pos", 7, [1]), ("dec_pos", 7, [1]), ("stem_buf", 1, [1, 7, 3]),
              ("conv_buf", 1, [1, 4, 8]), ("phase_state", 1, [1]), ("ola_tail", 1, [1, 4]),
              ("noise_pos", 7, [1])]
    inputs = [("phoneme_chunk", 7, [1, None]), ("voice_vec", 1, [1, 6]), ("commit_len", 7, [1]), *states]
    outputs = [("audio_chunk", 1, [1, None]), *(("new_" + k, t, s) for k, t, s in states)]
    nodes = [node(k, k.lower()) for k in ("Softmax", "Round", "CumSum", "Conv", "MatMul")]
    return cfg, inputs, outputs, nodes


def test_graph():
    from chotu_tts_work.patterns import classify
    classify(*layout())


@pytest.mark.parametrize("part,index,change,why", [
    (1, 1, ("voice_vec", 1, [1, 224]), "voice_vec"),
    (1, 0, ("phoneme_chunk", 7, [1, 16]), "phoneme_chunk"),
    (1, 3, ("enc_kv", 1, [2, 2, 1, 2, 12, 5]), "enc_kv"),
    (2, 2, ("other", 1, [1]), "dec_kv"),
    (2, 0, ("audio_chunk", 7, [1, None]), "audio_chunk"),
    (3, 0, node("Mystery", "q"), "Mystery"), (3, 1, node("Add", "q"), "Round"),
])
def test_graph_refusal(part, index, change, why):
    from chotu_tts_work.patterns import classify
    data = layout()
    data[part][index] = change
    with pytest.raises(ValueError, match=why):
        classify(*data)


def test_erf():
    from chotu_tts_work.patterns import Patterns
    nodes = [node("Div", "d", "x", "s"), node("Erf", "e", "d"), node("Add", "a", "one", "e"),
             node("Mul", "m", "x", "a"), node("Mul", "g", "m", "half")]
    weights = dict(s=np.float32(np.sqrt(2)), one=np.float32(1), half=np.float32(.5))
    assert Patterns(nodes, weights, []).gelus() == ({"g": "x"}, {"e", "a", "m"})
    with pytest.raises(ValueError, match="Erf"):
        Patterns(nodes, weights, ["a"]).gelus()
    with pytest.raises(ValueError, match="Erf"):
        Patterns(nodes, weights | {"half": np.float32(.51)}, []).gelus()


def test_mask():
    from chotu_tts_work.patterns import Patterns
    nodes = [node("Where", "w", "cond", "fill", "z"), node("Add", "a", "w", "x"), node("Softmax", "y", "a")]
    w = {"fill": np.float32(-20000)}
    assert Patterns(nodes, w, ["y"]).masks() == {"fill"}
    assert not Patterns(nodes, w, ["w"]).masks()
    assert not Patterns(nodes + [node("Mul", "z2", "w", "v")], w, []).masks()
    assert not Patterns(nodes, {"fill": np.float32(-np.inf)}, []).masks()


def test_vocoder():
    from chotu_tts_work.patterns import Patterns
    nodes = [node("MatMul", "p", "input", "matrix"), node("Round", "duration", "p"),
             node("MatMul", "v", "encoded", "other"), node("Add", "y", "v", "voc.x.bias")]
    weights = dict(matrix=np.zeros((32, 32)), other=np.zeros((32, 32)))
    assert Patterns(nodes, weights, []).vocoder() == {"v"}
    assert not Patterns(nodes + [node("Round", "dur", "y")], weights, []).vocoder()


def test_shapes():
    from chotu_tts_work.patterns import axes_for, convolution, reshape
    assert reshape([None, 36], [0, 4, 9]) == [-1, 4, 9]
    with pytest.raises(ValueError, match="Reshape"):
        reshape([None, 36], [0, 4, 8])
    assert convolution(dict(group=5), (5, 1, 7), (5,), 5) == (True, 1)
    assert convolution({}, (7, 5, 3), (7,), 5) == (False, 1)
    assert axes_for("Unsqueeze", [1, 0], 2) == [0, 1]
    assert axes_for("Slice", [-1, 1], 3) == [2, 1]
    with pytest.raises(ValueError, match="repeated"):
        axes_for("Unsqueeze", [0, -4], 2)
    with pytest.raises(ValueError, match="Conv"):
        convolution(dict(group=4), (5, 1, 7), (5,), 5)


def test_fake_adb(tmp_path):
    import os
    out = tmp_path / "out"
    check = out / "check"
    check.mkdir(parents=True)
    (out / "stream.tflite").write_bytes(b"test")
    report = dict(status="converted_pass", recipe="float32",
                  decisions=dict(task="chotu-tts", route="chotu_streaming", voice_dim=3))
    (out / "convert_report.json").write_text(json.dumps(report))
    for case in ("short", "long"):
        ref = np.array([.1, .4, -.3], np.float32)
        np.save(check / f"{case}.reference.npy", ref)
        np.savez(check / f"{case}.input.npz", ids=[2, 4], commits=[1, 1], widths=[2, 1],
                 lengths=[2, 1], voice=ref[None])
    (tmp_path / "libLiteRt.so").touch()
    runner = tmp_path / "stream"
    runner.write_text('#!/bin/sh\ncp "$2.voice" "$2.f32"\necho "2 1" >"$2.lengths"\n')
    adb = tmp_path / "adb"
    adb.write_text("""#!/bin/bash
set -eu
[[ $1 == -s && $2 == fake ]]
case $3 in
    shell) bash -e -c "${4//\\/data\\/local\\/tmp/$DEVICE_TMP}";;
    push|pull) cp -r "${4/#\\/data\\/local\\/tmp/$DEVICE_TMP}" "${5/#\\/data\\/local\\/tmp/$DEVICE_TMP}";;
    *) exit 9;;
esac
""")
    adb.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CHOTU_RUNNER=str(runner),
               CHOTU_RUNNER_LIBS=str(tmp_path), DEVICE_TMP=str(tmp_path),
               CHOTU_REMOTE_DIR="/data/local/tmp/device")
    cmd = ["bash", route.WORK / "phone_check.sh", "fake", str(out), "cpu", "float32"]
    for remote in ("/data/local/tmp", "/data/local/tmp/..", "/data/local/tmp/a/b", "/sdcard/device", str(tmp_path)):
        assert subprocess.run(cmd, env=dict(env, CHOTU_REMOTE_DIR=remote)).returncode == 2
    for rc in (0, 1):
        assert subprocess.run(cmd, env=env).returncode == rc
        result = json.loads((check / "phone_float32_cpu.json").read_text())
        assert result["passed"] == (rc == 0)
        assert set(result["images"]) == {"short", "long"}
        assert not (tmp_path / "device").exists()
        runner.write_text('#!/bin/sh\nexit 9\n')


def test_int8_only_refusal_before_config(tmp_path):
    info = Record(sha="a" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                  siblings=[Record(rfilename=n) for n in ("chotu_tts_next_int8.onnx", "config.json")])
    cli = ["convert.py", "other/release", "--out", str(tmp_path), "--revision", info.sha]
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text") as read, patch.object(convert, "download_source") as download, \
            patch.object(convert, "_REPORT", None), patch.object(sys, "argv", cli), pytest.raises(SystemExit) as stop:
        convert.main()
    read.assert_not_called()
    download.assert_not_called()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert stop.value.code == 2 and "int8-only" in report["refusal"]["detail"]


@pytest.mark.parametrize("fault", ["lengths", "snr", "nonfinite", "runner", None])
def test_native_score(tmp_path, fault):
    check = tmp_path / "check"
    fx = tmp_path / "fx"
    check.mkdir()
    fx.mkdir()
    for case in ("short", "long"):
        np.savez(check / f"{case}.input.npz", lengths=[2, 1])
        ref = np.full(3, .01 if case == "short" else 1., np.float32)
        np.save(check / f"{case}.reference.npy", ref)
        # The short recording alone is below the threshold. Only the pooled SNR decides.
        got = ref + (.001 if case == "short" else 0)
        if fault == "snr":
            got *= .5
        if fault == "nonfinite":
            got[1] = np.nan
        got.tofile(fx / f"{case}.f32")
        (fx / f"{case}.lengths").write_text("1 2" if fault == "lengths" else "2 1")
    proc = subprocess.run([sys.executable, route.WORK / "phone.py", "score", tmp_path, tmp_path,
                           "float32", "cpu", "rc=1" if fault == "runner" else "rc=0"])
    result = json.loads((check / "phone_float32_cpu.json").read_text())
    assert proc.returncode == int(bool(fault))
    assert result["passed"] == (fault is None)


def test_cache_identifies_anonymous_vocoder_convolution():
    from chotu_tts_work.patterns import Patterns
    nodes = [node("Concat", "joined", "stem_buf", "features"),
             node("Conv", "projection", "joined", "a", "b"),
             node("Conv", "predictor", "voice_vec", "c", "d")]
    filters = {key: np.zeros((32, 16, 5)) for key in ("a", "c")}
    assert Patterns(nodes, filters, []).vocoder() == {"projection"}
    assert not Patterns(nodes + [node("Round", "duration", "projection")], filters, []).vocoder()


@pytest.fixture
def voice_files(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    path = tmp_path / "cached"
    data = np.arange(224, dtype="<f4")
    data.tofile(path)
    row = dict(name="am_two", repo="other/project", revision="a" * 40, path="voices/am_two.bin",
               size=896, sha256=convert.sha256_file(path))
    (root / "voices.json").write_text(json.dumps([row]))
    return root, row, path, data


def test_named_voice(voice_files):
    from chotu_tts_work.stream import load_voice
    root, row, path, data = voice_files
    with patch("huggingface_hub.hf_hub_download", return_value=str(path)) as download:
        result = load_voice(root, {"voice_dim": 224}, "am_two", None)
        download.assert_called_once_with(repo_id=row["repo"], revision=row["revision"],
                                         filename=row["path"], token=False)
    np.testing.assert_array_equal(result, data)
    assert list(root.iterdir()) == [root / "voices.json"]


@pytest.mark.parametrize("fault,reason", [
    ("hash", "SHA-256"), ("size", "224 float32"), ("metadata", "224 float32"),
    ("offline", "--voice am_two.*--voice-file PATH"),
])
def test_cached_voice_errors(voice_files, fault, reason):
    from chotu_tts_work.stream import load_voice
    root, row, path, data = voice_files
    if fault == "metadata":
        (root / "voices.json").write_text(json.dumps([row | {"size": 900}]))
    if fault == "size":
        path.write_bytes(data.tobytes() + b"x")
    if fault == "hash":
        data[::-1].tofile(path)
    with patch("huggingface_hub.hf_hub_download", return_value=str(path),
               side_effect=FileNotFoundError if fault == "offline" else None), pytest.raises(ValueError, match=reason):
        load_voice(root, {"voice_dim": 224}, "am_two", None)


def test_no_cache_in_output(voice_files):
    from chotu_tts_work.stream import load_voice
    root, _, _, _ = voice_files
    with patch("huggingface_hub.constants.HF_HUB_CACHE", str(root / "hub")), \
            patch("huggingface_hub.hf_hub_download") as download, pytest.raises(ValueError, match="outside"):
        load_voice(root, {"voice_dim": 224}, "am_two", None)
    download.assert_not_called()


def test_local_voice_without_manifest_or_hub(voice_files):
    from chotu_tts_work.stream import load_voice
    root, _, path, data = voice_files
    (root / "voices.json").unlink()
    cfg = {"predictor_config": {"voice_dim": 224}}
    with patch("huggingface_hub.hf_hub_download") as download:
        np.testing.assert_array_equal(load_voice(root, cfg, None, path), data)
        for size in (895, 897, 900):
            path.write_bytes(bytes(size))
            with pytest.raises(ValueError, match="224 float32"):
                load_voice(root, cfg, None, path)
        data[0] = np.nan
        data.tofile(path)
        with pytest.raises(ValueError, match="nonfinite"):
            load_voice(root, cfg, None, path)
    download.assert_not_called()


def test_exclusive_voice_flags(voice_files):
    from chotu_tts_work import stream
    root, _, path, _ = voice_files
    (root / "config.json").write_text(json.dumps(config()))
    (root / "vocab.json").write_text("{}")
    with patch.object(stream, "__file__", str(root / "stream.py")), \
            patch.object(sys, "argv", ["stream.py", "--ids", "0", "--voice", "am_two",
                                      "--voice-file", str(path), "--out", "x"]), pytest.raises(SystemExit) as stop:
        stream.main()
    assert stop.value.code == 2


@pytest.mark.parametrize("kind", ["bin", "raw", "graph", "npy", "npz", "json", "fixture"])
def test_output_guard(voice_files, kind):
    root, _, _, data = voice_files
    sub = root / "check"
    sub.mkdir()
    np.savez(sub / "short.input.npz", voice=data[None], ids=[1, 2, 3])
    np.save(sub / "short.reference.npy", data[::-1])
    route.check_output(root, [data])
    if kind == "bin":
        (sub / "renamed.bin").write_bytes(b"unexpected")
    if kind == "raw":
        data.tofile(root / "other")
    if kind == "graph":
        (root / "stream.tflite").write_bytes(b"header" + data.tobytes() + b"tail")
    if kind == "npy":
        np.save(sub / "extra.npy", data.astype(">f8").reshape(2, -1))
    if kind == "npz":
        np.savez_compressed(root / "extra.npz", x=data[None])
    if kind == "json":
        (root / "config.json").write_text(json.dumps({"nested": [data.tolist()]}))
    if kind == "fixture":
        np.savez(sub / "long.input.npz", voice=data, extra=data)
    with pytest.raises(ValueError, match="voice"):
        route.check_output(root, [data])


def test_publish_and_lock(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "voices").mkdir(parents=True)
    (source / "config.json").write_text(json.dumps(config()))
    (source / "README.md").write_text(CARD)
    (source / "vocab.json").write_text("{}")
    (source / "source.onnx").write_bytes(b"model")
    for i, name in enumerate(config()["voices"]):
        (np.arange(6, dtype="<f4") + i).tofile(source / f"voices/{name}.bin")
    out = tmp_path / "out"
    out.mkdir()
    report = dict(revision="a" * 40, output_dir=str(out), decisions={}, download={})
    args = Record(model="example/release", revision="tag", recipe_given=False, voice=None,
                  gate_script=None, source_check=None, reference=None, smoke=False, check=False, no_gate=False)

    def verify(report, api, repo, sha, snap, names, cached):
        if repo != args.model:
            return []
        return [dict(path=n, size=(source / n).stat().st_size,
                     sha256=convert.sha256_file(source / n)) for n in names]

    def execute(cmd, **kwargs):
        script = Path(cmd[6]).name
        if script == "export.py":
            kit = Path(cmd[8])
            assert not (kit / "voices").exists()
            (kit / "stream.tflite").write_bytes(b"graph")
            (kit / "graph.json").write_text("{}")
        elif script == "gate.py":
            assert Path(cmd[10]) == source
            assert not (out / "voices").exists()
            np.savez(out / "check/long.input.npz", voice=np.arange(6, dtype="<f4"))
        else:
            assert script == "score.py"
            scores = [r | {"noise": .001} for r in rows()]
            (Path(cmd[8]) / "scores.json").write_text(json.dumps(scores))
        return Record(returncode=0)

    monkeypatch.setattr(convert, "hub_text", lambda *args: CARD)
    monkeypatch.setattr(convert, "download_source", lambda *a, **kw: (source, set()))
    monkeypatch.setattr(convert, "verify_source", verify)
    monkeypatch.setattr(convert, "toolchain_info", dict)
    monkeypatch.setattr(convert, "converter_info", dict)
    monkeypatch.setattr(route.subprocess, "run", execute)
    stale = out / "stale.npy"
    np.save(stale, np.arange(6, dtype="<f4"))
    with pytest.raises(SystemExit) as stop:
        route.run(convert, args, report.copy(), None, out, FILES, config())
    assert stop.value.code == 2
    assert not (out / "stream.tflite").exists()
    assert "checkpoint voice" in json.loads((out / "convert_report.json").read_text())["refusal"]["detail"]
    stale.unlink()
    assert route.run(convert, args, report, None, out, FILES, config()) == 0
    lock = json.loads((out / "release.lock.json").read_text())
    publish = json.loads((out / "convert_report.json").read_text())["publish"]
    assert publish == ["LICENSE", "config.json", "stream.py", "stream.tflite", "vocab.json", "voices.json"]
    assert sorted(lock["artifacts"]) == publish
    assert not any(r["path"].startswith("voices/") for r in lock["source"]["files"])
    assert not list(out.rglob("*.bin"))
    assert lock["artifacts"]["voices.json"]["sha256"] == convert.sha256_file(out / "voices.json")
    assert json.loads((out / "voices.json").read_text()) == [
        dict(name=v, repo=args.model, revision=report["revision"], path=f"voices/{v}.bin", size=24,
             sha256=convert.sha256_file(source / f"voices/{v}.bin")) for v in config()["voices"]]


def test_release_credits_and_publication_docs():
    docs = (ROOT / "docs/chotu-tts.md").read_text()
    assert "v0.2" in docs and "hexgrad/Kokoro-82M" in docs and "(Apache-2.0)" in docs
    assert "v0.3 declares no base" in docs
    assert "excluded from the published bundle" in docs
    assert all(f"`{name}`" in docs for name in route.PUBLISH)
    assert "--voice-file" in docs and "--voice NAME" in docs and "`publish`" in docs

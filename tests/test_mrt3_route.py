import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import mrt3_route
from mrt3_work.limits import accepted, style_accepted
from mrt3_work.host import codec_audio, encoder_steps, text_inputs


def test_only_exact_repo_selects_automatically():
    assert mrt3_route.selected(mrt3_route.MODEL, None)
    assert not mrt3_route.selected("someone/magenta-realtime-3", None)
    assert not mrt3_route.selected(mrt3_route.MODEL, "text")
    assert not mrt3_route.selected("someone/copy", mrt3_route.TASK)


def test_refuses_before_download_with_pinned_command(tmp_path):
    repo, revision = mrt3_route.MODEL, "main"
    args = [
        sys.executable,
        ROOT / "scripts/convert.py",
        repo,
        "--task",
        mrt3_route.TASK,
        "--revision",
        revision,
        "--out",
        tmp_path,
        "--check",
    ]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    refusal = json.loads((tmp_path / "convert_report.json").read_text())["refusal"]
    assert (
        refusal["action"]
        == f"uv run python scripts/convert.py {mrt3_route.MODEL} --revision {mrt3_route.REVISION}"
    )


@pytest.mark.parametrize("precision,fraction,snr", [("float32", 0.999, 40.0), ("int8", 0.95, 20.0)])
def test_codec_limits(precision, fraction, snr):
    good = {
        "token_agreement": fraction,
        "max_embedding_error": 1e-3,
        "snr_db": [snr, snr],
        "roundtrip_snr_db": [40.0, 40.0],
    }
    assert accepted(good, precision)
    assert not accepted(dict(good, token_agreement=np.nextafter(fraction, 0)), precision)
    assert not accepted(dict(good, snr_db=[snr + 100, np.nextafter(snr, 0)]), precision)
    assert not accepted(dict(good, snr_db=[float("nan"), snr]), precision)
    assert not accepted(dict(good, token_agreement=1.01), precision)
    assert not accepted(dict(good, snr_db=[snr]), precision)
    if precision == "float32":
        assert not accepted(dict(good, roundtrip_snr_db=[40.0, np.nextafter(40.0, 0)]), precision)
        assert not accepted(dict(good, max_embedding_error=np.nextafter(1e-3, 1)), precision)


def test_snr_scores_channels_independently():
    from mrt3_work.check import snr_channels

    ref = np.ones((480, 2), np.float32)
    actual = ref.copy()
    actual[:, 1] -= 0.1
    left, right = snr_channels(ref, actual)
    assert np.isfinite(left) and left >= 40
    json.dumps([left, right], allow_nan=False)
    assert right == pytest.approx(20, abs=1e-5)


def test_framing_stereo_and_trailing_flush(tmp_path):
    from scipy.io import wavfile

    path = tmp_path / "mono.wav"
    pcm = np.arange(2001, dtype=np.int16)
    wavfile.write(path, 48000, pcm)
    prepared = codec_audio(path)
    assert prepared.shape == (1920, 2)
    np.testing.assert_array_equal(prepared[:, 0], pcm[:1920].astype(np.float32) / 32767)
    np.testing.assert_array_equal(prepared[:, 0], prepared[:, 1])
    frames = list(encoder_steps(prepared))
    assert len(frames) == 2
    np.testing.assert_array_equal(frames[0], prepared)
    assert not frames[1].any()


@pytest.mark.parametrize("length", [0, 3, 127, 150])
def test_text_start_padding_and_truncation(length):
    class Processor:
        def encode(self, text, out_type):
            assert text == "jazz" and out_type is int
            return [42] * length

    ids, pad = text_inputs(Processor(), "JaZZ")
    count = min(127, length)
    assert ids.dtype == np.int32 and ids.shape == (128,)
    assert ids[0] == 1 and np.all(ids[1 : 1 + count] == 42) and not ids[1 + count :].any()
    assert pad.dtype == np.float32
    assert not pad[: count + 1].any() and np.all(pad[count + 1 :] == 1)


def test_style_limits():
    assert style_accepted(True, 1e-5)
    assert not style_accepted(False, 0.0)
    assert not style_accepted(True, np.nextafter(1e-5, 1.0))


@pytest.mark.parametrize("clip", ["libri1", "vibeace", "nutcracker", "humpback"])
def test_four_second_framing_matches_pinned_source(clip):
    import hashlib

    records = json.loads((ROOT / "tests/fixtures/mrt3-source-inputs.json").read_text())
    prepared = codec_audio(ROOT / "mrt3_work/fixtures" / (clip + ".wav"))
    assert prepared.shape == (192000, 2)
    assert hashlib.sha256(np.ascontiguousarray(prepared)).hexdigest() == records["codec"][clip]


def test_int8_refusal_before_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TO_LITERTLM_PACKAGE", "test")
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/convert.py",
            mrt3_route.MODEL,
            "--revision",
            mrt3_route.REVISION,
            "--recipe",
            "int8",
            "--out",
            tmp_path,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stderr
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["status"] == "refused"
    assert (
        report["refusal"]["action"] == f"hf-to-litertlm {mrt3_route.MODEL} --revision {mrt3_route.REVISION}"
    )
    assert "95%" in report["refusal"]["detail"]
    assert "generator-only trial" in report["refusal"]["detail"]
    assert not list(tmp_path.glob("*.tflite"))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_wav_refused(tmp_path, value):
    from scipy.io import wavfile

    path = tmp_path / "bad.wav"
    wavfile.write(path, 16000, np.array([1, value], np.float32))
    with pytest.raises(ValueError, match="finite"):
        codec_audio(path)


@pytest.mark.parametrize("length,channels", [(1, 1), (2, 2)])
def test_short_resampled_wav_axes(tmp_path, length, channels):
    from scipy.io import wavfile

    path = tmp_path / "short.wav"
    wavfile.write(path, 16000, np.zeros((length, 2), np.float32))
    assert codec_audio(path).shape == (0, channels)


@pytest.fixture
def mock_codec(monkeypatch):
    from mrt3_work import host

    codec = object.__new__(host.SpectroStream)
    codec.graphs = None
    monkeypatch.setattr(host, "initial", lambda *args: [0])
    codec.encoder = lambda features, valid, state: (state, state + 1)
    codec.quantizer = lambda latent, codes: (np.full(64, latent, np.int32), np.ones((1, 256)))
    codec.decoder = lambda emb, state: (np.full((1, 1920, 2), state), state + 1)
    return codec


def test_whole_clip_discards_tail_and_resets(mock_codec):
    samples = np.zeros((3841, 2), np.float32)
    for _ in range(2):
        frames = list(mock_codec.frames(samples))
        assert [codes[0] for codes, _, _ in frames] == [1, 2]
        assert [wave[0, 0] for _, _, wave in frames] == [0, 1]


def test_raw_audio_shorter_than_one_frame(mock_codec):
    with pytest.raises(ValueError, match="complete audio frame"):
        list(mock_codec.frames(np.zeros((1919, 2), np.float32)))


def test_raw_column_mono_is_refused(mock_codec):
    with pytest.raises(ValueError, match="stereo"):
        list(mock_codec.frames(np.zeros((3840, 1), np.float32)))


@pytest.mark.parametrize(
    "value,dtype", [(-1, np.int32), (1024, np.int64), (0.5, np.float32), (2**32, np.uint64), (False, bool)]
)
def test_decoder_codes_validated_before_cast(mock_codec, value, dtype):
    with pytest.raises(ValueError, match="codes"):
        list(mock_codec.frames(np.zeros((1920, 2), np.float32), np.full((1, 12), value, dtype)))


def test_empty_style_prompt_refused(monkeypatch):
    from mrt3_work import host
    from types import SimpleNamespace

    # Exercise the sample count immediately after the style WAV reader.
    monkeypatch.setitem(sys.modules, "resampy", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "soundfile", SimpleNamespace(read=lambda *a, **kw: (np.empty((0, 2), np.float32), 16000))
    )
    with pytest.raises(ValueError, match="empty|samples"):
        object.__new__(host.MusicCoCa).audio("empty.wav")


def test_normalizes_last_axis_with_zero_vector():
    from mrt3_work.host import normalize

    vectors = np.array([[3.0, 4.0], [0.0, 5.0], [0.0, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(normalize(vectors), np.array([[0.6, 0.8], [0, 1], [0, 0]], np.float32))


def test_decoded_audio_attribution():
    assert "lossy SpectroStream reconstruction" in (ROOT / "mrt3_work/ATTRIBUTION.md").read_text()


def test_cold_cache_check_prints_report_without_download(tmp_path, monkeypatch, capfd):
    import huggingface_hub
    from huggingface_hub import constants
    import convert

    monkeypatch.delenv("MRT3_SNAPSHOT", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("download"))
    monkeypatch.setattr(sys, "argv", ["convert.py", mrt3_route.MODEL, "--check", "--out", str(tmp_path)])
    monkeypatch.setattr(convert, "_REPORT", None)
    with pytest.raises(SystemExit) as stop:
        convert.main()
    assert stop.value.code == 0
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert json.loads(capfd.readouterr().out) == report
    assert report["decisions"]["verified_files"] == 0
    assert "resources/spectrostream/encoder.safetensors" in report["decisions"]["uncached_files"]
    assert "checkpoints/mrt3_base.safetensors" in report["decisions"]["uncached_files"]


def test_explicit_task_on_other_repo_uses_standard_dispatch(tmp_path):
    # An explicit MRT3 task on a known SAM 3 repo must reach that repo's own refusal.
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/convert.py",
            "facebook/sam3",
            "--task",
            "mrt3-codec",
            "--revision",
            "other",
            "--out",
            tmp_path,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert json.loads((tmp_path / "convert_report.json").read_text())["refusal"]["reason"] == "sam3_source"


@pytest.fixture
def synthetic_build(tmp_path, monkeypatch):
    """Drive the normal CLI, replacing only the heavy conversion subprocesses."""
    from types import SimpleNamespace
    import convert

    state = {"mismatch": False, "generator_mismatch": False, "stages": [], "generation": "first"}
    out = tmp_path / "out"
    snapshot = tmp_path / "source"
    snapshot.mkdir()
    monkeypatch.setenv("MRT3_SNAPSHOT", str(snapshot))
    hashes = json.loads((mrt3_route.WORK / "source-sha256.json").read_text())
    for name in hashes:
        file = snapshot / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.touch()
    sha256 = convert.sha256_file
    monkeypatch.setattr(
        convert,
        "sha256_file",
        lambda p: hashes[str(p.relative_to(snapshot))] if p.is_relative_to(snapshot) else sha256(p),
    )
    monkeypatch.setattr(convert, "toolchain_info", lambda: {"id": "test"})
    monkeypatch.setattr(convert, "converter_info", lambda: {})
    monkeypatch.setattr(convert, "_REPORT", None)

    def execute(command, **kwargs):
        state["stages"].extend(p.stem for p in command if isinstance(p, Path) and p.suffix == ".py")
        if mrt3_route.WORK / "inspect_graphs.py" in command:
            assert command[0] == sys.executable
        if mrt3_route.WORK / "generator_lower.py" in command:
            state["generator_precision"] = command[-1]
        if mrt3_route.WORK / "generator_check.py" in command:
            if state.get("malformed"):
                return SimpleNamespace(returncode=1)
            if "matrix_json" in state:
                command[-1].write_text('{"generator": ' + state["matrix_json"] + "}")
                return SimpleNamespace(returncode=0)
            from mrt3_work.generator_check import CLIPS, STYLES

            rows = {c: {s: {"pass": not state["generator_mismatch"]} for s in STYLES} for c in CLIPS}
            command[-1].write_text(json.dumps({"generator": rows}))
            return SimpleNamespace(returncode=int(state["generator_mismatch"]))
        if mrt3_route.WORK / "reference.py" in command:
            command[-1].mkdir()
        if mrt3_route.WORK / "build.py" in command:
            command[-1].mkdir()
            (command[-1] / "encoder.tflite").write_text(state["generation"])
        if mrt3_route.WORK / "check.py" in command:
            state["codec_precision"] = command[-2]
            command[-1].write_text(json.dumps({"pass": not state["mismatch"]}))
            return SimpleNamespace(returncode=int(state["mismatch"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mrt3_route.subprocess, "run", execute)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["convert.py", mrt3_route.MODEL, "--out", str(out), *args])
        with pytest.raises(SystemExit) as stop:
            convert.main()
        return stop.value.code

    return run, state, out


def test_accuracy_failure_retains_complete_published_result(synthetic_build):
    run, state, out = synthetic_build
    assert run() == 0
    first = (out / "magenta-realtime-3.lock.json").read_bytes()
    state.update(mismatch=True, generation="rejected")
    assert run() == 1
    assert (out / "magenta-realtime-3.lock.json").read_bytes() == first
    assert (out / "encoder.tflite").read_text() == "first"
    assert json.loads((out / "check/comparison.json").read_text())["pass"]
    assert not json.loads((out / "mrt3-failed-comparison.json").read_text())["pass"]


def test_build_only_replaces_directory_and_retires_comparisons(synthetic_build):
    run, state, out = synthetic_build
    assert run() == 0
    first_inode = out.stat().st_ino
    state["generation"] = "second"
    state["generator_mismatch"] = True
    assert run() == 1
    state["generator_mismatch"] = False
    assert run("--no-gate") == 0
    assert out.stat().st_ino != first_inode
    assert not (out / "check").exists()
    assert not (out / "mrt3-failed-comparison.json").exists()
    assert (out / "encoder.tflite").read_text() == "second"
    assert json.loads((out / "convert_report.json").read_text())["status"] == "built"


def test_phone_input_filenames_follow_signature_order(tmp_path):
    from ai_edge_litert import schema_py_generated as fb
    import flatbuffers
    from mrt3_work.phone.ordinals import input_positions

    model = fb.ModelT()
    graph = fb.SubGraphT()
    graph.inputs = [3, 7]
    model.subgraphs = [graph]
    signature = fb.SignatureDefT()
    signature.inputs = []
    for index in [7, 3]:
        tensor = fb.TensorMapT()
        tensor.tensorIndex = index
        signature.inputs.append(tensor)
    model.signatureDefs = [signature]
    path = tmp_path / "model.tflite"
    for has_signature in (True, False):
        builder = flatbuffers.Builder(128)
        if not has_signature:
            model.signatureDefs = []
        builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
        path.write_bytes(builder.Output())
        assert input_positions(path) == ({7: 0, 3: 1} if has_signature else {3: 0, 7: 1})


def test_check_reports_corrupt_cached_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "private"))
    monkeypatch.delenv("MRT3_SNAPSHOT", raising=False)
    cache = tmp_path / "cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    file = cache / "models--google--magenta-realtime-3/snapshots" / mrt3_route.REVISION / "README.md"
    file.parent.mkdir(parents=True)
    file.write_text("different")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, ROOT / "scripts/convert.py", mrt3_route.MODEL, "--check", "--out", out],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    report = json.loads(proc.stdout)
    assert report == json.loads((out / "convert_report.json").read_text())
    assert "README.md" in report["refusal"]["detail"]


def test_publish_preserves_unrelated_output_files(synthetic_build):
    run, state, out = synthetic_build
    assert run() == 0
    notes = out / "recording-notes.txt"
    notes.write_text("keep")
    old_lock = (out / "magenta-realtime-3.lock.json").read_bytes()
    state["generation"] = "replacement"
    assert run() == 3
    assert notes.read_text() == "keep"
    assert (out / "encoder.tflite").read_text() == "first"
    assert (out / "magenta-realtime-3.lock.json").read_bytes() == old_lock


def test_generator_runs_after_codec_and_preserves_prior_result_on_mismatch(synthetic_build):
    run, state, out = synthetic_build
    assert run() == 0
    assert state["stages"][-6:] == [
        "check",
        "generator_trace",
        "generator_lower",
        "inspect_graphs",
        "generator_reference",
        "generator_check",
    ]
    previous = (out / "check/comparison.json").read_bytes()
    assert json.loads(previous)["generator"]["libri1"]["Soft brushed jazz drums"]["pass"]
    state["generator_mismatch"] = True
    assert run() == 1
    assert (out / "check/comparison.json").read_bytes() == previous
    assert not json.loads((out / "mrt3-failed-comparison.json").read_text())["generator"]["libri1"][
        "Soft brushed jazz drums"
    ]["pass"]


def test_report_and_docs_describe_sampling():
    from mrt3_work.generator_check import SAMPLING

    assert SAMPLING["checked"] == {"temperature": 0, "top_k": 1}
    assert SAMPLING["upstream_default"] == {"temperature": 1.3, "top_k": 40}
    docs = (ROOT / "docs/mrt3.md").read_text()
    assert "temperature 1.3" in docs and "top-k 40" in docs


def test_lock_records_generator_stage_and_help(synthetic_build):
    run, _, out = synthetic_build
    assert run() == 0
    assert json.loads((out / mrt3_route.LOCK_NAME).read_text())["mrt3_stage"] == 2


def test_help_names_generator():
    proc = subprocess.run(
        [sys.executable, ROOT / "scripts/convert.py", "--help"], capture_output=True, text=True
    )
    assert "Depthformer generator" in " ".join(proc.stdout.split())


def test_stray_graph_without_lock_is_preserved(tmp_path):
    dest, out = tmp_path / "new", tmp_path / "old"
    for folder in (dest, out):
        folder.mkdir()
        (folder / "generator.tflite").write_text(folder.name)
    with pytest.raises(ValueError):
        mrt3_route.publish(dest, out)
    assert (out / "generator.tflite").read_text() == "old"


def test_download_error_records_build_failure(monkeypatch, tmp_path):
    import errno
    import convert
    import huggingface_hub

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.delenv("MRT3_SNAPSHOT", raising=False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    monkeypatch.setattr(sys, "argv", ["convert.py", mrt3_route.MODEL, "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as stopped:
        convert.main()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert stopped.value.code == 3 and report["failure"]["stage"] == report["stage"] == "fetch"


def test_full_upstream_license():
    import hashlib

    assert (
        hashlib.sha256((ROOT / "mrt3_work/LICENSE").read_bytes()).hexdigest()
        == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    )


@pytest.mark.parametrize("matrix", ["{}", '{"libri1": {}}', '{"libri1": {}, "libri1": {}}'])
def test_incomplete_or_duplicate_matrix_fails_before_publish(synthetic_build, matrix):
    run, state, out = synthetic_build
    state["matrix_json"] = matrix
    assert run() == 1
    report = json.loads((out / "convert_report.json").read_text())
    assert report["stage"] == report["failure"]["stage"] == "generator_compare"
    assert not (out / mrt3_route.LOCK_NAME).exists()


def test_malformed_generator_comparison_exit(synthetic_build):
    run, state, out = synthetic_build
    state["malformed"] = True
    assert run() == 1
    report = json.loads((out / "convert_report.json").read_text())
    assert report["stage"] == report["failure"]["stage"] == "generator_compare"


@pytest.mark.parametrize(
    "fault",
    [
        "extra_clip",
        "extra_style",
        "missing_style",
        "wrong_style",
        "repeated_clip",
        "repeated_style",
        "empty_styles",
    ],
)
def test_pair_matrix_requires_each_named_pair(synthetic_build, fault):
    from mrt3_work.generator_check import CLIPS, STYLES

    run, state, out = synthetic_build
    rows = {c: {p: {"pass": True} for p in STYLES} for c in CLIPS}
    prompts = rows[CLIPS[0]]
    if fault == "extra_clip":
        rows["unexpected"] = prompts
    elif fault == "extra_style":
        prompts["unexpected"] = {"pass": True}
    elif fault in ("wrong_style", "missing_style"):
        del prompts[STYLES[-1]]
        if fault == "wrong_style":
            prompts["unexpected"] = {"pass": True}
    elif fault == "empty_styles":
        prompts.clear()
    encoded = json.dumps(rows)
    if fault in ("repeated_clip", "repeated_style"):
        name = CLIPS[0] if fault == "repeated_clip" else STYLES[0]
        label = json.dumps(name)
        encoded = encoded.replace(label + ": ", label + ": {}, " + label + ": ", 1)
    state["matrix_json"] = encoded
    assert run() == 1
    assert not (out / mrt3_route.LOCK_NAME).exists()


def test_output_matching_incoming_name_requires_prior_lock(synthetic_build):
    run, state, out = synthetic_build
    assert run() == 0
    lock_path = out / mrt3_route.LOCK_NAME
    lock = json.loads(lock_path.read_text())
    del lock["artifacts"]["encoder.tflite"]
    lock_path.write_text(json.dumps(lock))
    state["generation"] = "replacement"
    assert run() == 3
    assert (out / "encoder.tflite").read_text() == "first"


@pytest.mark.parametrize(
    "name", ["convert_report.json", "check/personal.txt", "mrt3-failed-comparison.json", "generator.tflite"]
)
def test_unowned_files_survive_cli(synthetic_build, name):
    run, _, out = synthetic_build
    path = out / name
    path.parent.mkdir(parents=True)
    path.write_text("my content")
    assert run() == 3
    assert path.read_text() == "my content"


def test_failed_first_conversion_can_be_retried(synthetic_build):
    run, state, out = synthetic_build
    state["generator_mismatch"] = True
    assert run() == 1
    state["generator_mismatch"] = False
    assert run() == 0
    assert not (out / "mrt3-failed-comparison.json").exists()

def test_unowned_failure_diagnostic_survives_prior_success(synthetic_build):
    run, _, out = synthetic_build
    assert run() == 0
    stray = out / mrt3_route.FAILED_COMPARISON
    stray.write_text("keep my notes")
    assert run() == 3
    assert stray.read_text() == "keep my notes"


def test_unrelated_json_report_survives_cli(synthetic_build):
    run, _, out = synthetic_build
    out.mkdir()
    path = out / "convert_report.json"
    contents = json.dumps({"model": mrt3_route.MODEL, "status": "my notes"})
    path.write_text(contents)
    assert run() == 3 and path.read_text() == contents


def test_incomplete_prior_lock_preserves_artifacts(synthetic_build):
    run, _, out = synthetic_build
    assert run() == 0
    lock = out / mrt3_route.LOCK_NAME
    record = json.loads(lock.read_text())
    del record["artifacts"]
    lock.write_text(json.dumps(record))
    assert run() == 3
    assert json.loads(lock.read_text()) == record
    assert (out / "encoder.tflite").read_text() == "first"

def test_float16_recipe_keeps_codec_float32_and_locks_retained_weights(synthetic_build):
    import hashlib

    run, state, out = synthetic_build
    assert run("--recipe", "float16") == 0
    assert state["codec_precision"] == "float32" and state["generator_precision"] == "float16"
    lock = json.loads((out / mrt3_route.LOCK_NAME).read_text())
    path = Path("mrt3_work/generator-float16.json")
    assert lock["mrt3_stage"] == 2 and lock["recipe"]["id"] == "float16"
    assert lock["recipe"]["scripts"][path.as_posix()] == hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    assert "--recipe float16" in lock["command"]

"""Offline entry, source selection, comparison and transducer tests."""

import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import call, patch

import numpy as np
import pytest

from . import check, decision, route, run
from .decision import HERE, PINS

FIX = json.loads((HERE / "fixture.json").read_text())


@pytest.fixture(scope="module")
def converter(tmp_path_factory):
    # In the files-only distribution apply the patch to a private copy. In a
    # converter checkout exercise the installed entry point directly.
    root = HERE.parent
    folder = tmp_path_factory.mktemp("converter")
    if not (root / "scripts/convert.py").is_file():
        root = Path(os.environ.get("TINYASR_CONVERTER", Path(sys.prefix).parent))
    source = root / "scripts/convert.py"
    code = source.read_text()
    if "tinyasr_zipformer" not in code:
        code = subprocess.check_output(
            [
                "patch",
                "--silent",
                "--batch",
                "-o",
                "-",
                str(source),
                str(HERE.parent / "scripts_convert.patch"),
            ],
            cwd=folder,
            text=True,
        )
    module = ModuleType("tinyasr_test_converter")
    module.__file__ = str(source)
    with patch.dict(sys.modules, {module.__name__: module}), patch.object(sys, "path", sys.path.copy()):
        exec(compile(code, str(source), "exec"), module.__dict__)
        yield module


def entry(
    cv,
    out,
    flags=(),
    cfg=None,
    missing=(),
    extra=(),
    pack=PINS["pack"],
    revision=PINS["revision"],
    gated=False,
):
    files = (set(PINS["files"]) - set(missing)) | set(extra)
    info = SimpleNamespace(
        sha=PINS["revision"],
        gated=gated,
        config=None,
        card_data=None,
        last_modified=datetime.datetime.now(datetime.timezone.utc),
        siblings=[SimpleNamespace(rfilename=n) for n in files],
    )

    def small(model, name, sha):
        assert model == PINS["repo"] and sha == PINS["revision"]
        assert name == f"checkpoints/float32/{pack}/config.json"
        return (HERE / "config.json").read_text() if cfg is None else json.dumps(cfg)

    argv = ["convert.py", PINS["repo"], "--revision", revision, "--check", "--out", str(out), *flags]
    if pack is not None:
        argv += ["--pack", pack]
    with (
        patch("huggingface_hub.HfApi.model_info", return_value=info) as hub,
        patch.object(cv, "hub_text", side_effect=small),
        patch.object(cv, "_REPORT", None),
        patch.object(cv, "download_source", side_effect=AssertionError("weight download")),
        patch.object(sys, "argv", argv),
        pytest.raises(SystemExit) as exc,
    ):
        cv.main()
    hub.assert_called_once_with(PINS["repo"], revision=revision, files_metadata=False)
    return exc.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("flags", [[], ["--task", "asr"]])
def test_dispatch(converter, tmp_path, flags):
    rc, report = entry(converter, tmp_path, flags)
    assert rc == 0 and report["status"] == "accepted"
    assert report["decisions"]["route"] == "tinyasr_zipformer"
    assert report["decisions"]["languages"] == ["en_us", "es_419", "it_it", "pt_br"]
    assert report["decisions"]["source_files"] == sorted(PINS["files"])


@pytest.mark.parametrize("pack", [PINS["pack"], ""])
def test_other_model_rejects_pack_before_hub(converter, tmp_path, capsys, pack):
    argv = ["convert.py", "other/TinyASR", "--pack", pack, "--check", "--out", str(tmp_path)]
    with (
        patch.object(sys, "argv", argv),
        patch("huggingface_hub.HfApi.model_info") as hub,
        patch.object(route, "run") as dispatch,
        pytest.raises(SystemExit) as exc,
    ):
        converter.main()
    assert exc.value.code == 2
    assert "--pack is only supported for TelegramMessenger/TinyASR" in capsys.readouterr().err
    hub.assert_not_called()
    dispatch.assert_not_called()


@pytest.mark.parametrize(
    "kw,reason",
    [
        (dict(pack=None), "--pack"),
        (dict(pack="../en"), "--pack"),
        (dict(revision="main"), "revision"),
        (dict(pack="missing"), "missing"),
        (dict(gated=True), "gated"),
        (dict(cfg={"architecture": "zapformer"}), "Zapformer"),
        (dict(cfg={"architecture": "zipformer", "runtime_config": {}}), "config"),
        (
            dict(
                missing=[route.PACK + "/model.safetensors"],
                extra=[route.PACK + "/model.dequantized.safetensors"],
            ),
            "dequantized",
        ),
        (dict(missing=["train/zipformer_v9a/model.py"]), "missing"),
        (dict(flags=["--recipe", "int8"]), "recipe"),
        (dict(flags=["--no-gate"]), "comparison"),
        (dict(flags=["--task", "text"]), "comparison"),
    ],
)
def test_refusal(converter, tmp_path, kw, reason):
    rc, report = entry(converter, tmp_path, **kw)
    assert rc == 2 and report["status"] == "refused"
    assert reason in report["refusal"]["detail"]


def test_clips_pinned(tmp_path):
    pins = PINS["fleurs"]
    assert set(pins["sha256"]) == set(decision.COUNTS) == pins["size"].keys() | pins["max_bytes"].keys()
    metadata = [
        SimpleNamespace(
            commit_hash=pins["revision"], etag=pins["sha256"][loc],
            size=pins["size"].get(loc, 100), location=f"https://example.invalid/{loc}",
        )
        for loc in decision.COUNTS
    ]
    with (
        patch("huggingface_hub.try_to_load_from_cache", return_value=None) as cache,
        patch("huggingface_hub.hf_hub_url", side_effect=[m.location for m in metadata]) as urls,
        patch("huggingface_hub.get_hf_file_metadata", side_effect=metadata) as head,
        patch.object(route, "download_shard") as fetch,
    ):
        route.fetch_clips(tmp_path)
    assert fetch.call_count == 4
    assert cache.call_args_list == urls.call_args_list == [
        call("google/fleurs", f"parquet-data/{loc}/test-00000-of-00001.parquet",
             revision=pins["revision"], repo_type="dataset")
        for loc in decision.COUNTS
    ]
    assert head.call_args_list == [call(m.location, token=False) for m in metadata]
    assert fetch.call_args_list == [
        call(m.location, tmp_path / f"{loc}.parquet", m.size, pins["sha256"][loc])
        for loc, m in zip(decision.COUNTS, metadata, strict=True)
    ]


@pytest.mark.parametrize("locale", decision.COUNTS)
def test_shard_over_limit_before_download(tmp_path, locale):
    pins = PINS["fleurs"]
    limit = (pins["size"] | pins["max_bytes"])[locale]
    meta = SimpleNamespace(commit_hash=pins["revision"], etag=pins["sha256"][locale], size=limit + 1)
    with (
        patch("huggingface_hub.try_to_load_from_cache", return_value=None),
        patch("huggingface_hub.get_hf_file_metadata", return_value=meta),
        patch.object(route._OPENER, "open") as get,
        pytest.raises(ValueError, match="size"),
    ):
        route.fetch_shard(tmp_path, locale)
    get.assert_not_called()


@pytest.mark.parametrize("field", ["commit_hash", "etag", "size"])
def test_shard_metadata_mismatch(tmp_path, field):
    pins = PINS["fleurs"]
    meta = SimpleNamespace(commit_hash=pins["revision"], etag=pins["sha256"]["en_us"], size=pins["size"]["en_us"])
    setattr(meta, field, meta.size - 1 if field == "size" else "wrong")
    with (
        patch("huggingface_hub.try_to_load_from_cache", return_value=None),
        patch("huggingface_hub.get_hf_file_metadata", return_value=meta),
        patch.object(route._OPENER, "open") as get,
        pytest.raises(ValueError, match="FLEURS"),
    ):
        route.fetch_shard(tmp_path, "en_us")
    get.assert_not_called()


def test_cached_shard_size(tmp_path):
    shard = tmp_path / "cached"
    shard.write_bytes(b"abc")
    with (
        patch("huggingface_hub.try_to_load_from_cache", return_value=str(shard)),
        patch("huggingface_hub.get_hf_file_metadata") as head,
        patch.dict(PINS["fleurs"]["size"], en_us=3),
    ):
        assert route.fetch_shard(tmp_path, "en_us") == shard
        shard.write_bytes(b"abcd")
        with pytest.raises(ValueError, match="size"):
            route.fetch_shard(tmp_path, "en_us")
    head.assert_not_called()


@pytest.mark.parametrize(
    "payload, error", [(b"abc", None), (b"ab", "truncated"), (b"bad", "hash"), (b"abcde", "exceeds")]
)
def test_shard_stream(tmp_path, payload, error):
    dest = tmp_path / "shard.parquet"
    stream = io.BytesIO(payload)
    stream.headers = {}
    digest = hashlib.sha256(b"abc").hexdigest()
    with patch.object(route._OPENER, "open", return_value=stream), patch.object(stream, "read", wraps=stream.read) as read:
        if error:
            with pytest.raises(ValueError, match=error):
                route.download_shard("unused", dest, 3, digest)
        else:
            route.download_shard("unused", dest, 3, digest)
    assert stream.closed and dest.read_bytes() == payload[:3]
    if error == "exceeds":
        assert read.call_args_list == [call(3), call(1)]


def test_shard_rejects_oversized_content_length(tmp_path):
    stream = io.BytesIO(b"abcd")
    stream.headers = {"Content-Length": "4"}
    with (
        patch.object(route._OPENER, "open", return_value=stream),
        patch.object(stream, "read") as read,
        pytest.raises(ValueError, match="content length"),
    ):
        route.download_shard("unused", tmp_path / "shard", 3, "unused")
    read.assert_not_called()


def test_source_hash_before_import(tmp_path, monkeypatch):
    monkeypatch.setitem(PINS, "files", {"model.py": "0" * 64})
    (tmp_path / "model.py").write_text("raise AssertionError")
    with pytest.raises(ValueError, match="reviewed"):
        route.stage_source(tmp_path, tmp_path / "copy")


def test_greedy():
    contexts = []
    candidates = iter(FIX["candidates"])

    def decoder(ctx):
        assert ctx.dtype == np.int32
        contexts.append(ctx[0].tolist())
        return np.zeros((1, 512), np.float32)

    def joiner(frame, state):
        logits = np.zeros((1, run.VOCAB), np.float32)
        for i, k in enumerate(next(candidates)):
            logits[0, k] = 5 - i
        return logits

    got = run.greedy(np.zeros((1, 3, 512), np.float32), decoder, joiner, FIX["lang"])
    assert got == dict(ids=FIX["ids"], emission_frames=FIX["emission_frames"])
    assert contexts == FIX["contexts"]


@pytest.mark.parametrize("lang", [0, 1, 2, 3])
def test_blocks_and_ties(lang):
    allowed = set(range(1056)) | set(range(32 + 1024 * lang, 1056 + 1024 * lang))
    assert set(run.allowed(lang)) == allowed

    def decoder(ctx):
        return np.ones((1, 512), np.float32)

    logits = np.ones((1, 4128), np.float32)
    frames = np.zeros((1, 3, 512), np.float32)
    assert run.greedy(frames, decoder, lambda *a: logits, lang)["ids"] == []
    logits[0, -1] = np.nan
    with pytest.raises(ValueError):
        run.greedy(frames, decoder, lambda *a: logits, lang)


def wav_bytes(pcm16=False):
    width = 2 if pcm16 else 4
    x = bytes(2560 * width)
    body = (
        b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1 if pcm16 else 3, 1, 16000, 16000 * width, width, 8 * width)
        + b"data"
        + struct.pack("<I", len(x))
        + x
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize("pcm16", [True, False])
def test_cli_refusal(tmp_path, pcm16):
    script = shutil.copyfile(HERE / "run.py", tmp_path / "run.py")
    (tmp_path / "tokens.json").write_text("[]")
    wav = tmp_path / "input.wav"
    wav.write_bytes(wav_bytes(pcm16))
    # Float32 reaches the interpreter with missing model files.
    proc = subprocess.run([sys.executable, script, wav, "en"], capture_output=True, text=True)
    assert proc.returncode != 0 and not proc.stdout and "Traceback" not in proc.stderr
    assert ("expected 16 kHz mono IEEE float32 WAV" if pcm16 else "inference failed") in proc.stderr


def test_wav_and_edges():
    raw = wav_bytes()
    result = run.fbank(run.waveform(raw))
    assert result.shape == (16, 80) and np.isfinite(result).all()
    assert run.length(2151) == 536 and run.length(2136) == 532
    for data in (raw[:-1], raw[:20] + b"\x01" + raw[21:], raw[:-4] + struct.pack("<f", np.nan)):
        with pytest.raises(ValueError):
            run.waveform(data)
    for n in [15, 2152]:
        with pytest.raises(ValueError):
            run.length(n)


def rows():
    def prediction():
        return dict(length=2, ids=[12, 4], emission_frames=[0, 1], text=",")

    return [
        dict(
            id=key,
            language=locale,
            lang_id=lang,
            transcript="speech",
            samples=2560,
            frames=16,
            wav_sha256=hashlib.sha256(("wav" + key).encode()).hexdigest(),
            input_sha256=hashlib.sha256(key.encode()).hexdigest(),
            **{stage: prediction() for stage in ("pytorch", "fixed", "fp32", "fp16")},
        )
        for key, locale, lang in decision.EXPECTED
    ]


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        "empty",
        "short",
        "error",
        "invalid",
        "language",
        "fp32",
        "fp16",
        "fixed",
        "emission",
        "bool",
        "feature",
        "waveform",
    ],
)
def test_gate(change):
    data = rows()
    assert decision.decide(data)["passed"]
    row = data[-1]
    if change == "missing":
        data.pop()
    elif change == "duplicate":
        data[-1] = data[0]
    elif change == "waveform":
        row["wav_sha256"] = data[0]["wav_sha256"]
    elif change == "feature":
        row["input_sha256"] = data[0]["input_sha256"]
    elif change == "empty":
        for stage in ("fixed", "fp32", "fp16", "pytorch"):
            row[stage].update(ids=[], emission_frames=[])
    elif change == "short":
        row["fp16"]["length"] = 1
    elif change == "error":
        row["fp16"]["error"] = "runtime"
    elif change == "invalid":
        row["fp16"]["ids"] = [1056, 4]
    elif change == "language":
        row["lang_id"] = 0
    elif change == "emission":
        row["fp32"]["emission_frames"] = [0, 0]
    elif change == "bool":
        row["pytorch"]["ids"] = [True, 4]
    else:
        row[change]["ids"] = [5, 4]
    assert not decision.decide(data)["passed"]


@pytest.mark.parametrize("bad", ["fixed", "fp32", "fp16", None])
def test_order(tmp_path, bad):
    (tmp_path / "check").mkdir()
    events = []
    data = rows()

    def child(module, stage):
        events.append((module, stage))
        if stage == bad:
            data[0][stage]["ids"] = [11, 4]
        check.save(tmp_path / "rows.json", data)

    gate = check.compare(tmp_path, child)
    assert gate["passed"] == (bad is None)
    assert (("export", "fp16") in events) == (bad not in ("fixed", "fp32"))
    assert events[-1] == ("check", bad or "fp16")


@pytest.mark.parametrize("bad", [None, "count", "shape", "nan", "dtype"])
def test_encoder_contract(bad):
    calls = []

    def encoder(x, n, lang):
        calls.append(1)
        assert n.tolist() == [16] and lang.tolist() == [3]
        assert x.shape == (1, 2151, 80) and not x[:, 16:].any()
        out = np.zeros((1, 536, 512), np.float32)
        if bad == "shape":
            out = out[:, :2]
        if bad == "nan":
            out[0, -1, -1] = np.nan
        if bad == "dtype":
            out = out.astype(np.float16)
        return out, np.array([1 if bad == "count" else 2], np.int32)

    def decoder(ctx):
        return np.zeros((1, 512), np.float32)

    def joiner(frame, state):
        calls.append(2)
        return np.zeros((1, run.VOCAB), np.float32)

    args = (encoder, decoder, joiner), np.ones((16, 80), np.float32), 3, []
    if bad:
        with pytest.raises(ValueError):
            run.infer(*args)
    else:
        hyp, frames = run.infer(*args)
        assert calls == [1, 2, 2] and frames.shape == (1, 2, 512) and hyp["length"] == 2


@pytest.mark.parametrize(
    "field", ["context", "blank", "n_langs", "n_stacks", "vocab", "downsampling_factor.3"]
)
def test_config_fields(field):
    cfg = json.loads((HERE / "config.json").read_text())
    cfg["runtime_config"][field] += 1
    cv = SimpleNamespace(hub_text=lambda *a: json.dumps(cfg))
    info = SimpleNamespace(
        sha=PINS["revision"], siblings=[SimpleNamespace(rfilename=f) for f in PINS["files"]]
    )
    args = SimpleNamespace(
        model=PINS["repo"], revision=info.sha, pack=PINS["pack"], task=None, recipe_given=False
    )
    with pytest.raises(ValueError, match="config"):
        route.inspect(cv, args, info, dict(revision=info.sha))


def test_redirect_body_is_never_read():
    from urllib.request import Request

    class Body:
        closed = False

        def read(self, *args):
            raise AssertionError("redirect body was read")

        def close(self):
            self.closed = True

    body = Body()
    handler = route._BodylessRedirect()
    with patch("urllib.request.HTTPRedirectHandler.redirect_request", return_value=None):
        assert handler.http_error_302(Request("https://example.invalid/a"), body, 302, "Found",
                                      {"Location": "https://example.invalid/b"}) is None
    assert body.closed
    assert route._BodylessRedirect.max_redirections == 5
    assert all(getattr(route._BodylessRedirect, f"http_error_{c}") is route._BodylessRedirect.http_error_302
               for c in (301, 303, 307, 308))

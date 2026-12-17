"""Compare dispatch and initial reports against the converter before PaddleOCR-VL."""
from contextlib import ExitStack
import datetime
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert


@pytest.fixture(scope="module")
def base():
    revision = "a9d745b1c77faa9ada49f7dbe5f8eb64a93adc5f"
    try:
        source = subprocess.check_output(
            ["git", "show", f"{revision}:scripts/convert.py"], cwd=ROOT, stderr=subprocess.PIPE)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip(f"Base converter {revision} unavailable (missing Git history in a shallow clone or archive)")
    module = ModuleType("convert_before_paddle")
    module.__file__ = str(ROOT / "scripts/convert.py")
    sys.modules[module.__name__] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
        yield module
    finally:
        del sys.modules[module.__name__]


REV = ["--revision", "a" * 40]
FP16 = ["--recipe", "fp16"]
DOC = ["--task", "document"]
TTS = ["--task", "tts"]
OTHER = "org/model"
PINNED = ("trelis_stream", "overtone", "voxcpm2", "phonon_tts", "kokoro", "mmembed", "segmentation",
          "voice_isolator", "mrt3", "sam3", "needle3")
CARAMEL = '{"model":"caramel-2"}'
LLAMA = '{"model_type":"llama"}'
PADDLE = '{"model_type":"paddleocr_vl"}'


def dispatch(cv, out, capsys, model, flags, config, *, irodori=False, gated=False, rate_limit=False):
    events = []
    names = ["config.json"]
    if irodori:
        names += [cv.irodori_route.MODEL, cv.irodori_route.TOKENIZER[0]]
    info = SimpleNamespace(sha=REV[1], last_modified=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in names], gated=gated)
    argv = ["convert.py", model, "--out", str(out), "--check", *flags]

    write = cv.write_report

    def record(report):
        write(report)
        events.append(("write", json.loads((out / "convert_report.json").read_text(encoding="utf-8"))))

    def model_info(repo, **options):
        events.append(("hub", "HfApi.model_info", repo, None, options))
        return info

    def download(repo, filename, **options):
        events.append(("hub", "hf_hub_download", repo, filename, options))
        if rate_limit:
            raise cv.hub_retry.HubRateLimit(f"GET {repo}/{filename}")
        if config is None:
            raise OSError(filename)
        path = out / filename
        path.write_text(config, encoding="utf-8", newline="\n")
        return path

    def header(repo, revision, filename=cv.irodori_route.MODEL):
        events.append(("hub", "irodori_route.read_header", repo, filename, {"revision": revision}))
        return {"__metadata__": {"config_json": "{}", "text_encoder_config_json": "{}"}} if irodori else {}

    def handler(name):
        def run(module, args, report, *rest):
            events.append(("route", name, args.recipe))
            if name == "nemoparse" and (model != cv.nemoparse_route.MODEL or
                                        args.revision not in (None, cv.nemoparse_route.PIN)):
                # Exercise the real source refusal, before any download.
                return nemotron(module, args, report, *rest)
            return 0
        return run

    nemotron = cv.nemoparse_route.run
    capsys.readouterr()
    with ExitStack() as stack:
        def replace(obj, key, value):
            stack.enter_context(patch.object(obj, key, value))

        replace(sys, "argv", argv)
        replace(cv, "_REPORT", None)
        replace(cv, "in_gemma4_env", lambda: False)
        replace(cv, "write_report", record)
        replace(cv, "retire_report_identities",
                lambda report, **kw: events.append(("retire", report["recipe"], kw)))
        # Fix only the clock and environment identity. Compare every field
        # serialized on each write, interleaved with all Hub reads.
        replace(cv, "_T0", 100)
        replace(cv, "time", SimpleNamespace(time=lambda: 102, strftime=lambda fmt: "2026-01-02T00:00:00"))
        replace(cv, "toolchain_info", lambda: {"id": "test"})
        replace(cv.irodori_route, "read_header", header)
        stack.enter_context(patch("huggingface_hub.HfApi.model_info", side_effect=model_info))
        stack.enter_context(patch("huggingface_hub.hf_hub_download", side_effect=download))
        replace(cv.asr_route, "run_nar", handler("nar"))
        for name in (*PINNED, "chronos3", "parler", "pixai", "caramel", "irodori", "nemoparse", "mirage", "pleias_ocr", "tts", "asr",
                     "vlm", "paddleocr_vl"):
            route = getattr(cv, name + "_route", None)
            if route:
                replace(route, "run", handler(name))
        with pytest.raises(SystemExit) as result:
            cv.main()
    return events, result.value.code, capsys.readouterr().err


@pytest.mark.parametrize("flags,config", [
    ([], LLAMA), (REV, LLAMA), (REV, CARAMEL), (REV + FP16, CARAMEL), (TTS + REV, CARAMEL), (TTS + REV + FP16, CARAMEL),
    (FP16, LLAMA), (TTS + FP16, LLAMA), ([], "{"), (REV + FP16, "{"),
    (DOC, LLAMA), (DOC + FP16, LLAMA), (DOC + REV, LLAMA), (DOC + REV + FP16, LLAMA),
    (DOC + REV, "{"), (DOC + REV, None), (DOC + REV + ["--recipe", "float32"], LLAMA),
    (["--task", "vlm"], LLAMA), (["--task", "tts"], LLAMA), (["--task", "asr"], LLAMA),
    (["--task", "forecast"], LLAMA), (["--task", "image-tagger"], LLAMA),
    (["--recipe", "float32"], LLAMA), (["--task", "text"] + FP16, LLAMA),
    (["--task", "document"], PADDLE), (REV, '{"model_type":"qwen3_tts"}'),
    (REV, '{"model_type":"qwen3_asr"}'), (REV, '{"model_type":"whisper"}'),
    (REV + ["--task", "parler-tts"], LLAMA),
])
def test_dispatch_parity(base, tmp_path, capsys, flags, config):
    case = tmp_path, capsys, OTHER, flags, config
    assert dispatch(convert, *case) == dispatch(base, *case)


@pytest.mark.parametrize("flags", [FP16, TTS + FP16])
def test_irodori_before_config(base, tmp_path, capsys, flags):
    case = tmp_path, capsys, OTHER, flags, "{"
    assert dispatch(convert, *case, irodori=True) == dispatch(base, *case, irodori=True)


@pytest.mark.parametrize("route", [convert.nemoparse_route, convert.mirage_route, convert.pleias_ocr_route])
@pytest.mark.parametrize("flags", [[], DOC, DOC + REV, DOC + REV + FP16, DOC + FP16, REV])
def test_pinned_document_dispatch(base, tmp_path, capsys, route, flags):
    case = tmp_path, capsys, route.MODEL, flags, LLAMA
    assert dispatch(convert, *case) == dispatch(base, *case)


def test_nemotron_pin(base, tmp_path, capsys):
    route = convert.nemoparse_route
    case = tmp_path, capsys, route.MODEL, DOC + ["--revision", route.PIN], LLAMA
    assert dispatch(convert, *case) == dispatch(base, *case)


def test_gated_initial_report(base, tmp_path, capsys):
    case = tmp_path, capsys, OTHER, REV, LLAMA
    assert dispatch(convert, *case, gated=True) == dispatch(base, *case, gated=True)


@pytest.mark.parametrize("flags", [[], REV, REV + FP16])
def test_paddle_after_base_report(base, tmp_path, capsys, flags):
    case = tmp_path, capsys, OTHER, flags, PADDLE
    events, code, _ = dispatch(convert, *case)
    before, _, _ = dispatch(base, *case)
    assert code == 0
    assert events[:-1] == before[:4]
    assert [event[0] for event in events] == ["retire", "write", "hub", "hub", "route"]
    assert events[-1][:2] == ("route", "paddleocr_vl")


@pytest.mark.parametrize("config", [PADDLE, LLAMA])
@pytest.mark.parametrize("flags", [DOC + REV, DOC + REV + FP16])
def test_explicit_document_stays_local(base, tmp_path, capsys, config, flags):
    case = tmp_path, capsys, OTHER, flags, config
    events, code, error = dispatch(convert, *case)
    assert (events, code, error) == dispatch(base, *case)
    assert code == 2 and all(event[0] != "hub" for event in events)


def test_rate_limited_config_keeps_revision(base, tmp_path, capsys):
    case = tmp_path, capsys, OTHER, [], LLAMA
    events, code, error = dispatch(convert, *case, rate_limit=True)
    assert (events, code, error) == dispatch(base, *case, rate_limit=True)
    assert code == 75
    assert [event[0] for event in events] == ["retire", "write", "hub", "hub", "write"]
    assert events[2][1:4] == ("HfApi.model_info", OTHER, None)
    assert events[3][1:4] == ("hf_hub_download", OTHER, "config.json")
    assert events[1][1]["revision"] is None
    assert events[-1][1]["status"] == "rate_limited"
    assert events[-1][1]["revision"] == REV[1]
    assert events[-1][1]["decisions"]["commit_date"] == "2026-01-01T00:00:00+00:00"


@pytest.mark.parametrize("model", [getattr(convert, name + "_route").MODEL for name in PINNED] +
                         [convert.mrt3_route.MRT2.model, convert.asr_route.NAR_MODEL])
@pytest.mark.parametrize("flags", [[], FP16])
def test_named_routes(base, tmp_path, capsys, model, flags):
    case = tmp_path, capsys, model, flags, LLAMA
    assert dispatch(convert, *case) == dispatch(base, *case)


@pytest.mark.parametrize("model,config", [
    (next(iter(convert.chronos3_route.PINS)), {"model_type": "chronos3", "architectures": ["Chronos3Model"]}),
    (OTHER, {"model_type": "parler_tts", "architectures": ["ParlerTTSForConditionalGeneration"]}),
    (convert.pixai_route.MODEL, {"model_type": "cls_vitdet", "architectures": ["ViTDetCls"],
                                 "custom_pipelines": {"tagger": {"impl": "tagger_pipeline.TaggerPipeline"}}}),
])
def test_peek_routes(base, tmp_path, capsys, model, config):
    case = tmp_path, capsys, model, REV, json.dumps(config)
    assert dispatch(convert, *case) == dispatch(base, *case)

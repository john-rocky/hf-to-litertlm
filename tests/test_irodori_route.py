"""Download-free Irodori header, command, sampler and speech verdict tests."""

import datetime
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "irodori_tts_work")]
import convert
import irodori_route as route
# The runner's own project installs soundfile. The converter's does not, and no test here reads or writes audio.
absent = importlib.util.find_spec("soundfile") is None
if absent:
    sys.modules["soundfile"] = ModuleType("soundfile")
from irodori_pdd import pdd_schedule, sample_pdd
if absent:
    del sys.modules["soundfile"]
from pdd_reference import pdd_schedule as card_grid, sample_pdd as card_sample
from score_ja import normalize


def header(heads=1, mf=False):
    spec = json.loads((route.WORK / "structure.json").read_text())
    shapes = dict(route.shapes(spec))
    assert len(shapes) == 1027
    shapes["out_proj.weight"] = [heads * 32, 1280]
    shapes["out_proj.bias"] = [heads * 32]
    if mf:
        spec["config_json"]["flow_parameterization"] = "meanflow"
        shapes.update({"delta_cond_module.0.weight": [1280, 512], "delta_cond_module.2.weight": [1280, 1280],
                       "delta_cond_module.4.weight": [3840, 1280]})
    result = {k: dict(dtype="I8" if k == "duration_predictor.bracket_codes" else "F32", shape=v)
              for k, v in shapes.items()}
    result["__metadata__"] = {k: json.dumps(spec[k]) for k in ("config_json", "text_encoder_config_json")}
    return result


@pytest.mark.parametrize("heads,mf,sampler,steps", [(1, False, "rf", 40), (1, True, "meanflow", 4),
                                                   (2, False, "pdd", 2), (4, False, "pdd", 4),
                                                   (8, False, "pdd", 8), (128, False, "pdd", 128)])
def test_header(heads, mf, sampler, steps):
    assert route.classify(header(heads, mf)) == (sampler, steps)


@pytest.mark.parametrize("name,change", [
    ("out_proj.weight", lambda h: h["out_proj.weight"].update(shape=[96, 1280])),
    ("out_proj.bias", lambda h: h["out_proj.bias"].update(shape=[128])),
    ("out_proj.weight", lambda h: h["out_proj.weight"].update(shape=[33, 1280])),
    ("speaker_norm.weight", lambda h: h.pop("speaker_norm.weight")),
    ("blocks.11.attention.wq.weight", lambda h: h["blocks.11.attention.wq.weight"].update(shape=[1, 2])),
    ("delta_cond_module", lambda h: h.update({"delta_cond_module.0.weight": h["cond_module.0.weight"]})),
    ("sampler", lambda h: h["__metadata__"].update(sampler="unknown")),
    ("extra", lambda h: h.update(extra={})),
])
def test_bad_tensor(name, change):
    h = header()
    change(h)
    with pytest.raises(ValueError, match=name):
        route.classify(h)


def test_meanflow_conflicts():
    with pytest.raises(ValueError, match="out_proj.weight"):
        route.classify(header(4, True))
    h = header(mf=True)
    del h["delta_cond_module.2.weight"]
    with pytest.raises(ValueError, match="delta_cond_module.2.weight"):
        route.classify(h)


@pytest.mark.parametrize("field,name", [("config_json", "num_heads"), ("config_json", "flow_parameterization"),
                                        ("text_encoder_config_json", "hidden_size")])
def test_config(field, name):
    h = header()
    cfg = json.loads(h["__metadata__"][field])
    cfg[name] = 9
    h["__metadata__"][field] = json.dumps(cfg)
    with pytest.raises(ValueError, match=name):
        route.classify(h)


@pytest.mark.parametrize("args,status", [([], 2), (["--revision", "main"], 0),
    (["--task", "tts", "--revision", "main", "--recipe", "float32"], 0),
    (["--revision", "main", "--recipe", "fp16"], 0), (["--revision", "main", "--recipe", "int8"], 2)])
def test_dispatch(tmp_path, args, status):
    files = ["model.safetensors", *route.TOKENIZER]
    info = SimpleNamespace(sha="a" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in files])
    cli = ["convert.py", "new-org/new-weights", "--out", str(tmp_path), "--check", *args]
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(route, "read_header", return_value=header(2)), \
            patch.object(convert, "download_source") as fetch, patch.object(convert, "_REPORT", None), \
            patch.object(sys, "argv", cli), pytest.raises(SystemExit) as stopped:
        convert.main()
    fetch.assert_not_called()
    assert stopped.value.code == status
    if not status:
        report = json.loads((tmp_path / "convert_report.json").read_text())
        assert report["revision"] == info.sha
        assert report["recipe"] == ("float32" if "float32" in args else "fp16")
        assert report["decisions"]["dit_file"] == "dit_pdd.tflite"


@pytest.mark.parametrize("found", [{}, {"__metadata__": {"format": "pt"}}, {"__metadata__": {"config_json": "{}"}},
                                   ValueError("short header read")])
def test_other_families_keep_their_route(tmp_path, found):
    files = ["model.safetensors", "config.json", *route.TOKENIZER]
    info = SimpleNamespace(sha="a" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in files])
    cli = ["convert.py", "org/text-model", "--out", str(tmp_path), "--check", "--revision", "main"]
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(route, "read_header", side_effect=[found]), patch.object(route, "run") as run, \
            patch.object(convert, "hub_text", side_effect=RuntimeError("usual route")), \
            patch.object(convert, "_REPORT", None), patch.object(sys, "argv", cli), \
            pytest.raises(RuntimeError, match="usual route"):
        convert.main()
    run.assert_not_called()


@pytest.mark.parametrize("steps", [2, 4, 8, 128])
def test_card(steps):
    np.testing.assert_array_equal(pdd_schedule(steps), card_grid(steps).numpy())

    class Model:
        dtype = torch.float32
        out_proj = SimpleNamespace(out_features=steps * 32)

        def velocity(self, x, t, *args, **kwargs):
            return torch.cat([x * t + i for i in range(steps)], -1)

    noise = np.random.default_rng(3).standard_normal((1, 9, 32), dtype=np.float32)
    ref = card_sample(Model(), None, None, initial_noise=torch.from_numpy(noise), use_context_kv_cache=False)

    def graph(x_t, t, latent_mask):
        assert latent_mask.sum() == 9
        return np.concatenate([x_t * t + i for i in range(steps)], -1)

    np.testing.assert_array_equal(sample_pdd(graph, {}, noise, 12, steps), ref.numpy())


def records():
    return [dict(reference_frames=31, float32_frames=31, litert_frames=31,
                 float32_cosine=0.9999, litert_cosine=0.99, characters=20,
                 reference_errors=4, litert_errors=5,
                 reference_transcript="桜", litert_transcript="桜") for _ in range(8)]


def test_limits():
    assert route.verdict(records()) is None
    assert route.verdict(records()[:-1])
    assert normalize("　桜、さくら。 Ａ！") == "桜さくらA"


@pytest.mark.parametrize("key,value,reason", [
    ("reference_errors", 5, "inconclusive"), ("litert_errors", 6, "5%"),
    ("float32_cosine", 0.99989, "float32"), ("litert_cosine", 0.98999, "litert"),
    ("litert_cosine", np.nan, "nonfinite"), ("float32_cosine", None, "nonfinite"),
    ("reference_transcript", "", "empty"), ("litert_transcript", "。 ", "empty"), ("litert_transcript", None, "empty"),
    ("float32_frames", 30, "frame"), ("litert_frames", 32, "frame"),
])
def test_gate_failure(key, value, reason):
    rows = records()
    rows[-1][key] = value
    assert reason in route.verdict(rows)


def test_missing_files(tmp_path):
    (tmp_path / "tokenizer").mkdir()
    names = route.missing_files(tmp_path, "dit_pdd.tflite", "pdd")
    assert len(names) == 13
    for name in names:
        (tmp_path / name).touch()
    assert route.missing_files(tmp_path, "dit_pdd.tflite", "pdd") == []
    (tmp_path / "speaker_encoder.tflite").unlink()
    assert route.missing_files(tmp_path, "dit_pdd.tflite", "pdd") == ["speaker_encoder.tflite"]


def test_two_bounded_range_requests():
    import httpx
    body = json.dumps(header(4)).encode()
    contents = len(body).to_bytes(8, "little") + body
    seen = []

    def serve(request):
        value = request.headers["Range"]
        seen.append(value)
        start, end = map(int, value.removeprefix("bytes=").split("-"))
        return httpx.Response(206, headers={"Content-Range": f"bytes {start}-{end}/5000000000"},
                              content=contents[start:end + 1])

    with httpx.Client(transport=httpx.MockTransport(serve)) as session, \
            patch("huggingface_hub.utils.get_session", return_value=session):
        assert route.classify(route.read_header("test/ft", "a" * 40)) == ("pdd", 4)
    assert seen == ["bytes=0-7", f"bytes=8-{len(contents) - 1}"]


def test_range_ignored():
    import httpx
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as session, \
            patch("huggingface_hub.utils.get_session", return_value=session), \
            pytest.raises(ValueError, match="range"):
        route.read_header("test/ft", "a" * 40)


def test_pin_format():
    pins = json.loads((route.WORK / "sources.json").read_text())
    assert pins["whisper"]["repo"] == "openai/whisper-large-v3-turbo"
    for pin in pins.values():
        assert len(bytes.fromhex(pin["revision"])) == 20
        assert all(len(bytes.fromhex(d)) == 32 for d in pin["files"].values())


@pytest.mark.parametrize("values,rc,passed", [
    ([1, -1], 0, True), ([1, -1], 1, False), ([1, np.nan], 0, False),
    ([1], 0, False), ([1, 1], 0, False), ([0, 0], 0, False),
])
def test_phone_comparison(tmp_path, values, rc, passed):
    from irodori_tts_work.phone.fixtures import score

    check = tmp_path / "check"
    check.mkdir()
    np.save(check / "dit_250.reference.npy", np.array([1, -1], np.float32))
    np.array(values, np.float32).tofile(tmp_path / "output.bin")
    assert score(tmp_path, tmp_path, "fp16", "cpu", f"rc={rc}") == int(not passed)
    report = json.loads((check / "phone_fp16_cpu.json").read_text())
    assert report["passed"] is passed
    assert set(report["images"]) == {"dit_250"}

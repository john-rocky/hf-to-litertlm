"""Check routing, reproducible builds, and held-out scores and head comparisons."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import chronos3_route as route
import convert
import verify_lock
from chronos3_work import check, phone_check
from chronos3_work.fixtures.reference import fixtures, series
from chronos3_work.forecast import CONTEXT, LEVELS, MEDIAN, combine, decode, head_channels, prepare

MODEL = "amazon/chronos-3-base"
CONFIG = {"model_type": "chronos3", "architectures": ["Chronos3Model"]}


@pytest.mark.parametrize("cfg", [None, {}, dict(CONFIG, model_type="chronos2"),
                                 dict(CONFIG, architectures=["Chronos3Model", "Other"]),
                                 dict(CONFIG, architectures="Chronos3Model")])
def test_exact_detection(cfg):
    assert route.supports(CONFIG)
    assert not route.supports(cfg)


@pytest.mark.parametrize("task", [[], ["--task", "forecast"]])
def test_command_selects_forecast(tmp_path, task):
    revision = route.PINS[MODEL][0]
    argv = ["convert.py", MODEL, "--revision", revision, "--out", str(tmp_path), "--check", *task]
    info = SimpleNamespace(sha=revision, last_modified=datetime.now(timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in route.FILES])
    with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=json.dumps(CONFIG)),
          patch.object(convert, "download_source") as download, pytest.raises(SystemExit) as stop):
        convert.main()
    assert stop.value.code == 0
    download.assert_not_called()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["decisions"]["task"] == "forecast" and report["status"] == "accepted"


def test_fixture_holdouts_and_mase_periods():
    expected = {"austres": (12, 4), "nottem": (12, 12), "JohnsonJohnson": (12, 4),
                "LakeHuron": (1, 1), "lh": (1, 1), "UKgas": (12, 4)}
    full = series()
    assert set(expected) == set(full)
    for name, history, target, period in fixtures():
        assert (len(target), period) == expected[name]
        np.testing.assert_array_equal(np.r_[history, target], full[name])


def test_raw_head_layout_and_window_maxima():
    raw = np.zeros((64, 103 * 16), np.float32)
    # Upper tail at step 64 (one-based) and lower tail just outside the holdout.
    raw[3, -1] = 4
    raw[0, 12] = -2
    a = np.stack([head_channels(raw), np.zeros((103, 1024), np.float32)])
    a[1, MEDIAN, 0] = 1
    a[1, MEDIAN, 64] = 6
    a[1, -1, -1] = 80
    a[0, 1, 1000] = np.nan
    b = np.zeros_like(a)
    diff = check.maxima(a, b, 12)
    assert diff["1024"][1] is None
    assert [max(x for x in diff[k] if x is not None) for k in check.WINDOWS] == [1, 4, 80]
    assert diff["H"][0] == 0 and diff["64"][0] == 2
    assert [diff[k][MEDIAN] for k in check.WINDOWS] == [1, 1, 6]
    assert [diff[k][-1] for k in check.WINDOWS] == [0, 4, 80]


def test_quality_uses_nine_deciles_holdout_and_seasonal_naive_history():
    forecast = np.full((1, len(LEVELS), 1024), 900, dtype="f4")
    # Nine deciles forecast [1, 4] against [2, 2]. Mean over the deciles
    # gives WQL = (1 + 2)/4. Context seasonal differences are [2, 4].
    forecast[0, check.DECILE_ROWS, :2] = [1, 4]
    history = np.array([1, 10, 3, 14], dtype="f4")
    target = np.array([2, 2], dtype="f4")
    assert check.quality(forecast, history, target, 2) == pytest.approx(dict(wql=0.75, mase=0.5))
    # Isolate the asymmetric coefficient of the first decile.
    forecast[0, LEVELS.index(0.1), 0] -= 1
    assert check.quality(forecast, history, target, 2)["wql"] == pytest.approx(0.75 + .2 / 36)


def metric_row(actual=1):
    windows = {k: np.zeros(len(LEVELS)) for k in check.WINDOWS}
    return dict(source=dict(wql=1, mase=1), actual=dict(wql=actual, mase=999),
                end_to_end_scaled={k: v.copy() for k, v in windows.items() if k != "64"},
                noise=windows, head_difference={k: v.copy() for k, v in windows.items()})


def test_head_threshold_is_per_channel_and_the_distant_tail_is_descriptive():
    row = metric_row()
    row["noise"]["64"][0] = .002
    row["head_difference"]["64"][0] = .006
    row["head_difference"]["H"][1] = .001
    row["head_difference"]["1024"][-1] = 800
    assert check.summarize({"a": row}, "f32")["passed"]
    for window in ("H", "64"):
        row["head_difference"][window][1] = .00101
        assert not check.summarize({"a": row}, "f32")["passed"]
        row["head_difference"][window][1] = .001
    row["head_difference"]["64"][1] = np.nan
    assert not check.summarize({"a": row}, "f32")["passed"]


@pytest.mark.parametrize(("variant", "scores", "passes"), [
    ("f32", [1, 1.02], True), ("f32", [1, 1.021], False), ("f32", [.97, 1], False),
    ("int8", [1.15, .95], True), ("int8", [1.151, .90], False),
    ("int8", [1.051, 1.051], False), ("int8", [.949, .949], True),
])
def test_relative_wql_rules(variant, scores, passes):
    rows = {i: metric_row(wql) for i, wql in enumerate(scores)}
    if variant == "int8":
        rows[0]["head_difference"]["64"][MEDIAN] = 5.4
    assert check.summarize(rows, variant)["passed"] is passes


@pytest.fixture
def signed_capture(tmp_path, request):
    scale = getattr(request, "param", 1)
    name, history, target = "sample", np.array([1, 2, 4], "f4"), np.array([3], "f4")
    context = np.pad(history, (CONTEXT - len(history), 0), constant_values=np.nan)
    future = np.zeros((64, 48), "f4")
    future[:, :16] = np.arange(1024).reshape(64, 16) / 8192
    head = np.zeros((64, len(LEVELS) * 16), "f4")
    stats = np.array([20, scale], "f4")
    for i, sign in enumerate([1, -1]):
        np.savez(tmp_path / f"{name}.{i}.npz", context=sign * context, future=future,
                 patches=np.array([100 + i], "f4"), stats=np.array([sign * 20, scale], "f4"),
                 head=head, head_one=head)
    source = combine(history, [decode(head, stats), decode(head, np.array([-20, scale], "f4"))])
    for threads in (1, 8):
        np.save(tmp_path / f"{name}.source-{threads}.npy", source)
    (tmp_path / f"{name}.json").write_text(json.dumps(dict(horizon=1, calls=2, levels=LEVELS)))
    return name, history, target, head


def test_same_call_replays_both_recorded_inputs_and_scores_the_raw_head(tmp_path, signed_capture):
    name, history, target, head = signed_capture
    lite = Mock()
    lite.get_input_details.return_value = [dict(index=7, name="patches")]
    lite.get_output_details.return_value = [dict(index=8)]
    minus = head.copy()
    minus[0, -16] = .25
    lite.get_tensor.side_effect = [head, head, head, minus]
    row = check.measure_series(lite, tmp_path, name, history, target, 1)
    assert [(idx, float(x[0])) for ((idx, x), _) in lite.set_tensor.call_args_list[-2:]] == [(7, 100), (7, 101)]
    assert row["head_difference"]["H"][-1] == .25 and max(row["noise"]["H"]) == 0
    assert row["source"]["wql"] == pytest.approx(row["source_host"]["wql"])
    assert row["decoded_difference_H"][0] > 0


def test_phone_scores_signed_raw_dumps(tmp_path, signed_capture, monkeypatch):
    name, history, target, head = signed_capture
    monkeypatch.setattr(phone_check, "fixtures", lambda: [(name, history, target, 1)])
    ids = phone_check.write_fixtures(tmp_path, tmp_path / "fx", {"patches": [1]})
    assert ids == {(name, 0): "000", (name, 1): "001"}
    for i in (0, 1):
        assert (tmp_path / "fx" / f"{i:03d}_patches.f32").read_bytes() == np.array([100 + i], "<f4").tobytes()

    dumps = tmp_path / "out"
    (dumps / "model0").mkdir(parents=True)
    head.tofile(dumps / "model0/000.f32")
    mirrored = dumps / "model0/001.f32"
    head.tofile(mirrored)

    def score(variant):
        return phone_check.score_dumps(tmp_path, dumps, ids, head.shape, variant)

    assert score("f32")["passed"]
    # One tail channel in the mirrored pass misses the raw limit but leaves decile WQL intact.
    head[0, -16] = .25
    head.tofile(mirrored)
    assert not score("f32")["passed"]
    assert score("int8")["passed"]
    # Moving the mirrored median changes the combined forecast on the holdout.
    head[0, MEDIAN * 16] = -4
    head.tofile(mirrored)
    assert not score("int8")["passed"]
    with mirrored.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="expected .* bytes"):
        score("f32")


def test_missing_context_and_constant_scale():
    missing, stats = prepare([np.nan] * 17)
    assert stats == (0, 1)
    assert np.isfinite(missing["frame"]).all()
    assert np.all(missing["patches"][:, 16:] == 0)
    const, stats = prepare([np.nan, 7, 7])
    assert stats == (7, np.float32(1e-5))
    assert const["patches"][-1, -3:].tolist() == [0, 1, 1]
    assert np.all(const["patches"][:, 16:32] == 0)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("model", route.PINS)
def test_build_only_writes_replayable_lock_and_retires_prior_check(tmp_path, reuse, model):
    source = tmp_path / "source"
    source.mkdir()
    rows = []
    for name, digest in zip(route.FILES, route.PINS[model][1:], strict=True):
        rows.append(dict(path=name, sha256=digest))
    out = tmp_path / "out"
    stale = out / "check/compare.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("old comparison")
    (stale.parent / "old.forecast.npy").touch()
    args = SimpleNamespace(model=model, recipe="int8", recipe_given=False, build_only=True, check=False,
                           reference=None, check_script=None, source_check=False, smoke=False)
    revision = route.PINS[model][0]
    report = dict(revision=revision, decisions={}, output_dir=str(out))

    def export(argv, **kwargs):
        assert Path(argv[1]).name == "export.py"
        Path(argv[3]).write_bytes(argv[4].encode())

    pins = route.GRAPH_SHA256[model].copy()
    (out / "forecast-int8.tflite").touch()
    if reuse:
        for variant in pins:
            graph = out / route.GRAPH_FILES[variant]
            graph.write_bytes(variant.encode())
            pins[variant] = convert.sha256_file(graph)
    else:
        (out / "forecast-f32.tflite").write_bytes(b"old incorrect graph")
    with (patch.dict(route.GRAPH_SHA256, {model: pins}),
          patch.object(convert, "download_source", return_value=(source, set())),
          patch.object(convert, "verify_source", return_value=rows),
          patch.object(convert, "toolchain_info", return_value={}),
          patch.object(convert, "converter_info", return_value={}),
          patch.object(route.subprocess, "run", side_effect=export) as calls):
        assert route.run(convert, args, report, None, out, route.FILES) == 0
    assert calls.call_count == (0 if reuse else len(pins))
    assert not stale.parent.exists()
    lock = json.loads(Path(report["lock"]).read_text())
    assert lock["task"] == "forecast" and lock["source"]["files"] == rows
    replay = [model, "--revision", revision, "--task", "forecast", "--recipe", "int8"]
    assert verify_lock.conversion_args(lock["command"]) == replay
    chosen = "int8" if model == MODEL else "int8-block"
    assert lock["recipe"]["graphs"] == {"forecast-f32.tflite": "f32", "forecast-int8.tflite": chosen}
    expected = {"forecast-f32.tflite", "forecast-int8.tflite"}
    assert set(lock["artifacts"]) == expected == {f.name for f in out.glob("*.tflite")}
    for name, identity in lock["artifacts"].items():
        path = out / name
        assert identity == {"size": path.stat().st_size, "sha256": convert.sha256_file(path)}


@pytest.mark.parametrize("changed", [None, "forecast-f32.tflite", "forecast-int8.tflite"])
def test_verify_checks_both_graphs(tmp_path, changed):
    revision = route.PINS[MODEL][0]
    artifacts = {f"forecast-{kind}.tflite": dict(size=3, sha256=kind) for kind in ("f32", "int8")}
    lock = dict(task="forecast", artifacts=artifacts, source=dict(repo=MODEL, revision=revision),
                command=convert.lock_command(MODEL, revision, "forecast", "int8"), toolchain={},
                converter=dict(sha256="converter"), recipe=dict(id="int8"))
    path = tmp_path / "chronos-3-base.lock.json"
    path.write_text(json.dumps(lock))

    def rebuild(argv):
        out = Path(argv[argv.index("--out") + 1])
        if changed:
            artifacts[changed]["sha256"] = "different"
        (out / path.name).write_text(json.dumps(lock))
        return SimpleNamespace(returncode=0)

    with (patch.object(sys, "argv", ["verify_lock.py", str(path)]),
          patch.object(convert, "OUT_ROOT", tmp_path),
          patch.object(convert, "toolchain_info", return_value={}),
          patch.object(convert, "converter_info", return_value=lock["converter"]),
          patch.object(verify_lock.subprocess, "run", side_effect=rebuild)):
        assert verify_lock.main() == int(changed is not None)


@pytest.mark.parametrize("explicit", [False, True])
def test_forecast_dispatch_at_another_id(tmp_path, capsys, explicit):
    info = SimpleNamespace(sha=route.PINS[MODEL][0], last_modified=datetime.now(timezone.utc), siblings=[])
    argv = ["convert.py", "other/chronos-3-base", "--check", "--out", str(tmp_path)]
    if explicit:
        argv += ["--task", "forecast"]
    with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=json.dumps(CONFIG)), pytest.raises(SystemExit)):
        convert.main()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    if explicit:
        assert report["status"] == "refused"
        assert f"{MODEL} --revision {route.PINS[MODEL][0]}" in report["refusal"]["action"]
    else:
        assert "Continuing with standard model dispatch" in capsys.readouterr().out
        assert report["decisions"]["task"] == "text"


@pytest.mark.parametrize("substitute", [False, True])
def test_incomplete_fixture_csv_refused(tmp_path, substitute):
    from chronos3_work.fixtures import reference
    csv = tmp_path / "series.csv"
    names = set(reference.PERIOD) - {"nottem"}
    if substitute:
        names.add("other")
    csv.write_text("series,value\n" + "".join(f"{name},1\n" for name in sorted(names)))
    script = tmp_path / "reference.py"
    script.write_bytes(Path(reference.__file__).read_bytes())
    result = subprocess.run([sys.executable, script, tmp_path, tmp_path / "out"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "missing ['nottem']" in result.stderr


@pytest.mark.parametrize("history", [[-1e20, 1e20], [100000000, 100000008],
                                     [3e38, 3e38, -3e38]])
def test_host_statistics_against_source(history):
    import torch
    pytest.importorskip("chronos", reason="source parity uses chronos-forecasting==3.0.0")
    from chronos.chronos3.layers import InstanceNorm
    from chronos.chronos3.text_layers import context_scale_features

    x = torch.tensor([history], dtype=torch.float32)
    normalized, stats = InstanceNorm(use_arcsinh=True)(x)
    features = context_scale_features(x, stats.scale.clamp_min(1e-3))
    with np.errstate(over="ignore", invalid="ignore"):
        tensors, host_stats = prepare(history)
    np.testing.assert_array_equal(host_stats, [stats.loc.item(), stats.scale.item()])
    patches = tensors["patches"][-1]
    np.testing.assert_allclose(patches[32-len(history):32], normalized[0].numpy(), rtol=1e-6)
    assert (patches[16:32-len(history)] == 0).all()
    np.testing.assert_array_equal(patches[-len(history):], 1)
    np.testing.assert_allclose(tensors["frame"][:, 4:], features.numpy(), rtol=1e-6)


@pytest.mark.parametrize("variant", ["f32", "int8"])
def test_nonfinite_distant_raw_channel_rejected(variant):
    row = metric_row()
    row["head_difference"]["1024"][-1] = np.nan
    assert not check.summarize({"series": row}, variant)["passed"]


def test_nonfinite_distant_forecast_rejected():
    forecast = np.zeros((1, len(LEVELS), 1024), "f4")
    forecast[0, -1, -1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        check.quality(forecast, np.array([1, 2]), np.array([3]), 1)


@pytest.mark.parametrize("sign", [0, 1])
def test_predict_checks_each_signed_head_before_combining(sign):
    from chronos3_work.forecast import predict
    # Negative infinity in an increment becomes zero after softplus.
    heads = np.zeros((2, 64, len(LEVELS) * 16), "f4")
    heads[sign, -1, -1] = -np.inf
    lite = Mock()
    lite.get_input_details.return_value = []
    lite.get_output_details.return_value = [dict(index=1)]
    lite.get_tensor.side_effect = heads
    with pytest.raises(ValueError, match="finite"):
        predict(lite, [1, 2, 4])


@pytest.mark.parametrize("signed_capture", [2], indirect=True)
def test_end_to_end_forecast_decides_quality(tmp_path, signed_capture):
    name, history, target, head = signed_capture
    lite = Mock()
    lite.get_input_details.return_value = [dict(index=0, name="patches")]
    lite.get_output_details.return_value = [dict(index=1)]
    lite.get_tensor.return_value = head
    target = np.array([20], dtype=np.float32)
    row = check.measure_series(lite, tmp_path, name, history, target, 1)
    # Identical raw heads when replayed, but real host preprocessing uses this
    # history's statistics. Captured source stats in this fixture are different.
    assert max(row["head_difference"]["1024"]) == 0
    assert lite.invoke.call_count == 4
    assert row["actual"]["wql"] != row["source"]["wql"]
    assert max(row["end_to_end_scaled"]["H"]) > 1e-3
    assert not check.summarize({name: row}, "f32")["passed"]
    assert row["actual"]["wql"] > row["source"]["wql"] * 1.15
    assert not check.summarize({name: row}, "int8")["passed"]
    # Source scale is two, while the host recomputes its scale from history.
    from chronos3_work.forecast import predict
    absolute = np.abs(predict(lite, history) - np.load(tmp_path / f"{name}.source-8.npy"))[0]
    for window, n in (("H", 1), ("1024", 1024)):
        np.testing.assert_allclose(row["end_to_end_scaled"][window], absolute[:, :n].max(axis=1) / 2)


def test_end_to_end_limit_applies_to_each_quantile_only_over_holdout():
    row = metric_row()
    row["end_to_end_scaled"]["1024"][-1] = 500
    row["end_to_end_scaled"]["H"][-1] = 1e-3
    assert check.summarize({"series": row}, "f32")["passed"]
    row["end_to_end_scaled"]["H"][-1] = 1.001e-3
    assert not check.summarize({"series": row}, "f32")["passed"]
    assert check.summarize({"series": row}, "int8")["passed"]


def test_documented_forecast_horizon_and_cpu_runtime():
    guide = (ROOT / "docs/chronos3.md").read_text()
    assert "first H steps of the default 1,024-step forecast" in guide
    assert "XNNPACK" not in guide


def test_documented_pixel_results():
    guide = (ROOT / "docs/chronos3.md").read_text()
    for measurement in ("Pixel 11 Pro", "2.3.2", "+4.88924%", "+5.27107%", "status 3", "Run it on the CPU"):
        assert measurement in guide


def test_signed_decoded_overflow_rejected_before_clipping():
    head = np.zeros((64, len(LEVELS) * 16), "f4")
    head[-1, MEDIAN * 16 + 15] = -1000
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite"):
        decode(head, (0, 1))


def test_observation_mask_preserves_an_observed_arithmetic_nan(monkeypatch):
    original = np.arcsinh

    def arithmetic_nan(values):
        result = original(values)
        if result.ndim:
            result.flat[-1] = np.nan
        return result

    monkeypatch.setattr(np, "arcsinh", arithmetic_nan)
    tensors, _ = prepare([np.nan, 1, 2])
    patch = tensors["patches"][-1]
    np.testing.assert_array_equal(patch[-3:], [0, 1, 1])
    assert patch[29] == 0 and np.isnan(patch[31])

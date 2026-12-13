"""The tagger is selected before text tokenization and keeps its fixed spatial layout."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import pytest
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import pixai_route
from pixai_work import check
from pixai_work.export import TT, ViTDet, add_tensor


def config():
    return {"model_type": "cls_vitdet", "architectures": ["ViTDetCls"],
            "custom_pipelines": {"tagger": {"impl": "tagger_pipeline.TaggerPipeline"}}}


def test_detect_tagger():
    assert pixai_route.supports(config())
    for key in config():
        other = config()
        del other[key]
        assert not pixai_route.supports(other)
    assert not pixai_route.supports({"model_type": "qwen3_5", "vision_config": {"depth": 32}})


@pytest.mark.parametrize("pipelines", [None, {}, {"tagger": None}, {"tagger": {}}])
def test_missing_pipeline(pipelines):
    assert not pixai_route.supports(dict(config(), custom_pipelines=pipelines))


def test_automatic_command_dispatch(tmp_path):
    import convert

    info = SimpleNamespace(sha=pixai_route.REVISION, last_modified=datetime.now(timezone.utc),
                           siblings=[])
    args = ["convert.py", pixai_route.MODEL, "--check", "--out", str(tmp_path)]
    with (patch.object(sys, "argv", args), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=json.dumps(config())),
          patch.object(pixai_route, "run", return_value=0) as run,
          pytest.raises(SystemExit) as stop):
        convert.main()
    assert stop.value.code == 0
    run.assert_called_once()
    assert run.call_args.args[5] == config()


@pytest.mark.parametrize(("key", "wrong"), [("img_size", 1024), ("window_size", 14),
                                           ("global_att_blocks", []), ("num_classes", 1000)])
def test_reject_wrong_fixed_dimensions(key, wrong):
    dims = {"img_size": 1008, "in_chans": 3, "patch_size": 14, "embed_dim": 1024,
            "depth": 32, "num_heads": 16, "global_att_blocks": [7, 15, 23, 31],
            "window_size": 24, "num_classes": 30877}
    dims[key] = wrong
    with pytest.raises(ValueError, match=key):
        pixai_route.validate_config(dims)


def test_window_order_and_inverse(tmp_path):
    graph = ViTDet({})
    image = add_tensor(graph.model, graph.sg, "grid", TT.FLOAT32, (1, 1, 5184, 1))
    partition = graph.windows(image)
    inverse = graph.windows(partition, inverse=True)
    graph.sg.inputs = [image]
    graph.sg.outputs = [partition, inverse]
    with pytest.raises(ValueError, match="window partition input"):
        graph.windows(partition)
    assert max(len(t.shape) for t in graph.sg.tensors) == 4
    path = tmp_path / "windows.tflite"
    graph.write(path)
    it = Interpreter(model_path=str(path), num_threads=1)
    it.allocate_tensors()
    pixels = np.arange(72 * 72, dtype=np.float32).reshape(72, 72)
    it.set_tensor(image, pixels.reshape(1, 1, 5184, 1))
    it.invoke()
    expected = pixels.reshape(3, 24, 3, 24).transpose(0, 2, 1, 3)
    np.testing.assert_array_equal(it.get_tensor(partition).reshape(expected.shape), expected)
    np.testing.assert_array_equal(it.get_tensor(inverse).reshape(72, 72), pixels)


def test_checkpoint_shape_guard():
    class Weights:
        def get_tensor(self, name):
            return np.zeros((3, 2), np.float32)

    with pytest.raises(ValueError, match="proj.weight: expected"):
        ViTDet(Weights()).weight("proj.weight", (2, 3))


@pytest.mark.parametrize("task", [[], ["--task", "image-tagger"]])
def test_fork_reaches_existing_dispatch(tmp_path, capsys, task):
    import convert

    info = SimpleNamespace(sha=pixai_route.REVISION, last_modified=datetime.now(timezone.utc), siblings=[])
    argv = ["convert.py", "another-owner/pixai-tagger-v1.0", "--check", "--out", str(tmp_path), *task]
    with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=json.dumps(config())),
          patch.object(pixai_route, "run") as run, pytest.raises(SystemExit)):
        convert.main()
    run.assert_not_called()
    assert "Continuing with standard model dispatch" in capsys.readouterr().out
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["decisions"]["task"] == "text"


def test_local_source_requires_both_hashes(tmp_path, monkeypatch):
    import convert

    folder = tmp_path / "snapshot"
    folder.mkdir()
    files = {"config.json": json.dumps(config()), "tagger_pipeline.py": "# test pipeline"}
    for name, contents in files.items():
        (folder / name).write_text(contents)
        monkeypatch.setitem(pixai_route.PINNED_FILES, name, hashlib.sha256(contents.encode()).hexdigest())
    argv = ["convert.py", str(folder), "--check", "--out", str(tmp_path / "out")]
    with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info") as hub, patch.object(pixai_route, "run", return_value=0) as run,
          pytest.raises(SystemExit) as stop):
        convert.main()
    hub.assert_not_called()
    assert stop.value.code == 0
    assert run.call_args.kwargs["local_source"] == folder
    for name, contents in files.items():
        (folder / name).write_text("changed")
        assert not pixai_route.pinned_local_source(folder)
        (folder / name).write_text(contents)


def test_mislabelled_int8_file(tmp_path):
    path = tmp_path / "tagger-f32.tflite"
    path.write_bytes(b"int8")
    artifact = {"sha256": hashlib.sha256(b"fp32").hexdigest()}
    lock = {"artifacts": {path.name: artifact}}
    with patch.object(check, "inspect") as inspect:
        with pytest.raises(ValueError, match="SHA-256"):
            check.measure(path, {}, tmp_path, 1, "f32", lock)
        inspect.assert_not_called()
        artifact["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        inspect.return_value = {"ops": {"CONV_2D": 200}, "float32_conv_filters": 0,
                                "direct_int8": {"CONV_2D_direct_int8": 200}}
        with pytest.raises(ValueError, match="expected float32 convolution filters"):
            check.measure(path, {}, tmp_path, 1, "f32", lock)


@pytest.mark.parametrize("logits", [np.array([1.0], np.float64), np.array([np.inf], np.float32),
                                    np.array([-np.inf], np.float32), np.array([np.nan], np.float32)])
def test_raw_logits(logits):
    with pytest.raises(ValueError, match="finite float32 logits"):
        check.score(logits, np.array([1], np.float32), {}, {}, 0.1)


def test_category_and_probability_limits():
    # Losing the only character still passes the overall overlap and Jaccard checks.
    tags = [str(i) for i in range(32)]
    cfg = {"tags": tags, "tags_split": [("general", 20), ("rating", 11), ("character", 1)],
           "category_best_threshold": {"general": 0.4, "rating": 0.4, "character": 0.4}}
    source = {"general": tags[:20], "rating": tags[20:31], "character": tags[31:]}
    ref = np.full(32, 0.5, dtype=np.float32)
    logits = np.zeros_like(ref)
    result = check.score(logits, ref, source, cfg, 1e-4)
    assert result["passed"]
    logits[31] = -1
    result = check.score(logits, ref, source, cfg, 1.0)
    assert result["top20_overlap"] == 20 and result["jaccard"] > 0.9
    assert not result["categories"]["character"]["passed"] and not result["passed"]
    logits[31] = 0
    logits[30] = -1
    result = check.score(logits, ref, source, cfg, 1.0)
    assert result["categories"]["rating"]["jaccard"] > 0.9
    assert not result["categories"]["rating"]["passed"] and not result["passed"]
    logits[30] = 0.01
    assert not check.score(logits, ref, source, cfg, 1e-4)["passed"]
    assert check.score(logits, ref, source, cfg, 0.05)["passed"]
    logits[30] = 0.22
    assert not check.score(logits, ref, source, cfg, 0.05)["passed"]


def test_fixture_payload():
    import runpy

    payload = set(runpy.run_path(str(ROOT / "pypi/build.py"))["PAYLOAD"])
    fixtures = ROOT / "pixai_work/fixtures"
    assert {str(p.relative_to(ROOT)) for p in fixtures.glob("*.png")} <= payload
    assert {"pixai_work/check.py", "pixai_work/fixtures/reference.py", "pixai_work/fixtures/render.py"} <= payload


def test_build_only_replaces_stale_comparison(tmp_path, monkeypatch):
    import convert

    source = tmp_path / "snapshot"
    source.mkdir()
    for name in pixai_route.PINNED_FILES:
        (source / name).write_bytes(name.encode())
        monkeypatch.setitem(pixai_route.PINNED_FILES, name, hashlib.sha256(name.encode()).hexdigest())
    out = tmp_path / "out"
    comparison = out / "check/compare.json"
    comparison.parent.mkdir(parents=True)
    comparison.write_text("stale comparison")
    args = SimpleNamespace(recipe="int8", check_script=None, reference=None, check=False, build_only=True)
    report = {"revision": pixai_route.REVISION, "output_dir": str(out), "decisions": {}}

    def build(argv, **kwargs):
        Path(argv[-1]).write_bytes(Path(argv[1]).name.encode())

    with (patch.object(pixai_route, "validate_config"), patch.object(convert, "toolchain_info", return_value={}),
          patch.object(convert, "converter_info", return_value={}), patch.object(convert, "recipe_sha256", return_value="recipe"),
          patch.object(pixai_route.subprocess, "run", side_effect=build) as steps):
        assert pixai_route.run(convert, args, report, None, out, {}, pixai_route.PINNED_FILES,
                               local_source=source) == 0
    assert steps.call_count == 2 and not comparison.exists()
    lock = json.loads(Path(report["lock"]).read_text())
    assert set(lock["artifacts"]) == {"tagger-f32.tflite", "tagger-int8.tflite", "config.json"}
    for name, identity in lock["artifacts"].items():
        assert identity == {"size": (out / name).stat().st_size, "sha256": convert.sha256_file(out / name)}


def test_supports_rejects_non_object_config():
    import pixai_route
    for cfg in (None, [], "cls_vitdet", 3):
        assert pixai_route.supports(cfg) is False

"""Offline source checks, real LiteRT primitives and Mirage OCR host behavior."""
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import convert
import mirage_route as route
from mirage_work import run, vision
from mirage_work.check import score
from mirage_work.decoder import sinkhorn
from mirage_work.graph import MirageGraph


def invoke(out, *flags):
    argv = [str(ROOT / "scripts" / "convert.py"), route.MODEL, "--out", str(out), *flags]
    with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), pytest.raises(SystemExit) as stop:
        convert.main()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("flags,reason", [
    (["--revision", "main"], "mirage_source"),
    (["--task", "document", "--int4"], "mirage_precision"),
    (["--smoke"], "mirage_check"),
])
def test_refuse_before_network(tmp_path, flags, reason):
    with patch.object(route, "urlopen") as fetch:
        code, report = invoke(tmp_path, *flags)
    fetch.assert_not_called()
    assert code == 2 and report["refusal"]["reason"] == reason


def test_only_card_and_config_in_preflight(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRAGE_SNAPSHOT", str(tmp_path))
    for name in ("config.json", "README.md"):
        (tmp_path / name).write_text(name)
        monkeypatch.setitem(route.HASHES, name, convert.sha256_file(tmp_path / name))
    code, report = invoke(tmp_path, "--check")
    assert code == 0 and report["revision"] == route.PIN and report["recipe"] == "float32"
    assert report["decisions"]["task"] == "document"
    code, report = invoke(tmp_path, "--recipe", "int8")
    assert code == 2 and report["refusal"]["reason"] == "mirage_digest"
    assert "mirage.safetensors" in report["refusal"]["detail"]


def test_only_metadata_bytes_in_cactus_request(tmp_path):
    for valid in (False, True):
        response = BytesIO(b"labels")
        response.headers = {"Content-Range": "bytes 21500480-21611042/21611043"} if valid else {}
        with patch.object(route, "urlopen", return_value=response) as fetch:
            if valid:
                route.fetch(tmp_path, "labels.bin")
            else:
                with pytest.raises(ValueError):
                    route.fetch(tmp_path, "labels.bin")
        request = fetch.call_args.args[0]
        assert request.full_url.endswith(f"/{route.PIN}/mirage.cact")
        assert request.headers == {"Range": "bytes=21500480-21611042"}
    assert (tmp_path / "labels.bin").read_bytes() == b"labels"


def test_mask_and_peak_selection():
    x, masks, size = run.letterbox(Image.new("RGB", (1000, 251), "white"))
    assert x.shape == (1, 512, 512, 3) and size == (512, 129)
    assert np.all(x[:, :129] == 1) and np.all(x[:, 129:] == 0)
    assert masks[-1].sum() == 5*16
    raw = np.full((64, 64, 10), -10, "f")
    raw[4, 3, 1] = 3
    raw[4, 6, 1] = 2
    raw[17, 2, 1] = 4  # outside the valid canvas
    raw[..., 4:6] = [18, 2]
    raw[..., 8:] = .5
    # The lower-scoring peak overlaps the first by more than half.
    (box, cell), = run.proposals(raw, size, 1)
    assert cell == (4, 3)
    np.testing.assert_array_equal(box, np.array([0., 3.5, 12.5, 5.5])/64)


def test_ctc_spans_overlapping_windows():
    image = Image.new("RGB", (600, 48))
    windows = list(run.windows(image, [0, 0, 1000, 1000]))
    assert [s for _, s in windows] == [slice(0, 68), slice(12, 68), slice(12, 38)]
    frames = np.zeros((3, 80), int)
    frames[0, 67:] = 1
    frames[1, :13] = 1
    frames[1, 14:16] = 1
    frames[2, 37:] = 2
    labels = np.concatenate([path[keep] for path, (_, keep) in zip(frames, windows)])
    assert len(labels) == 150 and run.ctc(labels, "ab") == "aab"


def test_slot_layout_and_engram_hash():
    box = np.array([.11, .11, .12, .12])
    pool, fourier, indices, active = run.slot_inputs(np.ones(256), [], [(box, (2, 7))])
    assert np.flatnonzero(active).tolist() == [64] and indices[64] == 135
    assert pool[64, 17] == 1 and pool.sum() == 1
    np.testing.assert_allclose(fourier[64, 0], np.sin(.11 * np.pi), atol=1e-6)
    assert run.engram_indices([2]) == [None]*4
    assert run.engram_indices([2, 8192, 6]) == [14708, 8941, 3058, 2419]


def test_band_matmul_matches_zero_padded_taps(tmp_path):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(3, 512)).astype("f")
    weights = {"p/hconv_norm/scale": np.zeros(512), "p/hconv/gate_bias": np.zeros(512)}
    for name in ("gate", "value", "out"):
        weights["p/hconv/" + name + "_conv"] = rng.normal(0, .1, size=(512, 65)).astype("f")
    g = MirageGraph(weights)
    path = tmp_path / "hconv.tflite"
    w = vision.walsh()
    y = vision.hconv(g, g.input("x", x.shape), "p", g.const(w))
    g.write(path, y)
    actual, = run.Graph(path, 1)(x)

    def band(z, name):
        patches = np.lib.stride_tricks.sliding_window_view(np.pad(z, ((0, 0), (32, 32))), 65, axis=-1)
        return (patches * weights["p/hconv/" + name + "_conv"]).sum(-1)

    z = (x / np.sqrt((x*x).mean(-1, keepdims=True)+1e-6)) @ w
    gate = band(z, "gate")
    gelu = .5*gate*(1 + np.tanh(np.sqrt(2/np.pi)*(gate + .044715*gate**3)))
    np.testing.assert_allclose(actual, band(gelu * band(z, "value"), "out") @ w, atol=1e-5)


def test_lane_normalization(tmp_path):
    x = np.random.default_rng(7).normal(size=(4, 4)).astype("f")
    g = MirageGraph({})
    path = tmp_path / "lanes.tflite"
    g.write(path, sinkhorn(g, g.input("x", x.shape)))
    result, = run.Graph(path, 1)(x)
    expected = np.exp(x)
    for _ in range(20):
        expected /= expected.sum(1, keepdims=True)
        expected /= expected.sum(0, keepdims=True)
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_score_separates_geometry_from_transcription():
    ref = dict(lines=[dict(box=[0, 0, 10, 10], string="abc"), dict(box=[20, 20, 30, 30], string="d")],
               eos=True, ids=[1])
    flipped = score(ref, dict(ref, lines=ref["lines"][::-1]))
    assert flipped["box_iou"] == 1 and not flipped["exact"] and flipped["cer"] > 0
    assert score(ref, dict(ref, lines=ref["lines"][:1]))["box_iou"] == .5
    changed = dict(ref, lines=[dict(ref["lines"][0], string="Abc"), ref["lines"][1]])
    assert score(ref, changed)["cer"] == .2

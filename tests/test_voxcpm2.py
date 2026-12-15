"""VoxCPM2 route and numerical checks using only local synthetic data."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import voxcpm2_route as route

from tts.voxcpm2.graph import Graph, quantize
from tts.voxcpm2.speak import Graph as Runtime
from tts.voxcpm2.speak import History, Runner, tokenize


def test_pins_and_dispatch():
    pins = json.loads((route.WORK / "sources.json").read_text())
    assert pins["model"]["revision"] == route.REVISION
    assert pins["model"]["repo"] == route.MODEL
    assert pins["whisper"]["revision"] == "e8727524f962ee844a7319d92be39ac1bd25655a"
    assert all(
        len(h) == 64 and not name.endswith(".py") for pin in pins.values() for name, h in pin["files"].items()
    )
    assert not route.selected(route.MODEL, "text")
    assert not route.selected("openbmb/VoxCPM", "tts")


@pytest.mark.parametrize(
    "options,code",
    [
        ([], 0),
        (["--task", "tts", "--recipe", "float32"], 0),
        (["--recipe", "int8"], 0),
        (["--int4"], 0),
        (["--voice", "test"], 2),
        (["--revision", "main"], 2),
        (["--recipe", "gpu"], 2),
    ],
)
def test_offline_cli(tmp_path, options, code):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/convert.py"),
            route.MODEL,
            "--check",
            "--out",
            str(tmp_path),
            *options,
        ],
        env=dict(os.environ, HF_HOME=str(tmp_path), HF_HUB_OFFLINE="1"),
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == code, result.stderr
    report = json.loads((tmp_path / "convert_report.json").read_text())
    if code == 0:
        assert report["status"] == "accepted"
        assert report["revision"] == route.REVISION
        assert report["decisions"]["voice"] == "default"
        if not options:
            assert report["recipe"] == "float32"
    else:
        assert report["status"] == "refused"


def test_cache_append_and_mask():
    h = History(3)

    def shard(row, cache, mask):
        np.testing.assert_array_equal(mask.ravel(), [0] * h.pos + [-1e4] * (2 - h.pos) + [0])
        for i in range(h.pos):
            np.testing.assert_array_equal(cache[:, i], i + 1)
        return {"hidden": row + 1, "kv": np.full((16, 1, 128), h.pos + 1)}

    for _ in range(3):
        assert h.apply([shard], 0, 7) == 1
        h.advance()
    assert not h.cache[:7].any()
    with pytest.raises(ValueError):
        h.advance()


def test_vae_zero_once_and_carry():
    r = Runner.__new__(Runner)
    r.cfg = {"state_size": 1}
    r.vae = lambda frame, state: {"next_state": state + frame.sum(), "pcm": state}
    for _ in range(2):
        np.testing.assert_array_equal(np.concatenate(list(r.decode(np.arange(1, 5)))), [0, 1, 3, 6])


def test_diffusion_identity_step_and_feedback():
    r = Runner.__new__(Runner)
    r.noise = np.zeros((1, 1, 4, 64), np.float32)
    r.schedule = np.ones((9, 1025), np.float32)
    r.diffusion = lambda x, dt, **unused: {"next_x": x + dt}
    np.testing.assert_array_equal(r.diffuse(None, None, 0)[:, 0, 0], np.arange(10))


def test_tokenizer_without_bos():
    t = SimpleNamespace(
        encode=lambda text, add_special_tokens: SimpleNamespace(
            tokens=["hello", "▁世界"] if not add_special_tokens else ["<s>"]
        ),
        token_to_id={"hello": 2, "世界": 3, "世": 4, "界": 5}.get,
    )
    assert tokenize(t, "hello 世界") == [2, 4, 5, 101]
    with pytest.raises(ValueError):
        tokenize(t, " ")


@pytest.mark.parametrize("bits,tolerance", [(None, 1e-5), (8, 0.03), (4, 0.17)])
def test_linear_round_trip(tmp_path, bits, tolerance):
    rng = np.random.default_rng(9)
    w = rng.standard_normal((64, 128), dtype=np.float32)
    x = rng.standard_normal((1, 128), dtype=np.float32)
    g = Graph()
    y = g.linear(g.input("x", 1, 128), w, bits=bits)
    path = tmp_path / "layer.tflite"
    g.write(path, y=y)
    result = Runtime(path, 1)(x=x)["y"]
    expected = x @ w.T
    assert np.linalg.norm(expected - result) < tolerance * np.linalg.norm(expected)


def test_int4_blocks():
    q, s = quantize(np.array([[7, -7] * 16 + [0] * 32], np.float32), 4)
    assert q.view(np.uint8)[0, 0] == 0x97
    np.testing.assert_array_equal(s, [1, 2**-14])


def test_gate():
    row = {
        "text": "a",
        "patches": 5,
        "ref_patches": 4,
        "snr_db": -2.0,
        "codec_snr_db": 90.0,
        "rtf": 1.0,
        "forced": {"overlap": 4, "step_cosine": [1.0] * 10},
        "free": {"step_cosine": [0.8] * 10},
    }
    scores = {"text": "a", "words": 1, "reference_errors": 0, "litert_errors": 0}

    def passed(recipe):
        return route.passed(recipe, {"rows": [row]}, {"rows": [scores]}, ["a"])

    assert passed("float32")
    row["forced"]["step_cosine"][5] = 0.95
    assert not passed("float32")
    assert passed("int4")
    scores["litert_errors"] = 1
    assert not passed("int8")
    scores["litert_errors"] = 0
    row["codec_snr_db"] = float("nan")
    assert not passed("int4")


def test_webgpu_expansion_matches_stored_int4(tmp_path):
    from tts.voxcpm2.expand_int4 import expand

    rng = np.random.default_rng(13)
    w = rng.standard_normal((64, 128), dtype=np.float32)
    g = Graph()
    y = g.linear(g.input("x", 2, 128), w, bits=4)
    source, dest = tmp_path / "q.tflite", tmp_path / "f.tflite"
    g.write(source, y=y)
    expand(source, dest)
    scale = (np.abs(w.reshape(-1, 32)).max(axis=1) / 7).astype(np.float16)
    scales = np.repeat(scale.astype(np.float32), 32).reshape(w.shape)
    x = rng.standard_normal((2, 128), dtype=np.float32)
    expected = x @ (np.rint(w / scales) * scales).T
    np.testing.assert_allclose(Runtime(dest, 1)(x=x)["y"], expected, atol=2e-5)


@pytest.mark.parametrize("stride", [2, 5, 6, 8])
def test_upsample_across_chunk_boundary(tmp_path, stride):
    import torch

    from tts.voxcpm2.vae import upsample

    rng = np.random.default_rng(11)
    w = rng.standard_normal((8, 4, stride * 2), dtype=np.float32)
    b = rng.standard_normal(4, dtype=np.float32)
    rows = rng.standard_normal((1, 1, 8, 8), dtype=np.float32)
    g = Graph()
    x = g.input("x", 1, 1, 4, 8)
    tail = g.input("state", 1, 1, 1, 8)
    full = g.cat(2, tail, x)
    y = upsample(g, x, full, w, b)
    path = tmp_path / "upsample.tflite"
    g.write(path, y=y, state_out=g.cut(full, 2, 4, 1))
    vm = Runtime(path, 1)
    first = vm(x=rows[:, :, :4], state=np.zeros((1, 1, 1, 8), np.float32))
    second = vm(x=rows[:, :, 4:], state=first["state_out"])
    result = np.concatenate((first["y"], second["y"]), axis=2)
    expected = torch.nn.functional.conv_transpose1d(
        torch.from_numpy(rows[:, 0]).transpose(1, 2), torch.from_numpy(w), torch.from_numpy(b), stride=stride
    )
    np.testing.assert_allclose(result[:, 0], expected[:, :, :-stride].transpose(1, 2).numpy(), atol=3e-6)


def test_grouped_attention_against_torch(tmp_path):
    import torch

    from tts.voxcpm2.export import Transformer

    gen = torch.Generator().manual_seed(37)
    weights = {
        f"{name}_proj.weight": torch.randn(shape, generator=gen) * 0.03
        for name, shape in zip("qkvo", [(2048, 16), (256, 16), (256, 16), (16, 2048)])
    }
    x = torch.randn((2, 5, 16), generator=gen)
    g = Transformer(weights)
    y = g.attention(g.input("x", *x.shape), "", None, None)
    path = tmp_path / "attention.tflite"
    g.write(path, y=y)
    q, k, v = [
        (x @ weights[f"{name}_proj.weight"].T).reshape(2, 5, -1, 128).transpose(1, 2) for name in "qkv"
    ]
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    expected = expected.transpose(1, 2).reshape(2, 5, -1) @ weights["o_proj.weight"].T
    np.testing.assert_allclose(Runtime(path, 1)(x=x.numpy())["y"], expected.numpy(), atol=1e-6)


def test_snr_penalizes_extra_or_missing_samples():
    from tts.voxcpm2.compare import snr

    assert snr(np.ones(2), np.ones(1)) == pytest.approx(10 * np.log10(2))
    assert snr(np.ones(2), np.ones(4)) == pytest.approx(0)
    with pytest.raises(ValueError):
        snr(np.ones(2), np.array([1.0, np.nan]))

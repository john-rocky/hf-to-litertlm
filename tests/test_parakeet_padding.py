"""Small Parakeet TDT export checks. No pretrained weights or audio files."""
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import ParakeetEncoderConfig, ParakeetForTDT, ParakeetTDTConfig
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder

from asr.export_parakeet_tdt import Decode, Encode, nemo_local_forward


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield


def small_config():
    return ParakeetEncoderConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                                intermediate_size=32, subsampling_conv_channels=4, num_mel_bins=8)


@torch.no_grad()
def test_empty_window_attention_is_finite_before_output_mask():
    cfg = small_config()
    cfg._attn_implementation = "eager"
    encoder = ParakeetEncoder(cfg).eval()
    seen = []

    def check_attention(module, args, kwargs, out):
        seen.append((kwargs.get("attention_mask"), out[0]))

    encoder.layers[0].self_attn.register_forward_hook(check_attention, with_kwargs=True)
    y = Encode(SimpleNamespace(encoder=encoder))(torch.zeros(1, 8, 32))
    (mask, attention), = seen
    assert torch.isfinite(attention).all()
    assert mask is not None and mask.sum(-1).eq(1).all()
    assert y.count_nonzero() == 0


@torch.no_grad()
def test_zero_tail_preserves_internal_gap():
    enc = Encode(SimpleNamespace(encoder=ParakeetEncoder(small_config()).eval()))
    x = torch.zeros(1, 8, 32)
    x[:, 0, 0] = x[:, 1, 16] = 1
    y = enc(x)
    assert y.ne(0).any(dim=1).tolist() == [[True, True, True, False]]
    torch.testing.assert_close(y[:, :, :3], enc(x[:, :, :17]))


@pytest.mark.parametrize("global_tokens", [0, 1])
@torch.no_grad()
def test_local_padding_matches_unpadded_window(global_tokens):
    cfg = small_config()
    cfg.nemo_local_attention = dict(context=[16, 16], global_tokens=global_tokens)
    encoder = ParakeetEncoder(cfg).eval()
    attn = encoder.layers[0].self_attn
    attn.forward = MethodType(nemo_local_forward, attn)
    x = torch.randn(1, 8, 16)
    expected = encoder(input_features=x.transpose(1, 2)).last_hidden_state.transpose(1, 2)
    y = Encode(SimpleNamespace(encoder=encoder))(torch.nn.functional.pad(x, (0, 16)))
    torch.testing.assert_close(y[:, :, :2], expected)
    assert y[:, :, 2:].count_nonzero() == 0


@pytest.mark.parametrize("slots", [1, 4])
@torch.no_grad()
def test_only_zero_encoder_frames_force_blank(slots):
    cfg = ParakeetTDTConfig(encoder_config=small_config(), decoder_hidden_size=8, num_decoder_layers=1,
                            vocab_size=6, blank_token_id=5)
    model = ParakeetForTDT(cfg).eval()
    model.joint.head.weight.zero_()
    model.joint.head.bias.zero_()
    model.joint.head.bias[1] = 2
    model.joint.head.bias[-2] = 3
    x = torch.zeros(1, 16, 2)
    x[0, 0, 0] = 1e-6
    state = torch.zeros(1, 1, 8)
    lp, h, c = Decode(model)(x, torch.zeros(1, slots, dtype=torch.int32), state, state)
    assert all(torch.isfinite(v).all() for v in (lp, h, c))
    assert lp[0, :, :, :6].argmax(-1).tolist() == [[1] * slots, [5] * slots]
    assert (lp[..., 6:].argmax(-1) == 3).all()


def test_window_override_is_revision_specific(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import asr_route

    monkeypatch.setattr(asr_route, "side_env", lambda cmd: ["uv"])
    cv = Mock()
    cv.hub_text.return_value = '{"model_type": "parakeet_tdt"}'
    files = ("config.json", "model.safetensors", "tokenizer.json")
    cv.pick_source_files.return_value = list(files)
    info = SimpleNamespace(siblings=[SimpleNamespace(rfilename=f) for f in files])
    pin = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
    model = "nvidia/parakeet-tdt-0.6b-v3"
    for repo, rev, seconds in [(model, pin, 17), (model, "a" * 40, 5), ("test/other", pin, 5)]:
        args = SimpleNamespace(model=repo, task="asr", recipe="int8", check=True, no_gate=False)
        report = dict(revision=rev, decisions={})
        assert asr_route.run(cv, args, report, info, None, None) == 0
        assert report["decisions"]["window"] == dict(input_sec=seconds, stateful_after=4)


@pytest.mark.parametrize("slots", [1, 4])
@pytest.mark.parametrize("competitor", [2.0, 10001.0])
@torch.no_grad()
def test_padding_preserves_duration_differences(slots, competitor):
    cfg = ParakeetTDTConfig(encoder_config=small_config(), decoder_hidden_size=8, num_decoder_layers=1,
                            vocab_size=6, blank_token_id=5)
    model = ParakeetForTDT(cfg).eval()
    head = model.joint.head
    head.weight.zero_()
    head.bias.zero_()
    head.bias[1] = competitor
    head.bias[6 + 3] = 0.0001
    x = torch.randn(1, 16, 4)
    x[:, :, 1::2] = 0  # an interior collision and a padded tail
    args = (x, torch.arange(slots, dtype=torch.int32)[None], torch.randn(1, 1, 8), torch.randn(1, 1, 8))
    scores, h, c = Decode(model)(*args)
    assert scores.dtype == torch.float32 and scores.isfinite().all()
    padded = scores[:, 1::2]
    assert (padded[..., 5:6] > padded[..., :5]).all()
    durations = padded[..., 6:]
    assert durations.argmax(-1).eq(3).all()
    gaps = durations.unsqueeze(-1) - durations.unsqueeze(-2)
    raw = head.bias[6:]
    assert torch.equal(gaps, (raw[:, None] - raw[None, :]).expand_as(gaps))
    baseline, old_h, old_c = Decode(model, infer_padding=False)(*args)
    assert baseline[..., :6].argmax(-1).eq(1).all()
    for actual, expected in ((scores[:, ::2], baseline[:, ::2]), (h, old_h), (c, old_c)):
        assert torch.equal(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32))


@torch.no_grad()
def test_genuine_zero_suffix_is_ambiguous():
    model = SimpleNamespace(encoder=ParakeetEncoder(small_config()).eval())
    x = torch.zeros(1, 8, 17)
    x[:, 0, 8] = 1  # columns 10 through 17 are genuine zeros
    inferred = Encode(model)(x)
    assert inferred.ne(0).any(dim=1).tolist() == [[True, True, False]]
    full = Encode(model, infer_padding=False)(x)
    assert torch.equal(full, model.encoder(input_features=x.transpose(1, 2)).last_hidden_state.transpose(1, 2))
    assert full[:, :, 2].count_nonzero() > 0


@torch.no_grad()
def test_local_global_and_band_queries_ignore_padded_value():
    cfg = small_config()
    cfg.nemo_local_attention = dict(context=[16, 16], global_tokens=1)
    encoder = ParakeetEncoder(cfg).eval()
    attn = encoder.layers[0].self_attn
    # Uniform attention. Broadcasting a large padded value through either
    # path must fail even when the other path is correctly masked.
    for p in attn.parameters():
        p.zero_()
    torch.nn.init.eye_(attn.v_proj.weight)
    torch.nn.init.eye_(attn.o_proj.weight)
    x = torch.tensor([1., 5., 99.]).view(1, 3, 1).expand(1, 3, 16)
    mask = torch.tensor([True, True, False]).expand(1, 1, 3, 3)
    y, _ = nemo_local_forward(attn, x, encoder.encode_positions(x), mask)
    torch.testing.assert_close(y[:, 1], torch.full_like(y[:, 1], 7 / 3))  # key zero counted twice
    torch.testing.assert_close(y[:, 0], torch.full_like(y[:, 0], 3.0))


def test_padding_export_args_and_uuid(monkeypatch, tmp_path):
    import uuid

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import asr_route
    import convert
    import verify_lock

    cv = Mock()
    cv.hub_text.return_value = '{"model_type": "parakeet_tdt"}'
    files = ("config.json", "model.safetensors", "tokenizer.json")
    cv.pick_source_files.return_value = list(files)
    info = SimpleNamespace(siblings=[SimpleNamespace(rfilename=f) for f in files])
    cv.lock_command = convert.lock_command
    cv.download_source.return_value = (tmp_path, set())
    cv.toolchain_info.return_value = dict(id="stack", python="", pinned_env=True, uv_lock_sha256="")
    cv.bundle_identity.return_value = dict(sha256="", size=0, sections=[])
    monkeypatch.setattr(asr_route, "side_env", lambda cmd: cmd)
    monkeypatch.setattr(asr_route.subprocess, "call", lambda cmd: 0)
    monkeypatch.setattr(asr_route.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="{}", stderr=""))
    model = "nvidia/parakeet-tdt-0.6b-v3"
    pin = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
    (tmp_path / "parakeet-tdt-0.6b-v3_int8.litertlm").touch()

    def build(rev, graph, meta, override=None):
        cv.sha256_file.side_effect = lambda path: {".tflite": graph, ".json": meta}.get(path.suffix, "")
        args = SimpleNamespace(model=model, task="asr", recipe="int8", check=False, no_gate=True,
                               parakeet_window=override)
        report = dict(revision=rev, decisions={"commit_date": ""})
        assert asr_route.run(cv, args, report, info, None, tmp_path) == 0
        lock = cv.write_lock.call_args.args[1]
        recipe = lock["recipe"]
        argv = recipe["export"]["args"]
        assert ("--infer-padding" in argv) == (rev == pin)
        seconds = override or (17 if rev == pin else 5)
        assert argv[:4] == ["--input-sec", str(float(seconds)), "--stateful-after", "4"]
        assert report["decisions"]["window"]["input_sec"] == seconds
        replay = verify_lock.conversion_args(lock["command"])
        if override is not None:
            assert replay[-2:] == ["--parakeet-window", str(override)]
        else:
            assert "--parakeet-window" not in replay
        return recipe["bundle_step"]["system_metadata"]["uuid"]

    other = "a" * 40
    assert build(other, "g", "m") == str(uuid.uuid5(uuid.NAMESPACE_URL, f"{model}@{other}#asr-int8#stack"))
    build(pin, "g", "m", override=8)
    initial = build(pin, "g", "m")
    assert initial == build(pin, "g", "m")
    assert len({initial, build(pin, "g2", "m"), build(pin, "g", "m2")}) == 3


def test_polish_padding_requires_exact_revision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import asr_route

    monkeypatch.setattr(asr_route, "side_env", lambda cmd: ["uv"])
    cv = Mock()
    cv.hub_text.return_value = '{"model_type": "parakeet_tdt"}'
    files = ("config.json", "model.safetensors", "tokenizer.json")
    cv.pick_source_files.return_value = list(files)
    info = SimpleNamespace(siblings=[SimpleNamespace(rfilename=f) for f in files])
    pin = "7c18d10a360b8e6fdb6cd904d25c07dd737f2413"
    model = "shefowl/parakeet-tdt-0.6b-pl"
    for repo, rev, enabled in [(model, pin, True), (model, pin[:12] + "a" * 28, False), ("test/fork", pin, False)]:
        args = SimpleNamespace(model=repo, task="asr", recipe="int8", check=True, no_gate=False)
        report = dict(revision=rev, decisions={})
        assert asr_route.run(cv, args, report, info, None, None) == 0
        assert report["decisions"].get("infer_padding", False) is enabled
        assert report["decisions"]["window"]["input_sec"] == (8 if enabled else 5)


def test_parakeet_window_cli(monkeypatch, tmp_path):
    import datetime
    import json
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import asr_route
    import convert
    from huggingface_hub import HfApi

    model = "nvidia/parakeet-tdt-0.6b-v3"
    pin = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
    assert asr_route.PARAKEET_PADDING == {
        (model, pin): 17.0,
        ("shefowl/parakeet-tdt-0.6b-pl", "7c18d10a360b8e6fdb6cd904d25c07dd737f2413"): 8.0,
    }
    files = ("config.json", "model.safetensors", "tokenizer.json")
    info = SimpleNamespace(sha=pin, gated=False, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=f) for f in files])
    lookup = Mock(return_value=info)
    monkeypatch.setattr(HfApi, "model_info", lookup)
    monkeypatch.setattr(convert, "_REPORT", None)
    monkeypatch.setattr(convert, "hub_text", lambda *args: '{"model_type": "parakeet_tdt"}')
    monkeypatch.setattr(asr_route, "side_env", lambda cmd: ["uv"])

    def check(revision, seconds):
        monkeypatch.setattr(sys, "argv", ["convert.py", model, "--task", "asr", "--revision", revision,
                                          "--parakeet-window", seconds, "--out", str(tmp_path), "--check"])
        with pytest.raises(SystemExit) as stop:
            convert.main()
        return stop.value.code

    assert check("a" * 40, "8") == 2
    assert check(pin, "0") == 2
    lookup.assert_not_called()
    assert check(pin, "8") == 0
    decisions = json.loads((tmp_path / "convert_report.json").read_text())["decisions"]
    assert decisions["window"] == dict(input_sec=8.0, stateful_after=4)
    assert decisions["infer_padding"]

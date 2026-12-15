"""Offline checks for VieNeu dispatch, the acoustic prompt and the decode graphs."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import WhitespaceSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert
from vieneu_route import PINS
from tts.vieneu.graphs import Backbone, Predictor
from tts.vieneu.runner import Graph, State, frontend, prompt_rows


@pytest.mark.parametrize("explicit", [False, True])
def test_cli_dispatch(tmp_path, monkeypatch, explicit):
    pin = PINS["model"]
    info = SimpleNamespace(
        sha=pin["revision"], last_modified=datetime.now(timezone.utc), siblings=[], gated=False
    )
    argv = ["convert.py", pin["repo"], "--revision", pin["revision"], "--out", str(tmp_path), "--check"]
    monkeypatch.setattr(sys, "argv", argv + (["--task", "tts"] if explicit else []))
    monkeypatch.setattr(convert, "_REPORT", None)
    with (
        patch("huggingface_hub.HfApi.model_info", return_value=info),
        patch.object(convert, "hub_text", return_value='{"model_type":"vieneu_v3_turbo"}'),
        patch.object(convert, "download_source") as download,
        pytest.raises(SystemExit) as stop,
    ):
        convert.main()
    assert stop.value.code == 0
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["decisions"]["route"] == "vieneu_v3_turbo"
    assert report["status"] == "accepted"
    download.assert_not_called()


PROMPT = dict(
    n_vq=2,
    text_prompt_start_token_id=3,
    text_prompt_end_token_id=4,
    default_style_token_id=16,
    audio_pad_token_id=1024,
    audio_ref_slot_token_id=7,
)


def test_prompt_layout():
    rows = prompt_rows([40, 2], [[10, 20], [30, 40]], PROMPT)
    assert rows.tolist() == [[x, 1024, 1024] for x in [16, 3, 40, 2, 4]] + [[7, 10, 20], [7, 30, 40]]


@pytest.mark.parametrize(
    "text,phones,cap",
    [
        ("Xin chào!", "sˈin tʃˈaː2w.", 18),
        ("Tôi có 2 con mèo.", "t̪ˈoj kˈɔɜ hˈaːj kˌɔn mˈɛ2w.", 80),
        ("[thở dài]", "<|emotion_2|>.", 13),
        ("[cười] Xin chào!", "<|emotion_1|> sˈin tʃˈaː2w.", 52),
    ],
)
def test_frontend(text, phones, cap):
    pytest.importorskip("sea_g2p")
    pytest.importorskip("vieneu_utils.phonemize_text")
    vocab = {p: i + 1 for i, p in enumerate(phones.split())}
    tok = Tokenizer(models.WordLevel({"<unk>": 0, **vocab}, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    ph, rows, limit = frontend(text, tok, [[11, 12]], PROMPT)
    assert (ph, limit) == (phones, cap)
    assert rows[:, 0].tolist() == [16, 3, *[vocab[p] for p in phones.split()], 4, 7]
    assert rows[-1, 1:].tolist() == [11, 12]


@pytest.mark.parametrize("acoustic", [False, True])
def test_tiny_cached_graph(tmp_path, acoustic):
    from tts.vieneu.export import convert as export_graph

    cfg = dict(
        hidden_size=16,
        head_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        local_num_attention_heads=4,
        local_num_hidden_layers=2,
        rms_norm_eps=1e-6,
    )
    prefix = "acoustic_decoder." if acoustic else "semantic_backbone."
    shapes = {"norm": (16,)}
    for i in range(2):
        if acoustic:
            layer = {
                "attn.qkv": (48, 16),
                "attn.o_proj": (16, 16),
                "attn.q_norm": (4,),
                "attn.k_norm": (4,),
                "norm1": (16,),
                "norm2": (16,),
                "ff_up": (32, 16),
                "ff_gate": (32, 16),
                "ff_down": (16, 32),
            }
        else:
            layer = {
                "self_attn.q_proj": (16, 16),
                "self_attn.k_proj": (8, 16),
                "self_attn.v_proj": (8, 16),
                "self_attn.o_proj": (16, 16),
                "self_attn.q_norm": (4,),
                "self_attn.k_norm": (4,),
                "input_layernorm": (16,),
                "post_attention_layernorm": (16,),
                "mlp.up_proj": (32, 16),
                "mlp.gate_proj": (32, 16),
                "mlp.down_proj": (16, 32),
            }
        shapes.update({f"layers.{i}.{k}": shape for k, shape in layer.items()})
    rng = torch.Generator().manual_seed(54)
    state = {prefix + k + ".weight": torch.randn(shape, generator=rng) for k, shape in shapes.items()}
    decoder = (Predictor if acoustic else Backbone)(cfg, state)
    sample = decoder.inputs(4)
    path = tmp_path / "model.tflite"
    export_graph(decoder, sample, path)
    host = State(Graph(path))
    assert host.cache.shape == (2 * 2 * (4 if acoustic else 2), 3, 4)
    for i in range(4):
        row = torch.randn(1, 16, generator=rng)
        extra = (
            ()
            if acoustic
            else (torch.cos(torch.full((1, 2), i * 0.1)), torch.sin(torch.full((1, 2), i * 0.1)))
        )
        expected, kv = decoder(row, torch.from_numpy(host.cache), torch.from_numpy(host.mask), *extra)
        actual = host.step(row.numpy(), *(t.numpy() for t in extra))
        np.testing.assert_allclose(actual, expected.numpy(), atol=5e-5)
        if i < 3:
            np.testing.assert_allclose(host.cache[:, i], kv.numpy(), atol=5e-5)
    with pytest.raises(ValueError, match="cache"):
        host.step(row.numpy(), *(t.numpy() for t in extra))


def test_moss_chunk_carries_keys_and_stereo_patch(tmp_path):
    """Split after two latent frames, including eviction from a four-key context."""
    from tts.vieneu.codec import Stage
    from tts.vieneu.export import convert as export_graph

    rng = torch.Generator().manual_seed(19)
    dim, heads, context = 8, 2, 4
    shapes = {"input_proj.weight": (dim, 4), "output_proj.weight": (4, dim)}
    layer = {
        "self_attn.in_proj.weight": (3 * dim, dim),
        "self_attn.out_proj.weight": (dim, dim),
        "layer_scale_1.scale": (dim,),
        "layer_scale_2.scale": (dim,),
        "norm1.weight": (dim,),
        "norm1.bias": (dim,),
        "norm2.weight": (dim,),
        "norm2.bias": (dim,),
        "ffn.0.weight": (16, dim),
        "ffn.2.weight": (dim, 16),
    }
    shapes.update({"transformer.layers.0." + k: v for k, v in layer.items()})
    weights = {k: torch.randn(v, generator=rng) for k, v in shapes.items()}
    stage = Stage(weights, dict(num_layers=1, num_heads=heads, d_model=dim), patch=2, first=False, last=True)
    frames = torch.randn(4, 8, generator=rng)

    def inputs(rows, offset, cache):
        positions = torch.arange(offset, offset + 2 * len(rows))
        keys = torch.arange(offset - cache.shape[1], positions[-1] + 1)
        delta = positions[:, None] - keys
        valid = (keys >= 0) & (delta >= 0) & (delta < context)
        mask = torch.where(valid, 0.0, -10000.0).unsqueeze(0)
        angle = positions[:, None] * torch.tensor([1.0, 0.01])[None, :]
        return rows, cache, mask, angle.cos()[None], angle.sin()[None]

    empty = torch.zeros(2 * heads, 0, dim // heads)
    expected, _ = stage(*inputs(frames, 0, empty))
    cache = torch.zeros(2 * heads, context - 1, dim // heads)
    path = tmp_path / "codec.tflite"
    export_graph(stage, inputs(frames[:2], 0, cache), path)
    graph = Graph(path)
    audio = []
    for offset in (0, 4):
        sample = inputs(frames[offset // 2 : offset // 2 + 2], offset, cache)
        pcm, kv = graph(*(t.numpy() for t in sample))
        audio.append(pcm)
        cache = torch.cat((cache, torch.from_numpy(kv)), 1)[:, -(context - 1) :]
    np.testing.assert_allclose(np.concatenate(audio), expected.numpy(), rtol=3e-5, atol=5e-5)

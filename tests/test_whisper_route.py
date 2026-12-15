"""Offline coverage of the Whisper ASR route, including the real released wrappers."""
import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert
from asr import export_whisper as whisper


def entry(tmp_path, *args, model_type="whisper", weights="model.safetensors"):
    names = [weights, "model.fp32.safetensors", "config.json", "generation_config.json",
             "preprocessor_config.json", "tokenizer.json", "onnx/encoder_model.onnx"]
    info = SimpleNamespace(sha="a" * 40, gated=False, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in names])
    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", return_value=json.dumps({"model_type": model_type})), \
            patch.object(convert, "download_source") as fetch, patch.object(convert, "_REPORT", None), \
            patch("asr_route.side_env", return_value="uv 0.0.0"), \
            patch.object(sys, "argv", ["convert.py", "test/speech", "--out", str(tmp_path), "--check", *args]), \
            pytest.raises(SystemExit) as stop:
        convert.main()
    fetch.assert_not_called()
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text())


@pytest.mark.parametrize("args,recipe", [([], "int8"), (["--int4"], "int4"),
                                         (["--recipe", "float32"], "float32"),
                                         (["--task", "asr", "--recipe", "float32"], "float32")])
def test_dispatch_and_source_selection(tmp_path, args, recipe):
    code, report = entry(tmp_path, *args)
    assert code == 0 and report["status"] == "accepted" and report["recipe"] == recipe
    assert report["decisions"]["task"] == "asr"
    assert report["decisions"]["source_files"] == ["config.json", "generation_config.json", "model.safetensors",
                                                   "preprocessor_config.json", "tokenizer.json"]


@pytest.mark.parametrize("mt,recipe,reason", [("whisper", "int8-wo", "asr_recipe"),
                                              ("llama", "float32", "unsupported_recipe"),
                                              ("cohere_asr_v2", "int4", "asr_recipe"),
                                              ("moonshine", "int8", "asr_unsupported")])
def test_refusals(tmp_path, mt, recipe, reason):
    code, report = entry(tmp_path, "--recipe", recipe, model_type=mt)
    assert code == 2 and report["refusal"]["reason"] == reason


@pytest.mark.parametrize("mels,stop,transcribe,no_ts,multilingual", [
    (80, 50256, 50358, 50362, False), (80, 50257, 50359, 50363, True), (128, 50257, 50360, 50364, True)])
def test_metadata(mels, stop, transcribe, no_ts, multilingual):
    tokens = {"<|endoftext|>": stop, "<|startoftranscript|>": stop + 1, "<|en|>": stop + 2,
              "<|transcribe|>": transcribe, "<|notimestamps|>": no_ts}
    cfg = dict(vocab_size=no_ts + 1502, num_mel_bins=mels, eos_token_id=stop)
    gen = dict(is_multilingual=multilingual, no_timestamps_token_id=no_ts)
    meta = whisper.metadata(cfg, gen, {}, tokens.get, 192)
    assert meta["asr_model_type"] == {"whisper": {}}
    assert meta["decode_start_token_ids"] == [stop + 1] + ([stop + 2, transcribe] if multilingual else []) + [no_ts]
    assert meta["decode_stop_token_id"] == stop
    assert meta["log_mel_spectrogram_config"] == {"n_mels": mels}
    with pytest.raises(ValueError, match="hop_length"):
        whisper.metadata(cfg, gen, {"hop_length": 320}, tokens.get, 192)
    with pytest.raises(ValueError, match="feature_size"):
        whisper.metadata(cfg, gen, {"feature_size": 40}, tokens.get, 192)
    with pytest.raises(ValueError, match="endoftext"):
        whisper.metadata(dict(cfg, eos_token_id=stop + 1), gen, {}, tokens.get, 192)
    del tokens["<|notimestamps|>"]
    with pytest.raises(ValueError, match="notimestamps"):
        whisper.metadata(cfg, gen, {}, tokens.get, 192)


@torch.no_grad()
def test_cached_cross_attention_and_causality(tmp_path):
    import litert_torch

    cfg = WhisperConfig(vocab_size=40, num_mel_bins=8, d_model=16, decoder_layers=2, encoder_layers=1,
                        decoder_attention_heads=2, encoder_attention_heads=2, decoder_ffn_dim=32, encoder_ffn_dim=32,
                        max_source_positions=10, max_target_positions=12, decoder_start_token_id=1,
                        pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False, attn_implementation="eager")
    model = WhisperForConditionalGeneration(cfg).eval()
    features = torch.randn(1, 8, 20)
    tokens = torch.tensor([[1, 3, 4, 5, 6, 7]], dtype=torch.int32)
    mask = torch.triu(torch.full((1, 1, 6, 6), -1e9), 1)
    ref = model(input_features=features, decoder_input_ids=tokens[:, :4]).logits
    enc, dec = whisper.Encoder(model).eval(), whisper.WhisperDecoder(model).eval()
    kv = enc(features)
    assert kv.shape == (4, 10, 16)
    torch.testing.assert_close(dec(kv, tokens, mask)[0][:, :4], ref)
    edge = litert_torch.signature("encode", enc, (features,)).signature("decode", dec, (kv, tokens, mask))
    path = tmp_path / "whisper.tflite"
    edge.convert().export(str(path))
    logits = whisper.first_logits(path, features, tokens, mask)
    torch.testing.assert_close(torch.from_numpy(logits[:, :4]), ref, atol=1e-5, rtol=1e-5)


def test_no_default_weights(tmp_path):
    code, report = entry(tmp_path, weights="model.other.safetensors")
    assert code == 2 and report["refusal"]["reason"] == "no_weights"


def test_score_counts_label_and_reference_edits_separately(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "asr"))
    from compare_whisper import score

    gate = {"clips": [dict(id="a", reference="MISTER QUILTER", text="Mr. Quilter",
                           ref_words=2, edits=0, transcribe_s=0.5)]}
    ref = dict(id="a", reference="MISTER QUILTER", hf="Mister", samples=16000, hf_edits=1, hf_words=1,
               reference_s=0.25)
    step = dict(reference_top1=10, top1=10, max_abs=0.2, mean_abs=0.01)
    result = score(gate, [ref], [step])
    assert (result["edits"], result["hf_edits"], result["vs_hf"]) == (0, 1, 1)
    assert result["top1_matches"] == 1 and result["rtf"] == 0.5
    with pytest.raises(ValueError, match="differ"):
        score(gate, [dict(ref, id="other")], [step])

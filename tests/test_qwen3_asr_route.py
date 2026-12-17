"""Offline Qwen3-ASR dispatch and paired transcript decisions."""
import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert

CONFIG = dict(model_type="qwen3_asr", architectures=["Qwen3ASRForConditionalGeneration"],
              audio_config={"model_type": "qwen3_asr_encoder"}, text_config={"model_type": "qwen3"})
FILES = {"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors",
         "processor_config.json", "chat_template.jinja"}


def entry(tmp_path, *options, config=CONFIG, files=FILES, index=None):
    info = SimpleNamespace(sha="b" * 40, gated=False, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in files],
                           card_data={"language": ["hi", "en"]})

    def metadata(repo, name, sha):
        return json.dumps(config if name == "config.json" else index)

    def download(report, repo, sha, names, **kwargs):
        assert not any(x.endswith(".safetensors") for x in names)
        return tmp_path, set()

    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", side_effect=metadata), \
            patch.object(convert, "download_source", side_effect=download), \
            patch.object(convert, "verify_source", return_value=[]), \
            patch.object(convert, "_REPORT", None), \
            patch.object(sys, "argv", ["convert.py", "test/new-finetune", "--out", str(tmp_path),
                                       "--check", *options]), pytest.raises(SystemExit) as stop:
        convert.main()
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text())


@pytest.mark.parametrize("options", [[], ["--task", "asr"]])
@pytest.mark.parametrize("shards", [True, False])
def test_dispatch(tmp_path, options, shards):
    files = FILES
    index = None
    if shards:
        index = {"weight_map": {"model.audio_tower.a": "a.safetensors", "model.language_model.b": "b.safetensors"}}
        files = (FILES - {"model.safetensors"}) | {"model.safetensors.index.json", "a.safetensors", "b.safetensors"}
    with patch("qwen3_asr_route.validate_native", return_value=104):
        code, report = entry(tmp_path, *options, files=files, index=index)
    assert code == 0 and report["status"] == "accepted"
    assert report["decisions"]["task"] == "asr"
    assert report["decisions"]["source_files"] == sorted(files)
    assert report["decisions"]["fleurs"] == "hi_in"


@pytest.mark.parametrize("name,reason,detail", [("stream", "asr_streaming", "streaming_config.json"),
                                                 ("multi", "asr_extra_weights", "fddt_modules.safetensors")])
def test_real_release_under_another_name(tmp_path, name, reason, detail):
    data = json.loads((ROOT / "tests/fixtures/qwen3_asr" / f"{name}.json").read_text())
    code, report = entry(tmp_path, "--task", "asr", files=data["files"], config=data["config"])
    assert code == 2 and report["refusal"]["reason"] == reason
    assert detail in report["failure"]["line"]


@pytest.mark.parametrize("changes,files,reason", [
    ({}, FILES | {"another.bin"}, "asr_extra_weights"),
    ({"streaming_config": {"chunk": 4}}, FILES, "asr_streaming"),
    ({"architectures": ["Custom"], "auto_map": {"AutoModel": "custom.Remote"}}, FILES, "remote_code"),
    ({"text_config": {"quantization_config": {"bits": 4}}}, FILES, "pre_quantized"),
    ({}, FILES - {"tokenizer.json"}, "asr_no_tokenizer"),
    ({"audio_config": None, "thinker_config": {}}, FILES, "asr_layout"),
    ({"architectures": ["Qwen3ASRForTokenClassification"]}, FILES, "asr_layout"),
    ({}, FILES - {"model.safetensors"}, "no_weights"),
    ({}, FILES - {"model.safetensors"} | {"model.safetensors.index.json"}, "no_weights"),
])
def test_refuse_before_weights(tmp_path, changes, files, reason):
    code, report = entry(tmp_path, "--task", "asr", config=CONFIG | changes, files=files,
                         index={"weight_map": {"a": "missing.safetensors"}})
    assert code == 2 and report["refusal"]["reason"] == reason


def row(reference, hf, litert):
    return dict(id="a", reference=reference, original=hf, chat=reference, litert=litert)


@pytest.mark.parametrize("extra,passes", [(9, True), (10, True), (11, False)])
def test_exact_absolute_limit(extra, passes):
    from qwen3_asr_gate import score
    r = row("x " * 1000, "x " * 800, "x " * (800 - extra))
    result = score([r], ["a"], "en")
    assert result["pass"] is passes
    assert result["vs_original"] == extra and result["identical"] == 0


@pytest.mark.parametrize("hf,lite,passes", [("x", "", False), ("", "", True),
                                             ("x x", "x", False), ("x x", "x x", True),
                                             ("x", "y", True)])
def test_clip_limits_independent_of_total(hf, lite, passes):
    from qwen3_asr_gate import score
    other = dict(row("x " * 200, "x " * 200, "x " * 200), id="b")
    assert score([row("x x x x", hf, lite), other], ["a", "b"], "hi_in")["pass"] is passes


@pytest.mark.parametrize("hits,passes", [(700, True), (699, False)])
def test_source_must_transcribe_the_language_itself(hits, passes):
    from qwen3_asr_gate import score
    result = score([row("x " * 1000, "x " * hits, "x " * hits)], ["a"], "hi_in")
    assert result["pass"] is passes and result["identical"] == 1
    assert bool(result["failures"]) is not passes


def test_missing_clip():
    from qwen3_asr_gate import score
    assert not score([row("x", "x", "x")], ["a", "b"], "en")["pass"]


def test_normalization():
    from qwen3_asr_gate import units
    assert units("हिन्दी। भाषा", "hi_in") == ["हिन्दी", "भाषा"]
    assert units("測試。", "cmn_hans_cn") == ["測", "試"]
    assert units("Mr. Smith", "en") == ["mister", "smith"]


def test_partial_chunk_after_full_attention_window():
    """The mask and projected hidden states must match an unpadded native encoder."""
    from copy import deepcopy
    import torch
    from asr.export_qwen3_asr import MaskedEncoder
    from transformers import Qwen3ASRConfig, Qwen3ASRFeatureExtractor
    from transformers.models.qwen3_asr.modeling_qwen3_asr import Qwen3ASREncoder, Qwen3ASRMultiModalProjector

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        config = Qwen3ASRConfig(audio_config=dict(d_model=16, encoder_attention_heads=2, encoder_layers=1,
                                                 encoder_ffn_dim=32, downsample_hidden_size=8, output_dim=16))
        tower = Qwen3ASREncoder(config.audio_config).eval()
        projector = Qwen3ASRMultiModalProjector(config).eval()
        extractor = Qwen3ASRFeatureExtractor()
        frames = 1000
        encoder = SimpleNamespace(_encoder=deepcopy(tower), _projector=projector)
        wrapped = MaskedEncoder(encoder, extractor.mel_filters, frames, 50).eval()
        for length, count in ((25, 7), (225, 30), (817, 107), (1000, 130)):
            pcm = torch.zeros(1, frames, 160)
            pcm[:, :length].normal_()
            mask = (torch.arange(frames)[None] < length).to(torch.uint8)
            ref = extractor(pcm[:, :length].flatten().numpy(), padding=True, sampling_rate=16000, return_attention_mask=True)
            expected = projector(tower(ref.input_features, ref.attention_mask).last_hidden_state)
            result = wrapped(pcm, mask)
            assert result["mask"].dtype == torch.uint8
            assert result["mask"].tolist() == [[1] * count + [0] * (130 - count)]
            torch.testing.assert_close(result["features"][0, :count], expected, atol=1e-5, rtol=1e-4)


def test_batch_masks_preserve_individual_features():
    import torch
    from qwen3_asr_gate import collate

    def example(n):
        return dict(input_ids=torch.ones(2, n, dtype=torch.long), attention_mask=torch.ones(2, n),
                    input_features=torch.ones(2, 128, n * 100), input_features_mask=torch.ones(2, n * 100))

    batch = collate([example(1), example(2)], 42)
    assert batch["input_ids"].tolist() == [[42, 1], [42, 1], [1, 1], [1, 1]]
    assert batch["attention_mask"].tolist() == [[0, 1], [0, 1], [1, 1], [1, 1]]
    assert batch["input_features_mask"].sum(-1).tolist() == [100, 100, 200, 200]
    assert batch["input_features"].shape == (4, 128, 200)
    assert torch.equal(batch["input_features"][:, 0], batch["input_features_mask"])


@pytest.mark.parametrize("language,config", [("zh-yue", "yue_hant_hk"), (" hi ", "hi_in"), (["zh", "en"], "cmn_hans_cn"),
                                             ("en", None), ("xx", None), (None, None)])
def test_card_language(language, config):
    from qwen3_asr_route import fleurs_config
    assert fleurs_config({"language": language}) == config

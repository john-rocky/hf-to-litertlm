"""Check greedy decoding inputs and the identity of the loaded Python reader."""
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import ocr_check as ocr
import paddleocr_vl_route as route
from test_ocr_review import approved, source  # noqa: F401
from test_paddleocr_vl_route import checkpoint


@pytest.mark.parametrize("where", ["generation_config.json", "config.json", "decoder", "generator",
                                   "text_config", "vision_config", "decoder.text_config"])
@pytest.mark.parametrize("key,value", [
    ("repetition_penalty", 1.2), ("encoder_repetition_penalty", 0.8), ("no_repeat_ngram_size", 2),
    ("encoder_no_repeat_ngram_size", 3), ("num_beams", 2), ("do_sample", True),
    ("num_return_sequences", 2), ("min_length", 1), ("min_new_tokens", 1),
    ("bad_words_ids", [[2]]), ("sequence_bias", {"2": 1}), ("suppress_tokens", [3]),
    ("forced_bos_token_id", 3), ("force_bos_token_to_be_generated", True),
    ("use_cache", 1), ("temperature", "hot"), ("top_p", False), ("top_k", 1.5),
    ("repetition_penalty", True), ("no_repeat_ngram_size", False), ("do_sample", 0),
    ("pad_token_id", True), ("bos_token_id", "1"), ("eos_token_id", [False]),
])
def test_generation_preflight(source, where, key, value):
    cfg = checkpoint()[0]
    generation = dict(do_sample=False, eos_token_id=2, temperature=0.7, top_k=10, top_p=0.9)
    section = generation if where == "generation_config.json" else cfg
    if not where.endswith(".json"):
        for part in where.split("."):
            section = section.setdefault(part, {})
    section[key] = value
    (source / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8", newline="\n")
    with approved(), pytest.raises(ValueError, match=key):
        route.prompts(None, source, cfg, 102000)


def test_greedy_settings(source):
    cfg = dict(checkpoint()[0], use_cache=False, pad_token_id=0, bos_token_id=1)
    generation = dict(do_sample=False, temperature=0.5, top_p=0.7, top_k=4, num_beams=1,
                      repetition_penalty=1., encoder_repetition_penalty=1., length_penalty=1.,
                      no_repeat_ngram_size=0, encoder_no_repeat_ngram_size=0, min_new_tokens=0,
                      min_length=0, num_return_sequences=1, early_stopping=False, eos_token_id=[2, 3])
    (source / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8", newline="\n")
    with approved():
        result = route.prompts(None, source, cfg, 102000)
    assert result["stops"] == [2, 3] and result["start"] == 1


@pytest.mark.parametrize("key,value", [
    ("bos_token_id", 1), ("pad_token_id", 100), ("max_length", 20),
    ("max_new_tokens", 128), ("top_p", 1.5), ("early_stopping", True),
])
def test_fixed_start_generation_keeps_strict_settings(key, value):
    generation = {"eos_token_id": 2, key: value}
    assert route.generation_eos({}, generation, 100) == [2]
    with pytest.raises(ValueError, match=key):
        route.generation_eos({}, generation, 100, 0)


def test_other_generation_fields_default_to_refusal():
    from transformers import GenerationConfig

    allowed = {"transformers_version", "_from_model_config", "use_cache", "bos_token_id", "pad_token_id",
               "eos_token_id", "do_sample", "temperature", "top_p", "top_k", "num_beams", "min_length",
               "min_new_tokens", "early_stopping", "num_return_sequences", "repetition_penalty",
               "encoder_repetition_penalty", "length_penalty", "no_repeat_ngram_size",
               "encoder_no_repeat_ngram_size", "max_length", "max_new_tokens", "decoder_start_token_id",
               "typical_p", "min_p", "top_h", "epsilon_cutoff", "eta_cutoff", "diversity_penalty",
               "assistant_confidence_threshold", "num_assistant_tokens", "max_matching_ngram_size",
               "assistant_lookbehind", "target_lookbehind", "max_cache_len"}
    for name in vars(GenerationConfig()).keys() - allowed:
        for cfg, generation in [({"text_config": {name: 2}}, {}), ({}, {name: 2})]:
            with pytest.raises(ValueError, match=name):
                route.generation_eos(cfg, generation)
    with pytest.raises(ValueError, match="unrecognized"):
        route.generation_eos({}, {"unrecognized": True})


def test_shadow_import(tmp_path):
    # Identical __init__ bytes at a different path, using the installed native library.
    import litert_lm
    package = tmp_path / "litert_lm"
    package.mkdir()
    original = Path(litert_lm.__file__).parent
    shutil.copy(original / "__init__.py", package)
    for path in original.iterdir():
        if path.is_file() and path.name != "__init__.py":
            try:
                (package / path.name).symlink_to(path)
            except (OSError, NotImplementedError) as exc:
                pytest.skip(f"Cannot create a symlink on this platform: {exc}")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), str(SCRIPTS))))
    subprocess.run([sys.executable, "-c", """
from pathlib import Path
import importlib.metadata
import litert_lm
import ocr_check
assert importlib.metadata.version("litert-lm-api") == importlib.metadata.version("litert-lm") == "0.20.1"
assert Path(litert_lm.__file__).resolve() == Path.cwd() / "litert_lm/__init__.py"
litert_lm._ffi._get_lib()
version = ocr_check.python_reader_version()
reply = ocr_check.runtime_reply(lambda n: dict(reader_version=version, tokens=92, prompt_tokens=420,
                                               context=4096), 512)
assert version is None and reply["finish"] == "unknown", reply
"""], check=True, env=env, cwd=tmp_path)


def test_loaded_library_path(tmp_path, monkeypatch):
    import ctypes
    import litert_lm
    lib = litert_lm._ffi._get_lib()
    assert ocr.python_reader_version() == "0.20.1"
    other = shutil.copy(lib._name, tmp_path)
    monkeypatch.setattr(litert_lm._ffi, "_LIB", ctypes.CDLL(other))
    assert ocr.python_reader_version() is None


@pytest.mark.parametrize("file", ["__init__.py", "engine.py", "_ffi.py", "conversation.py", "native"])
def test_record_hash(file, monkeypatch):
    import litert_lm
    lib = litert_lm._ffi._get_lib()
    name = Path(lib._name).name if file == "native" else file
    dist = importlib.metadata.distribution("litert-lm-api")
    files = dist.files
    record = next(p for p in files if str(p) == "litert_lm/" + name)
    record.hash.value = "wrong"
    monkeypatch.setattr(type(dist), "files", property(lambda self: files))
    assert ocr.python_reader_version() is None


@pytest.mark.parametrize("where", ["generation_config.json", "config.json", "text_config", "decoder", "generator"])
def test_inert_generation_settings(source, where):
    cfg = checkpoint()[0]
    generation = {"eos_token_id": [2, 3]}
    section = generation if where == "generation_config.json" else cfg
    if not where.endswith(".json"):
        section = cfg.setdefault(where, {})
    section.update(bos_token_id=42, pad_token_id=-1, max_length=20, max_new_tokens=100,
                   decoder_start_token_id=100273, early_stopping=True, length_penalty=0.7,
                   assistant_confidence_threshold=0.5, typical_p=0.6, min_p=0.1, top_h=0.9,
                   epsilon_cutoff=0.1, eta_cutoff=0.1, return_dict_in_generate=True,
                   output_scores=True, output_logits=True, output_attentions=False, guidance_scale=1.)
    (source / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8", newline="\n")
    with approved():
        result = route.prompts(None, source, cfg, 102000)
    assert result["stops"] == [2, 3]
    assert result["start"] == 1
    assert all(ids[0] == 1 for ids in result["ids"].values())


def test_explicit_input_preserves_greedy_ids():
    import torch
    from transformers import PaddleOCRVLConfig, PaddleOCRVLForConditionalGeneration

    # Exercise the installed generator with one image and a small randomly initialized model.
    config = PaddleOCRVLConfig(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=1, num_key_value_heads=1, head_dim=32,
                         rope_parameters=dict(rope_type="default", rope_theta=500000., mrope_section=[4, 6, 6])),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                           num_attention_heads=2, image_size=28),
    )
    ids = torch.tensor([[100273, 4, 5, 6, config.vision_start_token_id, config.image_token_id,
                         config.vision_end_token_id, 7, 8]])
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(0)
        model = PaddleOCRVLForConditionalGeneration(config).eval()
        outputs = []
        for bos in (1, 100273):
            model.generation_config.bos_token_id = bos
            outputs.append(model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.zeros(4, 3, 14, 14),
                image_grid_thw=torch.tensor([[1, 2, 2]]), mm_token_type_ids=(ids == config.image_token_id).long(),
                do_sample=False, num_beams=1, use_cache=True, max_new_tokens=4,
                return_dict_in_generate=False, eos_token_id=[2], pad_token_id=0,
            ))
    assert outputs[0].shape[1] > ids.shape[1]
    assert torch.equal(outputs[0][:, :ids.shape[1]], ids)
    assert torch.equal(*outputs)

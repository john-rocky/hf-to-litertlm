"""Regression cases for generation sources, checkpoint contents and stop inference."""
import importlib.metadata
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import paddleocr_vl_route as route
from test_ocr_check import live, table
from test_ocr_review import approved, source  # noqa: F401 - pytest fixture
from test_paddleocr_vl_route import FILES, assert_ignored, checkpoint


@pytest.mark.parametrize("where", ["generation_config.json", "config.json", "decoder", "generator", "text_config"])
@pytest.mark.parametrize("key,value", [
    ("stop_strings", ["END PAGE"]), ("max_time", 0), ("max_length", 20), ("max_new_tokens", 100),
    ("early_stopping", True), ("forced_eos_token_id", 2), ("stopping_criteria", ["custom"]),
    ("is_assistant", True), ("assistant_confidence_threshold", 0.5),
])
def test_all_stop_sources(source, where, key, value):
    cfg = checkpoint()[0]
    generation = {"eos_token_id": [2, 3]}
    if where == "generation_config.json":
        generation[key] = value
    elif where == "config.json":
        cfg[key] = value
    else:
        cfg[where] = {key: value}
    (source / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8", newline="\n")
    with approved(), pytest.raises(ValueError, match=key):
        route.prompts(convert, source, cfg, 102000)


@pytest.mark.parametrize("where", ["config.json", "decoder", "generator", "text_config"])
def test_model_eos_fallback(source, where):
    cfg = checkpoint()[0]
    section = cfg if where == "config.json" else cfg.setdefault(where, {})
    section.update(eos_token_id=[2, 3], max_time=None)
    with approved():
        assert route.prompts(convert, source, cfg, 102000)["stops"] == [2, 3]


def test_model_eos_precedes_text_eos(source):
    cfg = dict(checkpoint()[0], eos_token_id=4, text_config={"eos_token_id": 5})
    with approved():
        assert route.prompts(convert, source, cfg, 102000)["stops"] == [4]
        (source / "generation_config.json").write_text('{"eos_token_id": 6}', encoding="utf-8", newline="\n")
        assert route.prompts(convert, source, cfg, 102000)["stops"] == [6]


@pytest.mark.parametrize("extra", [
    "archive/ocr.mnn", "data.blob", "model", "README.md.exe", "sub/config.json",
    "archive/tokenizer.model", "scripts/train.py", "unknown.py", "nested/generation_config.json",
    "model.safetensors.backup", "config.5.14.1.json", "docs/weights.json",
])
def test_unknown_file_in_report(tmp_path, extra):
    assert_ignored(tmp_path, {extra})


def test_known_metadata_and_docs():
    files = FILES | {"docs/samples/page.png", "assets/sample.JPG", "docs/usage.md", "docs/notes.txt",
                     "README.md", "LICENSE", "preprocessor_config.json", "processor_config.json",
                     "added_tokens.json", "tokenizer.model", "special_tokens_map.json"}
    with patch.object(route, "header", return_value={}):
        assert route.inspect_weights(convert, "org/model", "sha", files)[1] == ["model.safetensors"]


@pytest.mark.parametrize("package", ["litert-lm", "litert-lm-api"])
def test_short_decode_requires_audited_runtime(package, tmp_path, monkeypatch):
    installed = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version",
                        lambda name: "0.99.0" if name == package else installed(name))
    result, calls = live(monkeypatch, tmp_path, [table("Harbor")], [("Harbor", 20)])
    assert calls == [513]
    assert not result["passed"]
    assert result["pages"][0]["bundle"]["finish"] == "unknown"

"""Checkpoint generation defaults and the live Python reader after decoding."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paddleocr_vl_route as route
from test_ocr_review import approved, source  # noqa: F401
from test_paddleocr_vl_route import checkpoint


@pytest.mark.parametrize("generation,field", [
    ({"eos_token_id": None}, "eos_token_id"),
    ({}, "eos_token_id"),
    ({"eos_token_id": []}, "eos_token_id"),
    ({"eos_token_id": 2, "repetition_penalty": 1.2}, "repetition_penalty"),
    ({"eos_token_id": 2, "return_dict_in_generate": True}, "return_dict_in_generate"),
    ({"eos_token_id": 2, "output_scores": 0}, "output_scores"),
    ({"eos_token_id": 2, "unknown_option": None}, "unknown_option"),
])
def test_standalone_config_refusal(source, generation, field):
    cfg = dict(checkpoint()[0], eos_token_id=2)
    (source / "config.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    (source / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8", newline="\n")
    with approved(), pytest.raises(ValueError, match=field):
        route.prompts(None, source, cfg, 102000)


@pytest.mark.parametrize("field,value", [
    ("return_dict_in_generate", False), ("output_scores", False), ("typical_p", 1.0),
])
def test_generation_defaults(source, field, value):
    from transformers import GenerationConfig

    cfg = dict(checkpoint()[0], eos_token_id=2)
    (source / "config.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    GenerationConfig(eos_token_id=[3, 4], **{field: value}).save_pretrained(source)
    with approved():
        assert route.prompts(None, source, cfg, 102000)["stops"] == [3, 4]


def test_checkpoint_without_eos(source):
    cfg = checkpoint()[0]
    (source / "config.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    with approved(), pytest.raises(ValueError, match="eos_token_id"):
        route.prompts(None, source, cfg, 102000)


@pytest.mark.parametrize("change", ["shadow", "file", "spec", "hash", "library"])
def test_reader_after_decode(tmp_path, change):
    # Keep additional native mappings out of the test runner and start with a clean reader.
    subprocess.run([sys.executable, "-c", """
import ctypes
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
import ocr_check as ocr
from litert_lm import _ffi, interfaces

lib = _ffi._get_lib()
assert ocr.python_reader_version() == "0.20.1"
package = Path.cwd() / "litert_lm"
package.mkdir()
shadow = shutil.copy(interfaces.__file__, package)
change = sys.argv[2]
if change == "shadow":
    spec = importlib.util.spec_from_file_location(interfaces.__name__, shadow)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
elif change == "file":
    interfaces.__file__ = shadow
elif change == "spec":
    interfaces.__spec__.origin = shadow
elif change == "hash":
    dist = importlib.metadata.distribution("litert-lm-api")
    files = dist.files
    next(p for p in files if str(p) == "litert_lm/interfaces.py").hash.value = "wrong"
    patch.object(type(dist), "files", property(lambda self: files)).start()
else:
    other = ctypes.CDLL(shutil.copy(lib._name, package))
    assert other._handle != lib._handle and lib is _ffi._LIB

version = ocr.python_reader_version()
reply = ocr.runtime_reply(lambda n: dict(reader_version=version, tokens=512, prompt_tokens=420,
                                         context=4096), 512)
assert version is None and reply["finish"] == "unknown", reply
""", str(Path(route.__file__).parent), change], cwd=tmp_path, check=True)

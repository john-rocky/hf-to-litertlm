"""Compare the initial reports and dispatch with the converter immediately before this route."""
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import pytest

from test_paddle_dispatch import DOC, FP16, LLAMA, OTHER, PADDLE, REV, TTS, convert, dispatch

ROOT = Path(__file__).resolve().parents[1]
UNLIMITED = '{"model_type":"unlimited_ocr"}'


@pytest.fixture(scope="module")
def base():
    revision = "1f7b9086916cce24e25f5169935cd760a1211a3d"
    try:
        source = subprocess.check_output(
            ["git", "show", f"{revision}:scripts/convert.py"], cwd=ROOT, stderr=subprocess.PIPE)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip(f"Missing base converter {revision}")
    module = ModuleType("convert_before_unlimited")
    module.__file__ = str(ROOT / "scripts/convert.py")
    sys.modules[module.__name__] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
        yield module
    finally:
        del sys.modules[module.__name__]


@pytest.mark.parametrize("flags,config", [
    ([], LLAMA), (REV, LLAMA), (REV + FP16, LLAMA), ([], "{"), (REV, None),
    ([], PADDLE), (REV, PADDLE), (REV + FP16, PADDLE), (DOC + REV, PADDLE),
    (DOC, UNLIMITED), (DOC + REV, UNLIMITED), (TTS, UNLIMITED), (["--task", "vlm"], UNLIMITED),
    (REV, '{"model_type":"llama","architectures":["UnlimitedOCRForCausalLM"]}'),
])
def test_dispatch_parity(base, tmp_path, capsys, flags, config):
    case = tmp_path, capsys, OTHER, flags, config
    assert dispatch(convert, *case) == dispatch(base, *case)


@pytest.mark.parametrize("flags", [[], REV, REV + FP16])
def test_config_only(base, tmp_path, capsys, flags):
    case = tmp_path, capsys, OTHER, flags, UNLIMITED
    before, _, _ = dispatch(base, *case)
    with patch.object(convert.unlimited_ocr_route, "run", return_value=0) as run:
        events, code, _ = dispatch(convert, *case)
    run.assert_called_once()
    assert code == 0 and events == before[:4]
    assert [event[0] for event in events] == ["retire", "write", "hub", "hub"]

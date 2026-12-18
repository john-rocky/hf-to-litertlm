"""Family and replay checks. No Hub access, device or pretrained model required."""

import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert
import voxcpm2_route as route
from tts.voxcpm2 import phone
from tts.voxcpm2.compare import capture


def checkpoint(dtype="BF16"):
    spec = json.loads((route.WORK / "structure.json").read_text())
    cfg = spec["config"]
    cfg["lm_config"]["rope_scaling"].update(short_factor=[1.] * 64, long_factor=[1.] * 64)
    header = {k: dict(shape=v, dtype=dtype) for k, v in route.shapes(spec)}
    assert len(header) == 577
    return cfg, header


@pytest.mark.parametrize("dtype,extra", [
    ("BF16", {}), ("BF16", dict(model_type="voxcpm2")), ("F32", dict(architectures=["Other"])),
])
def test_family(dtype, extra):
    cfg, header = checkpoint(dtype)
    assert route.classify(dict(cfg, **extra), dict(header, __metadata__={})) == "voxcpm2"


@pytest.mark.parametrize("edit,reason", [
    (lambda c, h: c.update(architecture="voxcpm"), "architecture"),
    (lambda c, h: c["lm_config"].update(num_attention_heads=32), "num_attention_heads"),
    (lambda c, h: c["audio_vae_config"].pop("decoder_rates"), "decoder_rates"),
    (lambda c, h: c["dit_config"].update(num_layers=3), "num_layers"),
    (lambda c, h: c.update(quantization_config={}), "quantization_config"),
    (lambda c, h: h.pop("stop_head.weight"), "stop_head.weight: missing"),
    (lambda c, h: h.update(other={}), "other: unexpected"),
    (lambda c, h: h["base_lm.norm.weight"].update(shape=[4]), "norm.weight.shape"),
    (lambda c, h: h["stop_head.weight"].update(dtype="I8"), "dtype"),
    (lambda c, h: h["stop_head.weight"].update(dtype="F16"), "dtype"),
])
def test_refuse(edit, reason):
    cfg, header = checkpoint()
    edit(cfg, header)
    with pytest.raises(ValueError, match=reason):
        route.classify(cfg, header)


def test_missing_and_extra_files():
    files = set(json.loads((route.WORK / "sources.json").read_text())["model"]["files"])
    assert set(route.required_files(files | {"extra.py", "LICENSE"})) == files | {"LICENSE"}
    with pytest.raises(ValueError, match="LoRA-only"):
        route.required_files({"adapter_model.safetensors"})
    with pytest.raises(ValueError, match="missing audiovae.pth"):
        route.required_files(files - {"audiovae.pth"})


def test_tts_dispatch(tmp_path):
    cfg, _ = checkpoint()
    cfg.update(model_type="qwen3_tts", architectures=["Other"])
    info = SimpleNamespace(sha="a" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename="config.json")])
    cli = ["convert.py", "org/name", "--out", str(tmp_path), "--check", "--task", "tts"]
    with (patch.object(sys, "argv", cli), patch("huggingface_hub.HfApi.model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=json.dumps(cfg)), patch.object(convert, "_REPORT", None),
          patch.object(convert.tts_route, "run") as qwen, pytest.raises(SystemExit) as stop):
        convert.main()
    qwen.assert_not_called()
    assert stop.value.code == 2
    assert "--revision" in json.loads((tmp_path / "convert_report.json").read_text())["refusal"]["detail"]


def test_card():
    assert route.check_card("---\nlanguage: [zh, en]\nlicense: apache-2.0\n---\nApache-2.0", False) == "apache-2.0"
    assert route.check_card("---\nlicense: mit\n---\nMIT License", False) == "mit"
    assert route.check_card("any card", True) == "file"
    with pytest.raises(ValueError, match="English"):
        route.check_card("---\nlanguage: fr\n---\n", True)
    for card in ("MIT", "---\nlicense: mit\n---\nApache-2.0", "---\nlicense: other\n---\nother"):
        with pytest.raises(ValueError, match="LICENSE"):
            route.check_card(card, False)


def test_vae_inventory(monkeypatch, tmp_path):
    import torch

    expected = json.loads((route.WORK / "structure.json").read_text())["audiovae.pth"]
    state = {k: torch.empty(v, device="meta") for k, v in expected.items()}

    def load(path, *, map_location, weights_only):
        assert weights_only and map_location == "cpu"
        return dict(state_dict=state)

    monkeypatch.setattr(torch, "load", load)
    route.check_vae(tmp_path)
    key = next(iter(state))
    state[key] = torch.empty(0)
    with pytest.raises(ValueError, match=key):
        route.check_vae(tmp_path)


def test_reference_limit():
    mode = dict(step_cosine=[.99] * 10, overlap=4)
    row = dict(text="test", patches=4, ref_patches=4, codec_snr_db=60, snr_db=-2, rtf=1, free=mode, forced=mode)
    score = dict(text="test", words=20, reference_errors=4, litert_errors=5)
    args = ("int8", dict(rows=[row]), dict(rows=[score]), ["test"])
    assert route.passed(*args)
    score["reference_errors"] = 5
    assert not route.passed(*args)
    assert "inconclusive" in route.reference_failure([score])


SCRIPT = route.WORK / "phone_check.sh"


@pytest.mark.parametrize("args", [[], ["serial"], ["", "."], ["s", ".", "npu"], ["s", ".", "cpu", "fp16"],
                                  ["s", ".", "cpu", "int4", "extra"]])
def test_phone_args(args):
    assert subprocess.run(["bash", SCRIPT, *args]).returncode == 2


@pytest.mark.parametrize("mode,code", [("pass", 0), ("nan", 1), ("runner", 1)])
def test_fake_device(tmp_path, mode, code):
    check = tmp_path / "check"
    check.mkdir()
    kit = tmp_path / "int8"
    kit.mkdir()
    report = dict(recipe="int8", status="converted_pass", decisions=dict(route="voxcpm2", task="voxcpm2-tts"))
    (tmp_path / "convert_report.json").write_text(json.dumps(report))
    for graph, fields in phone.INPUTS.items():
        (kit / f"{graph}.tflite").touch()
        outputs = {k: np.ones(v, np.float32) for k, v in phone.OUTPUTS[graph].items()}
        call = capture(lambda **kw: outputs, check, graph, outputs)
        call(**{k: np.ones(shape, np.float32) for k, shape in fields.items()})
        raw = np.load(check / f"{graph}.reference.npy")
        if mode == "nan" and graph == "diffusion":
            raw[0] = np.nan
        raw.tofile(tmp_path / f"{graph}.f32")
    (tmp_path / "libLiteRt.so").touch()
    fake = tmp_path / "adb"
    fake.write_text("""#!/bin/bash
set -eu
[[ $1 == -s && $2 == serial ]]
echo "$*" >> "$ROOT/calls"
if [[ $3 == pull ]]; then cp "$ROOT/${5##*/}" "$5"; fi
if [[ $3 == shell && $4 == *timeout* && $MODE == runner ]]; then exit 7; fi
""")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{Path(sys.executable).parent}:/usr/bin:/bin", VOXCPM2_RUNNER=str(fake),
               VOXCPM2_RUNNER_LIBS=str(tmp_path), VOXCPM2_REMOTE_DIR="/data/local/tmp/test", ROOT=str(tmp_path),
               MODE=mode)
    result = subprocess.run(["bash", SCRIPT, "serial", tmp_path, "cpu", "int8"], env=env)
    assert result.returncode == code
    report = json.loads((check / "phone_int8_cpu.json").read_text())
    assert report["images"].keys() == phone.INPUTS.keys()
    assert report["passed"] == (code == 0)
    calls = (tmp_path / "calls").read_text()
    if mode != "runner":
        assert calls.index("base_lm_0.tflite") < calls.index("shell rm ") < calls.index("diffusion.tflite")
        assert calls.count("timeout 900") == 2
    assert not any(p.suffix in {".bin", ".tflite", ".litertlm", ".task", ".gguf", ".pte", ".onnx",
                                ".safetensors"} for p in check.rglob("*"))


@pytest.mark.parametrize("remote", ["/sdcard/x", "/data/local/tmp", "/data/local/tmp/a/b", "/data/local/tmp/..",
                                    "/data/local/tmp/a b"])
def test_phone_check_refuses_other_device_dirs(tmp_path, remote):
    fake = tmp_path / "adb"
    fake.write_text('#!/bin/bash\necho called >> "$ROOT/calls"\n')
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", VOXCPM2_RUNNER=str(fake),
               VOXCPM2_RUNNER_LIBS=str(tmp_path), VOXCPM2_REMOTE_DIR=remote, ROOT=str(tmp_path))
    result = subprocess.run(["bash", SCRIPT, "serial", tmp_path, "cpu", "int8"], env=env)
    assert result.returncode == 2
    assert not (tmp_path / "calls").exists()

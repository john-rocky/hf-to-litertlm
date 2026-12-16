"""The exporters run in the main interpreter, including for speech models."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import textwrap
import zipfile
from unittest.mock import patch

from ai_edge_litert import schema_py_generated as fb
import pytest

from test_bundle_compat import decoder

ROOT = Path(__file__).resolve().parents[1]


def check_weights(path, dtype):
    model = fb.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    weights = graph.Tensors(graph.Operators(0).Inputs(1))
    assert weights.Type() == dtype
    if dtype == fb.TensorType.INT4:
        details = fb.QuantizationParametersT.InitFromObj(weights.Quantization()).details
        assert details.blockSize == 32
        assert graph.Tensors(details.scales).ShapeAsNumpy().tolist() == [32, 1]
    else:
        assert weights.Quantization().ScaleLength() == 32


def test_qwen35vl_vision_int8(tmp_path):
    src, dst = decoder(tmp_path), tmp_path / "vision_int8.tflite"
    subprocess.run([sys.executable, "-I", ROOT / "qwen35vl_work/vision_ops.py", src, dst],
                   cwd=tmp_path, check=True)
    check_weights(dst, fb.TensorType.INT8)


@pytest.mark.parametrize("precision", ["int4", "int8"])
def test_qwen3_tts_talker(tmp_path, precision):
    src = decoder(tmp_path)
    module = runpy.run_path(str(ROOT / "tts/export_qwen3_tts.py"))
    cfg = {"tts_model_type": "custom_voice", "tts_model_size": "1b7"}
    rules = module["talker_recipe"](precision, cfg)
    if precision == "int4":
        assert rules[:2] == json.loads(module["INT4_RECIPE"].read_text())
        assert rules[-1]["op_config"]["compute_precision"] == "FLOAT"
        assert rules[-1]["op_config"]["weight_tensor_config"]["num_bits"] == 4
        assert "Linear_k_proj" in rules[-1]["regex"]
    else:
        assert rules[0]["op_config"]["weight_tensor_config"]["granularity"] == "CHANNELWISE"
    assert {"regex": ".*logits.*", "operation": "FULLY_CONNECTED", "algorithm_key": "no_quantize"} in rules

    out = tmp_path / "talker"
    out.mkdir()
    shutil.copyfile(src, out / "model.tflite")
    with patch("litert_torch.generative.export_hf.export.export") as export:
        files = module["export_talker"](tmp_path, out, precision, 128, cfg)
    assert export.call_args.kwargs["externalize_weights"] is False
    assert files == ["model.tflite", "model_quantized.tflite"]
    check_weights(out / files[1], fb.TensorType.INT4 if precision == "int4" else fb.TensorType.INT8)


def test_vieneu_dynamic_int8(tmp_path):
    import torch
    from tts.vieneu import export

    cfg = dict(model_type="vieneu_v3_turbo", n_vq=1, max_position_embeddings=1024)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    for name in ("README.md", "LICENSE", "NOTICE", "tokenizer.json"):
        (tmp_path / name).touch()
    sdk = tmp_path / "sdk.zip"
    with zipfile.ZipFile(sdk, "w") as archive:
        archive.writestr("vieneu/assets/voices_v3_turbo.json", json.dumps({"presets": {"test": {"codes": [1]}}}))
    weights = {name: torch.ones(1) for name in (
        "text_embeddings.weight", "audio_embeddings.0.weight", "acoustic_decoder.slot_pos_emb.weight")}
    out = tmp_path / "out"
    (out / "talker").mkdir(parents=True)
    shutil.copyfile(decoder(tmp_path), out / "talker/model.tflite")
    dst = out / "talker/model_quantized.tflite"
    dst.touch()
    with (patch.object(export, "load_file", return_value=weights), patch.object(export, "Backbone"),
          patch.object(export, "Predictor"), patch.object(export, "convert"),
          patch("tts.vieneu.codec.export_codec", return_value={})):
        export.export(tmp_path, tmp_path, sdk, out, voice="test")
    check_weights(dst, fb.TensorType.INT8)


def test_shieldstral_legacy_export(tmp_path):
    program = textwrap.dedent("""
        import runpy
        import sys
        from unittest.mock import patch
        import litert_quantizer
        from litert_quantizer import recipe
        driver = sys.argv.pop(1)
        with patch("litert_torch.generative.export_hf.export.export") as export:
            sys.modules["ai_edge_quantizer"] = litert_quantizer
            sys.modules["litert_quantizer"] = None
            runpy.run_path(driver, run_name="__main__")
        export.assert_called_once()
        options = export.call_args.kwargs
        assert options["quantization_recipe"] == "BOCTAV4"
        assert options["bundle_litert_lm"] is False
        assert "externalize_weights" not in options
        assert "apply_gpu_composites" not in options
        assert recipe.BOCTAV4()[0]["op_config"]["weight_tensor_config"]["granularity"] == "BLOCKWISE_32"
    """)
    subprocess.run([sys.executable, "-I", "-c", program, ROOT / "scripts/export_internvl_decoder.py",
                    "local-model", "out"], cwd=tmp_path, env=dict(os.environ, RECIPE="BOCTAV4"), check=True)


def test_checkout_import_is_scoped(monkeypatch):
    import builtins
    import quantizer_compat as compat

    original = builtins.__import__
    alias = "ai_edge_quantizer"
    monkeypatch.delitem(sys.modules, alias, raising=False)
    imported = []

    def checkout_import(name, *args, **kwargs):
        if name == "litert_torch.generative.export_hf.export":
            # translate_recipe in 115a136 does this even during float export.
            imported.append(original(alias, fromlist=["recipe"]).recipe)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checkout_import)
    assert callable(compat.checkout_export())
    assert imported == [compat.recipe]
    assert alias not in sys.modules


def test_checkout_builder_preserves_inline_weights(tmp_path):
    from checkout_export import checkout_builder
    from litert_lm_builder import litertlm_builder as builder
    from test_bundle_compat import sections

    graph = decoder(tmp_path)
    compat = checkout_builder(builder)
    writer = compat.LitertLmFileBuilder()
    writer.add_tflite_model(str(graph), compat.TfLiteModelType.PREFILL_DECODE)
    bundle = tmp_path / "checkout.litertlm"
    with bundle.open("wb") as stream:
        writer.build(stream)
    assert sections(bundle, tmp_path / "unpacked") == [("TFLiteModel", graph.read_bytes())]

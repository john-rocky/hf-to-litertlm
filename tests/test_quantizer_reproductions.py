"""Exercise reproduction quantizers when only the historical package name resolves."""
import ast
import importlib.util
from pathlib import Path
import runpy
import subprocess
import sys

from ai_edge_litert import schema_py_generated as fb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPAT = ROOT / "scripts/quantizer_compat.py"
GPU_GRAPH = ROOT / "tools/gpu_graph"
REPRODUCTION_SCRIPTS = (
    "gemma4_26b_work/export_g26_ring.py",
    "gemma4_26b_work/requant3.py",
    "kimi_linear_48b_a3b_work/tools/graft_kimi.py",
    "kimi_linear_48b_a3b_work/tools/quant_common.py",
    "kimi_linear_48b_a3b_work/tools/quant_tflite.py",
    "klm_work/minima_int8.py",
    "overtone_work/export.py",
    "qwen35_35b_a3b_work/graft_moe.py",
    "qwen35_35b_a3b_work/q35_quant_common.py",
    "qwen35_35b_a3b_work/quant_tflite.py",
    "qwen35_work/export_hf_lowmem.py",
    "qwen35_work/requant_tflite.py",
    "qwen36_35b_a3b_work/graft_moe.py",
    "qwen36_35b_a3b_work/q35_quant_common.py",
    "qwen36_35b_a3b_work/quant_tflite.py",
    "scripts/convert_dac_decode.py",
    "scripts/convert_dac_decode_zerostuff.py",
    "scripts/convert_dac_deconly.py",
    "scripts/convert_dac_encoder.py",
    "scripts/convert_pecore.py",
    "scripts/convert_siglip2.py",
    "scripts/convert_ssdlite_4dtap.py",
    "scripts/eg2_transcribe/export_encoder.py",
    "scripts/eg2_transcribe/export_reader.py",
    "scripts/quantize_midas_fp16.py",
    "scripts/quantize_modnet_fp16.py",
    "scripts/quantize_zerodce_fp16.py",
    "tools/gpu_graph/tfl_int8_weights.py",
    "tools/quant_sensitivity/fc_groups.py",
    "voice_isolator_work/export.py",
)


@pytest.fixture
def legacy_quantizer(monkeypatch):
    # Use the installed implementation under the old import name, as in the
    # VibeVoice test. The top-level new import must fail in every caller.
    import litert_quantizer
    from litert_quantizer import quantizer

    monkeypatch.setitem(sys.modules, "ai_edge_quantizer", litert_quantizer)
    monkeypatch.setitem(sys.modules, "litert_quantizer", None)
    for name in ("quantizer_compat", "scripts.quantizer_compat"):
        spec = importlib.util.spec_from_file_location(name, COMPAT)
        compat = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, compat)
        spec.loader.exec_module(compat)
        assert compat.legacy
        assert compat.quantizer is quantizer
    return compat


@pytest.mark.parametrize("relative", REPRODUCTION_SCRIPTS)
def test_reproduction_quantizer_imports(relative, legacy_quantizer):
    # Resolve each quantization import, including local imports in exporters
    # that otherwise need a checkpoint or their own Torch and model packages.
    path = ROOT / relative
    imports = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            if node.module in ("quantizer_compat", "scripts.quantizer_compat"):
                imports.append(node)
        else:
            continue
        assert all(name.split(".")[0] not in ("ai_edge_quantizer", "litert_quantizer") for name in modules), (
            f"{relative}:{node.lineno} must load the quantizer through {COMPAT.name}"
        )
    assert imports
    for node in imports:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), {})


@pytest.fixture
def vision_graph(tmp_path):
    graph = tmp_path / "vision.tflite"
    runpy.run_path(str(GPU_GRAPH / "test_tfl_rank4_names.py"))["write_graph"](graph)
    return graph


def fc_weight(path):
    model = fb.Model.GetRootAs(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    op = next(graph.Operators(i) for i in range(graph.OperatorsLength())
              if model.OperatorCodes(graph.Operators(i).OpcodeIndex()).BuiltinCode() == fb.BuiltinOperator.FULLY_CONNECTED)
    return graph.Tensors(op.Inputs(1))


def test_legacy_minima_and_sensitivity_quantization(vision_graph, legacy_quantizer, tmp_path):
    minima = runpy.run_path(str(ROOT / "klm_work/minima_int8.py"))
    dst = tmp_path / "minima.tflite"
    minima["quantize"](vision_graph, dst, float_lookup_tables=True)
    weight = fc_weight(dst)
    assert weight.Type() == fb.TensorType.INT8
    assert weight.Quantization().ScaleLength() == 5

    sensitivity = runpy.run_path(str(ROOT / "tools/quant_sensitivity/fc_groups.py"))
    dst = tmp_path / "sensitivity.tflite"
    sensitivity["quantize"](str(vision_graph), legacy_quantizer.fp16_recipe(), str(dst))
    model = fb.Model.GetRootAs(dst.read_bytes(), 0)
    graph = model.Subgraphs(0)
    assert any(graph.Tensors(i).Type() == fb.TensorType.FLOAT16 for i in range(graph.TensorsLength()))


def test_legacy_vision_cli_checks_duplicate_names(vision_graph, legacy_quantizer, monkeypatch, tmp_path, capsys):
    cli = str(GPU_GRAPH / "tfl_int8_weights.py")
    for unique in (True, False):
        rewritten = tmp_path / f"rewrite-{unique}.tflite"
        subprocess.run([sys.executable, str(GPU_GRAPH / "tfl_rank4.py"), "rewrite", str(vision_graph),
                        str(rewritten), *(["--unique-names"] if unique else [])], check=True, capture_output=True)
        output = tmp_path / f"quantized-{unique}.tflite"
        monkeypatch.setattr(sys, "argv", [cli, str(rewritten), str(output)])
        if unique:
            with pytest.raises(SystemExit) as exit_info:
                runpy.run_path(cli, run_name="__main__")
            assert exit_info.value.code == 0
            assert "QUANT_DONE" in capsys.readouterr().out
            weight = fc_weight(output)
            assert weight.Type() == fb.TensorType.INT8
            assert weight.Quantization().ScaleLength() == 5
        else:
            with pytest.raises(ValueError, match="not unique"):
                runpy.run_path(cli, run_name="__main__")
            assert not output.exists()


@pytest.mark.parametrize("relative", [path for path in REPRODUCTION_SCRIPTS if path.endswith("quant_common.py")])
def test_legacy_expert_scale_floor(relative, legacy_quantizer):
    helpers = runpy.run_path(str(ROOT / relative))
    stats = {}
    weights = np.full((2, 2, 1, 32), 1e-7, dtype=np.float32)
    with helpers["floored_blockwise_scales"](stats):
        params = helpers["expert_quant_params"](weights, 4, 32)
    assert params.quantized_data.shape == weights.shape
    assert stats["floored"] == 4

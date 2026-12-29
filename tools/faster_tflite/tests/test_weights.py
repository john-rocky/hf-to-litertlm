"""Hybrid storage and float execution copies."""
import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.model import Model, OP, TYPE
from faster_tflite.runtime import CpuRunner
from faster_tflite.weights import execution_model, weight_session
from test_tool import Builder, cli


@pytest.mark.parametrize("packed", [False, True])
def test_weight_reference(tmp_path, packed, capsys):
    b = Builder()
    x = b.tensor("x", (1, 4))
    a = np.array([[-8, -1, 2, 7], [0, 1, 3, 4]], np.int8)
    raw = (a[:, ::2] & 15) | (a[:, 1::2] << 4) if packed else a
    w = b.tensor("w", a.shape, TYPE.INT4 if packed else TYPE.INT8, raw)
    if packed:
        scales = np.array([[.25, .5], [1., 2.]], np.float16)
        i = b.tensor("scales", scales.shape, TYPE.FLOAT16, scales)
        q = S.QuantizationParametersT(quantizedDimension=1,
            detailsType=S.QuantizationDetails.BlockwiseQuantization,
            details=S.BlockwiseQuantizationT(scales=i, zeroPoints=-1, blockSize=2))
        expected = a * scales.repeat(2, axis=1)
    else:
        q = S.QuantizationParametersT(scale=[.25, 2.], zeroPoint=[0, 0])
        expected = a * np.array([[.25], [2.]])
    b.graph.tensors[w].quantization = q
    y = b.tensor("y", (1, 2))
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    src = Model(b.save(tmp_path / "weights.tflite"))
    with weight_session():
        assert execution_model(src, "cpu") is src
        assert execution_model(src, "gpu16", candidate=True) is src
        ref = execution_model(src, "gpu32")
        assert ref is execution_model(src, "cpu16")
        assert src is execution_model(src, "cpu16", candidate=True)
        v = np.array([[1., .002, .003, .004]], np.float32)
        result = CpuRunner(ref, ref.signatures["main"], reference=True).call({"x": v})
        np.testing.assert_allclose(result["y"], v @ expected.T, rtol=1e-6)
        assert capsys.readouterr().out.count("float weights") == 1
    assert not ref.path.exists()
    np.savez(tmp_path / "v.npz", x=v)
    # This 2x4 blockwise INT4 layer is too small for LiteRT's stored-weight kernel.
    result = cli("check", src.path, src.path, "--inputs", tmp_path, "--backend", "cpu16")
    assert result == (2 if packed else 0)


def test_gather_float_copy(tmp_path):
    b = Builder()
    indices = b.tensor("idx", (1,), TYPE.INT32)
    w = b.tensor("table", (2, 2), TYPE.INT8, np.array([2, 3, 4, 5], np.int8))
    gathered = b.tensor("rows", (1, 2), TYPE.INT8)
    for i in [w, gathered]:
        b.graph.tensors[i].quantization = S.QuantizationParametersT(scale=[.5], zeroPoint=[2])
    y = b.tensor("y", (1, 2))
    b.op(OP.GATHER, [w, indices], gathered, S.GatherOptionsT())
    b.op(OP.DEQUANTIZE, [gathered], y)
    b.graph.inputs, b.graph.outputs = [indices], [y]
    with weight_session():
        model = execution_model(Model(b.save(tmp_path / "g.tflite")), "gpu16")
        result = CpuRunner(model, model.signatures["main"]).call({"idx": np.array([1], np.int32)})
        np.testing.assert_array_equal(result["y"], [[1., 1.5]])

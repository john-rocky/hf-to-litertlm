"""Calibrated INT8 conversion, including accuracy and publication checks."""
import numpy as np
import pytest
from ai_edge_litert.interpreter import Interpreter

from faster_tflite.model import Model, OP, TYPE
from faster_tflite.sensitivity import Site, choose
from test_deconv import example
from test_tool import Builder, S, cli, fc


def two_outputs(path):
    b = Builder()
    x = b.tensor("x", (1, 4))
    b.graph.inputs = [x]
    raw = b.tensor("half", (2, 4), TYPE.FLOAT16,
                   np.array([[1., .003, 0, 0], [0, 0, 1, 0]], "e"))
    w = b.tensor("w", (2, 4))
    b.op(OP.DEQUANTIZE, [raw], w, S.DequantizeOptionsT())
    # Both operators share the same half weights. Only the second is
    # sensitive to the small element that rounds to zero.
    for j in range(2):
        data = x if j else b.tensor("safe", (1, 4), data=np.array([[1., 0, 0, 0]], "f"))
        y = b.tensor(f"y{j}", (1, 2))
        b.op(OP.FULLY_CONNECTED, [data, w, -1], y, S.FullyConnectedOptionsT())
        b.graph.outputs.append(y)
    return b.save(path)


def test_selective_shared(tmp_path, capsys):
    src = two_outputs(tmp_path/"src")
    dst = tmp_path/"mixed"
    np.savez(tmp_path/"one.npz", x=np.array([[1., 0, 0, 0]], "f"))
    np.savez(tmp_path/"two.npz", x=np.array([[0., 1, 0, 0]], "f"))
    assert cli("int8", src, dst, "--inputs", tmp_path, "--min-db", 35) == 0
    assert "Selected 1/2" in capsys.readouterr().out
    g = Model(dst).model.subgraphs[0]
    assert [g.tensors[op.inputs[1]].type for op in g.operators[1:]] == [TYPE.INT8, TYPE.FLOAT32]
    assert g.tensors[g.operators[0].inputs[0]].type == TYPE.FLOAT16
    assert cli("check", src, dst, "--inputs", tmp_path, "--min-db", 35) == 0
    assert cli("int8", src, dst, "--inputs", tmp_path) == 2


def test_reject(tmp_path):
    src = fc(tmp_path/"src", named=False)
    dst, case = tmp_path/"out", tmp_path/"test.npz"
    assert cli("int8", src, dst, "--min-db", 20) == 2
    for v in (np.full((5, 4), np.nan, "f"), np.ones((3, 4), "f"),
              np.random.default_rng(42).normal(size=(5, 4)).astype("f")):
        np.savez(case, x=v)
        assert cli("int8", src, dst, "--inputs", case, "--min-db", 100) == 2
        assert not dst.exists()
    assert cli("int8", src, dst, "--inputs", case, "--min-db", 10) == 0


def test_cost_tie_and_recovery():
    sites = {(0, j): Site("CONV_2D", cost, 16) for j, cost in enumerate((5, 500, 300))}
    assert choose(sites, lambda keys: 40 if len(keys) <= 2 else 20, 30) == {(0, 1), (0, 2)}


@pytest.mark.parametrize("kind", ["float", "half"])
def test_hybrid_transpose(tmp_path, kind):
    b = example(kernel=(3, 3), stride=(2, 2), dims=(1, 8, 8, 8), kind=kind)
    src, dst = b.save(tmp_path/"src"), tmp_path/"dst"
    assert cli("int8", src, dst, "--ops", "TRANSPOSE_CONV") == 0
    g = Model(dst).model.subgraphs[0]
    assert len(g.operators) == 1
    w = g.tensors[g.operators[0].inputs[1]]
    assert w.type == TYPE.INT8 and w.quantization.quantizedDimension == 0
    it = Interpreter(model_path=str(dst))
    y = it.get_signature_runner()(**{"x": np.ones((1, 8, 8, 8), "f")})
    assert np.isfinite(next(iter(y.values()))).all()


def test_half_bias(tmp_path):
    b = Builder()
    x, y = b.tensor("x", (1, 4)), b.tensor("y", (1, 4))
    raw = b.tensor("raw", (4,), TYPE.FLOAT16, np.arange(4, dtype="e"))
    bias = b.tensor("bias", (4,))
    w = b.tensor("w", (4, 4), data=np.eye(4, dtype="f"))
    b.op(OP.DEQUANTIZE, [raw], bias, S.DequantizeOptionsT())
    b.op(OP.FULLY_CONNECTED, [x, w, bias], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    dst = tmp_path/"dst"
    assert cli("int8", b.save(tmp_path/"src"), dst) == 0
    it = Interpreter(model_path=str(dst))
    np.testing.assert_allclose(it.get_signature_runner()(x=np.zeros((1, 4), "f"))["y"],
                               [[0, 1, 2, 3]])


def convolution(depthwise):
    b = Builder()
    dims = (1, 8, 8, 8)
    x = b.tensor("x", dims)
    wd = (1 if depthwise else 8, 3, 3, 8)
    w = b.tensor("w", wd, data=np.random.default_rng(42).standard_normal(wd, dtype="f"))
    bias = b.tensor("bias", (8,), data=np.zeros(8, "f"))
    y = b.tensor("y", dims)
    opts = dict(padding=S.Padding.SAME, strideW=1, strideH=1)
    if depthwise:
        b.op(OP.DEPTHWISE_CONV_2D, [x, w, bias], y, S.DepthwiseConv2DOptionsT(depthMultiplier=1, **opts))
    else:
        b.op(OP.CONV_2D, [x, w, bias], y, S.Conv2DOptionsT(**opts))
    b.graph.inputs, b.graph.outputs = [x], [y]
    return b


@pytest.mark.parametrize("kind", ["FULLY_CONNECTED", "CONV_2D", "TRANSPOSE_CONV"])
def test_reject_marked_hybrid_both_orders(tmp_path, kind):
    src, case = tmp_path / "source", tmp_path / "case.npz"
    dims = (1, 8, 8, 8)
    if kind == "FULLY_CONNECTED":
        fc(src)
        dims = (5, 4)
    elif kind == "CONV_2D":
        convolution(False).save(src)
    else:
        example((3, 3), (2, 2), dims=dims).save(src)
    x = np.random.default_rng(1).standard_normal(dims, dtype="f")
    np.savez(case, x=x)
    for first, last in [("int8", "cpu16"), ("cpu16", "int8")]:
        dst = tmp_path / f"{first}-{last}"
        for cmd, old, new in [(first, src, tmp_path / first), (last, tmp_path / first, dst)]:
            flags = ["--ops", kind] if cmd == "int8" else []
            assert cli(cmd, old, new, "--inputs", case, *flags) == (0 if cmd == first else 2)
        assert not dst.exists()


@pytest.mark.parametrize("calibrate", [False, True])
def test_explicit_depthwise_int8(tmp_path, calibrate):
    src = convolution(True).save(tmp_path / "source")
    case, dst = tmp_path / "case.npz", tmp_path / "out"
    np.savez(case, x=np.ones((1, 8, 8, 8), "f"))
    flags = ["--inputs", case] if calibrate else []
    assert cli("int8", src, dst, *flags) == 2
    assert cli("int8", src, dst, "--ops", "DEPTHWISE_CONV_2D", *flags) == 0
    graph, = Model(dst).model.subgraphs
    weight = graph.tensors[graph.operators[0].inputs[1]]
    assert weight.type == TYPE.INT8 and weight.quantization.quantizedDimension == 3

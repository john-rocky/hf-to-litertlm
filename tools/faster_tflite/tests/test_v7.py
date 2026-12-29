"""Regression cases for form selection and publication."""
import numpy as np
import pytest

from faster_tflite.cut import split_sequence, variants
from faster_tflite.model import Error, Model, OP, TYPE, small_weights, write_verified
from faster_tflite.probe import random_values
from faster_tflite.transforms import join
from test_bundle import pack
from test_cut import small_graph
from test_tool import Builder, S, cli, fc


def two_forms(tmp_path):
    _, x, _, add, files = small_graph(tmp_path, (12, 4))
    other, dst = files(add(OP.NEG, [x], (12, 4)))
    src = tmp_path / "both"
    join(src, [f"short8={fc(tmp_path / 'eight', 8)}", f"long12={other}"])
    model = Model(src).model
    opcode = model.operatorCodes[model.subgraphs[1].operators[0].opcodeIndex]
    opcode.builtinCode = opcode.deprecatedBuiltinCode = OP.SQRT
    write_verified(tmp_path / "source", model)
    src = tmp_path / "source"
    return src, dst


@pytest.mark.parametrize("captures", [False, True])
def test_cut_retained_form(tmp_path, capsys, captures):
    src, dst = two_forms(tmp_path)
    args = []
    if captures:
        for i in [8, 12]:
            np.savez(tmp_path / f"{i}.npz", x=np.ones((i, 4), "f"))
        args = ["--inputs", tmp_path]
    assert cli("cut", src, dst, "8=6", "--signature", "short8", *args) == 0
    assert "long12" in capsys.readouterr().out


def test_bad_source_case(tmp_path, capsys):
    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(OP.SQRT, [x], (8,)))
    np.savez(tmp_path / "case.npz", x=-np.ones(8, "f"))
    assert cli("cut", src, dst, "8=4", "--inputs", tmp_path) == 2
    assert "non-finite" in capsys.readouterr().err and not dst.exists()


@pytest.mark.parametrize("label", ["attention_mask_values", "selector"])
def test_mask_values(tmp_path, label):
    b, x, const, add, files = small_graph(tmp_path)
    b.graph.tensors[x].name = label.encode()
    y = add(OP.GREATER if label == "selector" else OP.ADD, [x, const("zero", 0, TYPE.FLOAT32)],
            (8,), dtype=TYPE.BOOL if label == "selector" else TYPE.FLOAT32)
    source = Model(files(y)[0])
    assert set(random_values(source, source.signatures["main"])[label]) == {0, 1}


def test_random_cpu16(tmp_path):
    src, dst = fc(tmp_path / "big", scale=50000), tmp_path / "marked"
    assert cli("cpu16", src, dst) == 2
    assert not dst.exists()


def test_undecided_cpu16(tmp_path, capsys):
    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(OP.ZEROS_LIKE, [x], (8,)))
    assert cli("cpu16", src, dst) == 1
    assert not dst.exists() and dst.with_suffix(".unchecked.tflite").exists()
    assert "--inputs" in capsys.readouterr().out


def test_reshaped_weights(tmp_path):
    b = Builder()
    x = b.tensor("x", (1, 4))
    raw = b.tensor("raw", (4,), TYPE.INT8, np.ones(4, "b"))
    dims = b.tensor("shape", (2,), TYPE.INT32, np.array([1, 4], "i"))
    shaped = b.tensor("filter", (1, 4), TYPE.INT8)
    for i in (raw, shaped):
        b.graph.tensors[i].quantization = S.QuantizationParametersT(scale=[.25], zeroPoint=[0])
    w, y = b.tensor("weights", (1, 4)), b.tensor("y", (1, 1))
    b.op(OP.RESHAPE, [raw, dims], shaped, S.ReshapeOptionsT())
    b.op(OP.DEQUANTIZE, [shaped], w, S.DequantizeOptionsT())
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    assert small_weights(b.model)
    assert cli("cpu16", b.save(tmp_path / "src"), tmp_path / "dst") == 2


@pytest.mark.parametrize("split", [False, True])
def test_python_writers(tmp_path, split):
    _, x, _, add, files = small_graph(tmp_path, (1, 12, 1, 1))
    h = add(OP.NEG, [x], (1, 12, 1, 1))
    pool = S.Pool2DOptionsT(padding=S.Padding.SAME, strideH=3, strideW=1, filterHeight=6, filterWidth=1)
    src, dst = files(add(OP.L2_POOL_2D, [h], (1, 4, 1, 1), pool))
    writer, args = (split_sequence, (h, 1, 6)) if split else (variants, ({"short": ("main", [(12, 6)])},))
    with pytest.raises(Error, match="dB"):
        writer(src, dst, *args)
    assert not dst.exists()
    writer(src, dst, *args, verify=False)
    assert dst.exists()


def test_bundle_without_named_signatures(tmp_path, pack):
    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(OP.SQRT, [x], (8,)))
    model = Model(src).model
    model.signatureDefs = None
    write_verified(tmp_path / "unsigned", model)
    np.savez(tmp_path / "case.npz", x=np.arange(1, 9, dtype="f"))
    assert cli("bundle", pack({"text_encoder": tmp_path / "unsigned"}), dst, "--lengths", "4",
               "--model-type", "text_encoder", "--inputs", tmp_path / "case.npz") == 0


def test_bundle_retains_other_forms(tmp_path, pack):
    src, dst = two_forms(tmp_path)
    assert cli("bundle", pack({"text_encoder": src}), dst, "--lengths", "2,6",
               "--signature", "short8", "--model-type", "text_encoder") == 0


def test_identity_follows_subgraphs_and_buffers(tmp_path):
    from faster_tflite.accept import same_form
    from faster_tflite.model import append_buffer
    from faster_tflite.transforms import _retain_subgraphs

    b, body = Builder(), Builder()
    body.model = b.model
    b.model.subgraphs.append(body.graph)
    for graph in (b, body):
        graph.graph.inputs = [graph.tensor("x", (4,))]
        graph.graph.outputs = [graph.tensor("y", (4,))]
    b.op(OP.STABLEHLO_COMPOSITE, [0], 1)
    call = b.graph.operators[0]
    call.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
    call.builtinOptions2 = S.StableHLOCompositeOptionsT(name=b"test", decompositionSubgraphIndex=1)
    bias = body.tensor("bias", (), data=np.array(1., "f"))
    body.op(OP.ADD, [0, bias], 1, S.AddOptionsT())
    source = Model(b.save(tmp_path / "source"))
    dest = Model(source.path)
    m = dest.model
    _retain_subgraphs(m, [1, 0])
    m.signatureDefs[0].subgraphIndex = 1
    m.operatorCodes.reverse()
    for graph in m.subgraphs:
        graph.operators[0].opcodeIndex = 1 - graph.operators[0].opcodeIndex
    body = m.subgraphs[0]
    body.tensors.reverse()
    body.inputs = [2]
    body.operators[0].inputs = [2, 0]
    body.tensors[0].buffer = append_buffer(m, np.array(1., "f"))
    other = write_verified(tmp_path / "other", m)

    def same():
        return same_form(source, source.signatures["main"], other, other.signatures["main"], set())

    assert same()
    t = other.model.subgraphs[0].tensors[0]
    t.buffer = append_buffer(other.model, np.array(2., "f"))
    assert not same()
    t.buffer = 1
    assert same()
    other.model.subgraphs[0].operators[0].opcodeIndex = 1
    assert not same()


@pytest.mark.parametrize("split", [True, False])
def test_unchecked_writer(tmp_path, split):
    _, x, _, add, files = small_graph(tmp_path)
    h = add(OP.NEG, [x], (8,))
    src, dst = files(add(OP.ZEROS_LIKE, [h], (8,)))
    if split:
        split_sequence(src, dst, h, 0, 4)
    else:
        variants(src, dst, {"short": ("main", [(8, 4)])})
    assert not dst.exists() and dst.with_suffix(".unchecked.tflite").exists()


def test_filter_from_composite():
    b, body = Builder(), Builder()
    body.model = b.model
    b.model.subgraphs.append(body.graph)
    x = b.tensor("x", (1, 4))
    raw = b.tensor("raw", (4,), TYPE.INT8, np.ones(4, "b"))
    w = b.tensor("w", (1, 4), TYPE.INT8)
    y = b.tensor("y", (1, 1))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.STABLEHLO_COMPOSITE, [raw], w)
    b.graph.operators[0].builtinOptions2 = S.StableHLOCompositeOptionsT(decompositionSubgraphIndex=1)
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    i = body.tensor("i", (4,), TYPE.INT8)
    o = body.tensor("o", (1, 4), TYPE.INT8)
    body.graph.inputs, body.graph.outputs = [i], [o]
    body.op(OP.RESHAPE, [i], o, S.ReshapeOptionsT(newShape=[1, 4]))
    assert small_weights(b.model)
    b.graph.inputs.append(raw)
    assert not small_weights(b.model)


def test_moderate_gain_can_overflow_half(tmp_path):
    from test_pipeline import mul
    src = mul(tmp_path, "input", 500)
    dst = tmp_path / "marked.tflite"
    # Only the large random numbers overflow. The user's own may be small, so this asks for them.
    assert cli("cpu16", src, dst) == 1
    assert not dst.exists() and dst.with_suffix(".unchecked.tflite").exists()
    np.savez(tmp_path / "small.npz", x=np.full((1, 2), 0.5, "f"))
    dst.with_suffix(".unchecked.tflite").unlink()
    assert cli("cpu16", src, dst, "--inputs", tmp_path / "small.npz") == 0
    np.savez(tmp_path / "large.npz", x=np.full((1, 2), 200, "f"))
    assert cli("cpu16", src, tmp_path / "other", "--inputs", tmp_path / "large.npz") == 2


def test_malformed_case_is_named(tmp_path, capsys):
    src, dst = two_forms(tmp_path)
    np.savez(tmp_path / "good.npz", x=np.ones((8, 4), "f"))
    for key in ("x", "short8/x"):
        np.savez(tmp_path / "bad.npz", **{key: np.ones((9, 4), "f")})
        assert cli("cut", src, dst, "8=6", "--signature", "short8", "--inputs", tmp_path) == 2
        assert "bad.npz" in capsys.readouterr().err and not dst.exists()


def test_nonfinite_random_source(tmp_path, capsys):
    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(OP.SQRT, [x], (8,)))
    assert cli("cut", src, dst, "8=4") == 1
    assert dst.with_suffix(".unchecked.tflite").exists()
    assert "non-finite" in capsys.readouterr().out


def test_missing_changed_case(tmp_path, capsys):
    src, dst = two_forms(tmp_path)
    np.savez(tmp_path / "other.npz", **{"long12/x": np.ones((12, 4), "f")})
    assert cli("cut", src, dst, "8=6", "--signature", "short8", "--inputs", tmp_path) == 2
    assert "matching case for short8" in capsys.readouterr().err and not dst.exists()

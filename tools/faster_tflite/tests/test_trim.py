from copy import deepcopy
import shlex

import numpy as np
import pytest
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert.tools import flatbuffer_utils

from faster_tflite import auto
from faster_tflite.model import OP, TYPE, Model, op_name, operation, schema as S, shape, write_verified
from faster_tflite.runtime import CpuRunner, compile_model
from faster_tflite.stream import pack
from faster_tflite.trim import saving
from test_auto import run
from test_tool import Builder, cli


def opened(path):
    Interpreter(model_path=str(path), num_threads=1).allocate_tensors()
    compile_model(path, "cpu", threads=1)
    return Model(path)


def same(src, dst, *cases):
    for key in src.signatures:
        def plain(model):
            return CpuRunner(model, model.signatures[key], reference=True)
        for case in cases:
            expected, actual = plain(src).call(case), plain(dst).call(case)
            assert expected.keys() == actual.keys()
            for label, a in expected.items():
                b = actual[label]
                assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())


def integers(f, label, values):
    data = np.array(values, "<i4")
    return f.tensor(label, data.shape, TYPE.INT32, data)


def first(f, x, dims=(1, 1, 3)):
    y = f.tensor("first", dims)
    f.op(OP.SLICE, [x, integers(f, "start", [0]*len(dims)), integers(f, "size", dims)], y, S.SliceOptionsT())
    return y


def dense(f):
    x = f.tensor("x", (1, 6, 4))
    w = f.tensor("weights", (3, 4), data=np.arange(12, dtype="<f4"))
    y = f.tensor("dense", (1, 6, 3))
    f.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT(keepNumDims=True))
    f.graph.inputs = [x]
    return y


@pytest.mark.parametrize("kind", ["first", "last", "stride", "fixed", "split", "pieces"])
def test_rows(tmp_path, kind, capsys):
    f = Builder()
    x = dense(f)
    count = 1
    if kind == "first":
        outs = [first(f, x)]
    elif kind in ("last", "stride"):
        last = kind == "last"
        count = 1 if last else 3
        y = f.tensor("chosen", (1, 3) if last else (1, 3, 3))
        begin = integers(f, "begin", [0, -1, 0])
        end = integers(f, "end", [0, 0, 0])
        step = integers(f, "step", [1, 1 if last else -2, 1])
        f.op(OP.STRIDED_SLICE, [x, begin, end, step], y,
             S.StridedSliceOptionsT(beginMask=5, endMask=7, shrinkAxisMask=2 if last else 0))
        outs = [y]
    elif kind == "fixed":
        count = 3
        y = f.tensor("chosen", (1, 3, 3))
        f.op(OP.GATHER, [x, integers(f, "index", [4, 1, 4])], y, S.GatherOptionsT(axis=-2))
        outs = [y]
    else:
        pieces = [f.tensor(f"p{i}", (1, 2, 3)) for i in range(3)]
        f.graph.operators.append(operation(f.model, OP.SPLIT, [integers(f, "axis", 1), x], pieces,
                                           S.SplitOptionsT(numSplits=3)))
        outs = pieces[1:2] if kind == "split" else pieces[::2]
        count = len(outs)*2
    f.graph.outputs = outs
    src = opened(f.save(tmp_path / "source"))
    dst = tmp_path / "short"
    assert cli("look", src.path) == 0
    hint, = [line for line in capsys.readouterr().out.splitlines() if line.startswith("trim can ")]
    assert shlex.split(hint)[-3:] == ["trim", str(src.path), "trimmed.tflite"]
    assert cli("trim", src.path, dst) == 0
    assert f"{1-count/6:.2%}" in capsys.readouterr().out
    result = opened(dst)
    same(src, result, {"x": np.arange(24, dtype="<f4").reshape(1, 6, 4)})
    g = result.model.subgraphs[0]
    fc = next(o for o in g.operators if op_name(result.model, o) == "FULLY_CONNECTED")
    assert shape(g.tensors[fc.inputs[0]]) == (1, count, 4)
    pick = next(o for o in g.operators if fc.inputs[0] in o.outputs)
    assert op_name(result.model, pick) == ("GATHER" if kind in ("stride", "fixed", "pieces") else "SLICE")
    assert shape(g.tensors[fc.outputs[0]]) == (1, count, 3)


@pytest.mark.parametrize("positions", [[2], [4, 1]])
def test_rows_of_a_constant_are_stored(tmp_path, positions):
    f = Builder()
    table = f.tensor("table", (6, 3), data=np.arange(18, dtype="<f4"))
    y = f.tensor("y", (1, 6, 3))
    f.op(OP.MUL, [dense(f), table], y, S.MulOptionsT())
    chosen = f.tensor("chosen", (1, len(positions), 3))
    f.op(OP.GATHER, [y, integers(f, "index", positions)], chosen, S.GatherOptionsT(axis=1))
    f.graph.outputs = [chosen]
    src, dst = opened(f.save(tmp_path / "old")), tmp_path / "new"
    assert cli("trim", src.path, dst) == 0
    result = opened(dst)
    same(src, result, dict(x=np.arange(24, dtype="<f4").reshape(1, 6, 4)))
    g = result.model.subgraphs[0]
    mul = next(o for o in g.operators if op_name(result.model, o) == "MUL")
    rows = g.tensors[mul.inputs[1]]
    assert shape(rows) == (len(positions), 3)
    stored = np.frombuffer(result.model.buffers[rows.buffer].data, "<f4").reshape(-1, 3)
    assert np.array_equal(stored, np.arange(18).reshape(6, 3)[positions])


def test_runtime_and_residual(tmp_path):
    f = Builder()
    dims = (1, 6, 3)
    x = dense(f)
    r = f.tensor("residual", dims)
    value = f.tensor("value", dims)
    f.op(OP.TANH, [x], r)
    f.op(OP.ADD, [r, x], value, S.AddOptionsT())
    y = f.tensor("square", dims)
    f.op(OP.SQUARE, [value], y)
    m = f.tensor("mean", (1, 6, 1))
    f.op(OP.MEAN, [y, integers(f, "axis", [-1])], m, S.ReducerOptionsT(keepDims=True))
    z = f.tensor("center", dims)
    f.op(OP.SUB, [y, m], z, S.SubOptionsT())
    i = f.tensor("i", (), TYPE.INT32)
    index = f.tensor("index", (), TYPE.INT32)
    f.op(OP.ADD, [i, integers(f, "one", 1)], index, S.AddOptionsT())
    out = f.tensor("chosen", (1, 3))
    f.op(OP.GATHER, [z, index], out, S.GatherOptionsT(axis=1))
    f.graph.inputs.append(i)
    f.graph.outputs = [out, x]
    src = opened(f.save(tmp_path / "old"))
    dst, capture = tmp_path / "new", tmp_path / "case.npz"
    cases = [dict(x=np.arange(24, dtype="<f4").reshape(1, 6, 4), i=np.array(j, "<i4")) for j in (-1, 1, 4)]
    np.savez(capture, **cases[0])
    assert cli("trim", src.path, dst, "--signature", "main", "--inputs", capture) == 0
    result = opened(dst)
    same(src, result, *cases)
    g = result.model.subgraphs[0]
    assert shape(g.tensors[x]) == dims
    assert sum(op_name(result.model, o) == "GATHER" for o in g.operators) == 1
    for o in g.operators:
        if o.outputs[0] not in (index, x, out):
            assert shape(g.tensors[o.outputs[0]]) in [(1,), (1, 1, 3), (1, 1, 1)]


@pytest.mark.parametrize("n", [5, 8])
def test_attention(tmp_path, n):
    f = Builder()
    dims = (1, 2, n, 3)
    pairs = (1, 2, n, n)
    x, k, v = [f.tensor(label, dims) for label in ("x", "k", "v")]
    bias = f.tensor("bias", (n, n))
    q = f.tensor("query", dims)
    f.op(OP.RELU, [x], q)
    logits, masked, weights = [f.tensor(label, pairs) for label in ("logits", "masked", "weights")]
    f.op(OP.BATCH_MATMUL, [q, k], logits, S.BatchMatMulOptionsT(adjY=True))
    f.op(OP.ADD, [logits, bias], masked, S.AddOptionsT())
    f.op(OP.SOFTMAX, [masked], weights, S.SoftmaxOptionsT(beta=1.))
    attended = f.tensor("attended", dims)
    f.op(OP.BATCH_MATMUL, [weights, v], attended, S.BatchMatMulOptionsT())
    moved = f.tensor("moved", (1, n, 2, 3))
    f.op(OP.TRANSPOSE, [attended, integers(f, "perm", [0, 2, 1, 3])], moved, S.TransposeOptionsT())
    merged = f.tensor("merged", (n, 6))
    f.op(OP.RESHAPE, [moved], merged, S.ReshapeOptionsT(newShape=[n, 6]))
    f.graph.inputs, f.graph.outputs = [x, k, v, bias], [first(f, merged, (1, 6))]
    src = opened(f.save(tmp_path / "old"))
    dst = tmp_path / "new"
    assert cli("trim", src.path, dst) == 0
    result = opened(dst)
    rng = np.random.default_rng(42)
    data = {label: rng.normal(size=shape(f.graph.tensors[i])).astype("<f4")
            for label, i in src.signatures["main"].inputs.items()}
    if n == 5:
        # With an odd width the softmax kernel can round differently across rows.
        case = tmp_path / "input.npz"
        np.savez(case, **data)
        assert cli("check", src.path, dst, "--inputs", case, "--min-db", 120) == 0
        data["bias"][0, 1:] = -10000
    same(src, result, data)
    g = result.model.subgraphs[0]
    assert shape(g.tensors[weights]) == (1, 2, 1, n)
    assert shape(g.tensors[q]) == (1, 2, 1, 3)
    assert [o.inputs[1] for o in g.operators if op_name(result.model, o) == "BATCH_MATMUL"] == [k, v]
    add = next(o for o in g.operators if op_name(result.model, o) == "ADD")
    assert shape(g.tensors[add.inputs[1]]) == (1, n)


@pytest.mark.parametrize("kind", ["input", "softmax", "reshape", "shared"])
def test_cannot_move(tmp_path, kind, capsys):
    f = Builder()
    x = f.tensor("x", (3, 2))
    t = f.tensor("t", (3, 2))
    if kind == "softmax":
        f.op(OP.SOFTMAX, [x], t, S.SoftmaxOptionsT(beta=1.))
        out = first(f, t, (3, 1))
    elif kind == "reshape":
        f.op(OP.RELU, [x], t)
        y = f.tensor("y", (2, 3))
        f.op(OP.RESHAPE, [t], y, S.ReshapeOptionsT(newShape=[2, 3]))
        out = first(f, y, (1, 3))
    else:
        if kind == "shared":
            f.op(OP.RELU, [x], t)
        out = first(f, x if kind == "input" else t, (1, 2))
    f.graph.inputs, f.graph.outputs = [x], [out, t] if kind == "shared" else [out]
    src, dst = f.save(tmp_path / "old"), tmp_path / "new"
    opened(src)
    assert cli("look", src) == 0
    assert "trim can" not in capsys.readouterr().out
    assert cli("trim", src, dst) == 2
    assert "Nothing written" in capsys.readouterr().err and not dst.exists()


def test_a_row_behind_the_last_product_is_not_worth_a_trial(tmp_path, monkeypatch, capsys):
    f = Builder()
    y = f.tensor("y", (1, 6, 3))
    f.op(OP.RELU, [dense(f)], y)
    z = f.tensor("z", (1, 6, 3))
    f.op(OP.MUL, [y, y], z, S.MulOptionsT())
    f.graph.outputs = [first(f, z), y]
    src = f.save(tmp_path / "old.tflite")
    assert cli("look", src) == 0 and "trim can" not in capsys.readouterr().out
    before = Model(src)
    packed = pack(before.model)
    assert saving(before) == 0 and pack(before.model) == packed
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
    run(src)
    assert "Nothing to do for: trim" in capsys.readouterr().out
    assert cli("trim", src, tmp_path / "new") == 0
    assert "Saved 0.00%" in capsys.readouterr().out


def test_auto_trim(tmp_path, monkeypatch):
    f = Builder()
    f.graph.outputs = [first(f, dense(f))]
    src = f.save(tmp_path / "old.tflite")
    opened(src)
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
    data, rows = run(src)
    assert rows["trim"]["result"] == "faster"
    opened(tmp_path / "out" / data["file"])


def quantized():
    f = Builder()
    x = f.tensor("x", (2, 3), TYPE.INT8)
    y = f.tensor("y", (2, 3))
    f.op(OP.DEQUANTIZE, [x], y, S.DequantizeOptionsT())
    f.graph.inputs, f.graph.outputs = [x], [y]
    f.graph.tensors[x].quantization = S.QuantizationParametersT(scale=[0.25], zeroPoint=[0])
    return f


def test_quantization_tables(tmp_path):
    f = quantized()
    q = S.QuantizationParametersT(scale=[.25, .75], zeroPoint=[0, 0], min=[-1.], max=[1.])
    variants = [q, deepcopy(q)]
    for key, value in (("scale", [.25, .5]), ("zeroPoint", [1, 0]), ("min", [-2.]),
                       ("max", [2.]), ("quantizedDimension", 1)):
        other = deepcopy(q)
        setattr(other, key, value)
        variants.append(other)
    for value in (1, 2, 2):
        other = deepcopy(q)
        other.detailsType = S.QuantizationDetails.CustomQuantization
        other.details = S.CustomQuantizationT(custom=[value])
        variants.append(other)
    for j, variant in enumerate(variants):
        w = f.tensor(f"weight{j}", (2, 2), TYPE.INT8, np.full((2, 2), j, np.int8))
        f.graph.tensors[w].quantization = variant
    f.model.subgraphs.append(deepcopy(f.graph))
    old = f.save(tmp_path / "source")
    opened(old)
    for i in range(2):
        path = tmp_path / f"out{i}"
        if i:
            path.write_bytes(pack(f.model))
            assert path.stat().st_size < old.stat().st_size
        else:
            write_verified(path, f.model)
        model = S.Model.GetRootAs(opened(path).data)

        def offsets(g):
            return [model.Subgraphs(g).Tensors(j).Quantization()._tab.Pos for j in range(2, 2+len(variants))]

        tables = offsets(0)
        assert tables == offsets(1)
        assert tables[0] == tables[1] and tables[-1] == tables[-2]
        assert len(set(tables)) == len(variants) - 2
        assert f.graph.tensors[2].quantization is q


def test_unique_table_bytes(tmp_path, monkeypatch):
    f = quantized()
    assert pack(f.model) == flatbuffer_utils.convert_object_to_bytearray(f.model)
    out = write_verified(tmp_path / "new", f.model)
    from faster_tflite import model
    monkeypatch.setattr(model, "flatbuffer", flatbuffer_utils)
    old = write_verified(tmp_path / "old", f.model)
    assert opened(out.path).data[:] == opened(old.path).data[:]


def test_batched_gather(tmp_path):
    f = Builder()
    x = f.tensor("x", (2, 5, 3), TYPE.INT8)
    f.graph.tensors[x].quantization = S.QuantizationParametersT(scale=[.25], zeroPoint=[1])
    y = f.tensor("y", (2, 5, 3))
    f.op(OP.DEQUANTIZE, [x], y, S.DequantizeOptionsT())
    z = f.tensor("z", (2, 5, 3), TYPE.INT32)
    f.op(OP.CAST, [y], z, S.CastOptionsT(inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32))
    index = f.tensor("index", (2,), TYPE.INT32)
    out = f.tensor("out", (2, 3), TYPE.INT32)
    f.op(OP.GATHER, [z, index], out, S.GatherOptionsT(axis=1, batchDims=1))
    f.graph.inputs, f.graph.outputs = [x, index], [out]
    src, dst = opened(f.save(tmp_path / "old")), tmp_path / "new"
    assert cli("trim", src.path, dst) == 0
    result = opened(dst)
    same(src, result, dict(x=np.arange(30, dtype=np.int8).reshape(2, 5, 3), index=np.array([4, 1], "<i4")))
    assert shape(result.model.subgraphs[0].tensors[y]) == (2, 1, 3)


def test_signature_and_verification(tmp_path, monkeypatch):
    from faster_tflite import accept

    f = Builder()
    f.graph.outputs = [first(f, dense(f))]
    path, dst = tmp_path / "old", tmp_path / "new"
    f.save(path)
    other = deepcopy(f.model.signatureDefs[0])
    other.signatureKey = b"other"
    f.model.signatureDefs.append(other)
    src = opened(f.save(path, named=False))
    assert cli("trim", path, dst, "--signature", "main") == 0
    result = opened(dst)
    same(src, result, dict(x=np.arange(24, dtype="<f4").reshape(1, 6, 4)))
    for key, n in [("main", 1), ("other", 6)]:
        g = result.model.subgraphs[result.signatures[key].graph]
        fc = next(o for o in g.operators if op_name(result.model, o) == "FULLY_CONNECTED")
        assert shape(g.tensors[fc.outputs[0]]) == (1, n, 3)

    def refuse(*args, **kwargs):
        raise accept.ComparisonFailed("Disagreement")

    monkeypatch.setattr(accept, "verify", refuse)
    failed = tmp_path / "failed"
    assert cli("trim", path, failed) == 1
    assert not failed.exists() and not list(tmp_path.glob(".write-*"))


@pytest.mark.parametrize("height", [1, 3])
def test_conv(tmp_path, height):
    f = Builder()
    x = f.tensor("x", (1, 6, 1, 2))
    w = f.tensor("w", (3, height, 1, 2), data=np.arange(6*height, dtype="<f4"))
    y = f.tensor("y", (1, 6, 1, 3))
    bias = f.tensor("bias", (3,), data=np.zeros(3, dtype="<f4"))
    f.op(OP.CONV_2D, [x, w, bias], y, S.Conv2DOptionsT(strideH=1, strideW=1, padding=S.Padding.SAME))
    f.graph.inputs, f.graph.outputs = [x], [first(f, y, (1, 1, 1, 3))]
    src, dst = opened(f.save(tmp_path / "old")), tmp_path / "new"
    if height == 1:
        assert cli("trim", src.path, dst) == 0
        same(src, opened(dst), dict(x=np.arange(12, dtype="<f4").reshape(1, 6, 1, 2)))
    else:
        assert cli("trim", src.path, dst) == 2 and not dst.exists()


def test_keep_query_slice_after_row_selection(tmp_path):
    f = Builder()
    x = f.tensor("qkv", (1, 6, 9))
    q = first(f, x, (1, 6, 3))
    y = f.tensor("active", (1, 6, 3))
    f.op(OP.RELU, [q], y)
    z = f.tensor("out", (1, 1, 3))
    f.op(OP.SLICE, [y, integers(f, "b", [0, 3, 0]), integers(f, "s", [1, 1, 3])], z, S.SliceOptionsT())
    f.graph.inputs, f.graph.outputs = [x], [z]
    src, dst = opened(f.save(tmp_path / "old")), tmp_path / "new"
    assert cli("trim", src.path, dst) == 0
    result = opened(dst)
    same(src, result, dict(qkv=np.arange(54, dtype="<f4").reshape(1, 6, 9)))
    g = result.model.subgraphs[0]
    assert shape(g.tensors[g.operators[0].outputs[0]]) == (1, 1, 9)
    assert cli("trim", dst, tmp_path / "again") == 2

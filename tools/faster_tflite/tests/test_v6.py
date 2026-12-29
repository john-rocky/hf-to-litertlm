"""Acceptance regressions. All models are local FlatBuffers."""
import json
import math
from pathlib import Path

from flatbuffers import flexbuffers
import numpy as np
import pytest

from faster_tflite import auto, pipeline
from faster_tflite.cli import parser
from faster_tflite.model import Model, OP, TYPE, op_name, small_weights
from faster_tflite.runtime import worst_db
from test_bundle import pack
from test_cut import small_graph
from test_fit16 import scalar
from test_fuse import attention_graph
from test_pipeline import chain, mul
from test_tool import Builder, S, cli, fc


@pytest.mark.parametrize("window", [4, 6])
def test_last_live_pool_window(tmp_path, window):
    _, x, _, add, files = small_graph(tmp_path, (1, 8, 1, 1))
    pool = S.Pool2DOptionsT(padding=S.Padding.SAME, strideH=2, strideW=1, filterHeight=window, filterWidth=1)
    y = add(OP.AVERAGE_POOL_2D, [x], (1, 4, 1, 1), pool)
    src, dst = files(x, y if window == 4 else add(OP.NEG, [y], (1, 4, 1, 1)))
    data = np.array([1, 2, 3, 0, 0, 0, 0, 0], "f").reshape(1, 8, 1, 1)
    case = tmp_path / "data.npz"
    np.savez(case, x=data, valid=3)
    assert cli("cut", src, dst, "8=4", "--inputs", case) == 1
    assert not dst.exists()
    form = auto.Form("main", "main", [("example", {"x": data}, 3)], 8, 4, work=tmp_path)
    assert auto.compare(src, dst.with_suffix(".failed.tflite"), [form], "cpu")["db"] < 60


def test_bundle_pool(tmp_path, pack):
    _, x, _, add, files = small_graph(tmp_path, (1, 64, 1, 1))
    pool = S.Pool2DOptionsT(padding=S.Padding.SAME, strideH=2, strideW=1, filterHeight=4, filterWidth=1)
    src, dst = files(x, add(OP.AVERAGE_POOL_2D, [x], (1, 32, 1, 1), pool))
    case = tmp_path / "pool.npz"
    data = np.zeros((1, 64, 1, 1), "f")
    data[:, 14] = 5
    np.savez(case, x=data, valid=15)
    assert cli("bundle", pack({"text_encoder": src}), dst, "--lengths", 16, "--inputs", case) == 2
    assert not dst.exists()


@pytest.mark.parametrize("dims, width", [((8, 2), 1), ((3, 8), 2)])
def test_narrowed_coordinate(tmp_path, dims, width):
    b, x, _, add, files = small_graph(tmp_path, dims)
    ids = b.tensor("ids", (1, width), TYPE.INT32)
    b.graph.inputs.append(ids)
    src, dst = files(x, add(OP.GATHER_ND, [x, ids], (1, *dims[width:]), S.GatherNdOptionsT()))
    assert cli("cut", src, dst, "8=4") == 1
    assert not dst.exists() and dst.with_suffix(".unchecked.tflite").exists()
    case = tmp_path / "inside.npz"
    np.savez(case, x=np.arange(np.prod(dims), dtype="f").reshape(dims), ids=np.ones((1, width), "i"))
    assert cli("cut", src, dst, "8=4", "--inputs", case) == 0


@pytest.mark.parametrize("kind", [OP.GATHER, OP.EMBEDDING_LOOKUP, OP.SLICE])
def test_runtime_position(tmp_path, kind):
    b, x, const, add, files = small_graph(tmp_path)
    ids = b.tensor("ids", (1,), TYPE.INT32)
    b.graph.inputs.append(ids)
    if kind == OP.GATHER:
        y = add(kind, [x, ids], (1,), S.GatherOptionsT(axis=0))
    elif kind == OP.EMBEDDING_LOOKUP:
        b.graph.tensors[x].shape = [8, 2]
        y = add(kind, [ids, x], (1, 2))
    else:
        y = add(kind, [x, ids, const("size", [1])], (1,), S.SliceOptionsT())
    src, dst = files(x, y)
    assert cli("cut", src, dst, "8=4") == 1
    assert not dst.exists() and dst.with_suffix(".unchecked.tflite").exists()


@pytest.mark.parametrize("branch", ["log", "rounding", "downstream", "mask"])
def test_norm_scope(tmp_path, branch, capsys):
    b, x, const, add, files = small_graph(tmp_path, (2,))
    y = add(OP.SQRT, [add(OP.MUL, [x, x], (2,))], (2,))
    magnitude = 70000
    if branch == "log":
        z = add(OP.LOG, [y], (2,))
    elif branch == "rounding":
        large = scalar(b, 2048)
        z = add(OP.SUB, [add(OP.ADD, [y, large], (2,)), large], (2,))
        magnitude = 1
    elif branch == "downstream":
        product = add(OP.MUL, [y, scalar(b, 32)], (2,))
        z = add(OP.TANH, [product], (2,))
        magnitude = 3000
    else:
        mask = const("mask", [-np.inf, 0], TYPE.FLOAT32)
        z = add(OP.SOFTMAX, [add(OP.ADD, [x, mask], (2,))], (2,), S.SoftmaxOptionsT(beta=1.))
        magnitude = 1024
    src, dst = files(y, z)
    np.savez(tmp_path / "cal.npz", x=np.array([1000, 1000], "f"))
    np.savez(tmp_path / "held.npz", x=np.array([magnitude, 1000 if branch != "rounding" else 1], "f"))
    status = cli("norm", src, dst, "--inputs", tmp_path / "cal.npz", "--check-inputs", tmp_path / "held.npz")
    if branch == "mask":
        assert status == 0 and dst.exists()
    else:
        assert status == 2 and not dst.exists()
        if branch == "downstream":
            assert "float16 range" in capsys.readouterr().err


@pytest.mark.parametrize("stages", [2, 3])
def test_pipeline_rollback(tmp_path, monkeypatch, stages):
    args = list(chain(tmp_path, 16))
    if stages == 3:
        args.insert(3, mul(tmp_path, "c.tflite", 1/8192))
        args[2].rename(tmp_path / "old")
        mul(tmp_path, "b.tflite", 1)
        args[5].write_text(json.dumps([["a.tflite", "y", "b.tflite", "x"], ["b.tflite", "y", "c.tflite", "x"]]))
    issued = []
    publish = pipeline.publish

    def fail(path, dest):
        issued.append(dest)
        if dest.name == ("b.tflite" if stages == 2 else "c.tflite"):
            raise OSError("injected link failure")
        publish(path, dest)

    monkeypatch.setattr(pipeline, "publish", fail)
    assert cli(*args) == 2
    assert len(issued) >= 2 and not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize("extra", [False, True])
def test_extreme_doubles(tmp_path, extra):
    def make(path, sign):
        b = Builder()
        x = b.tensor("x", (1,))
        data = np.array([sign * np.finfo("d").max, 2] if extra else [sign * np.finfo("d").max])
        v = b.tensor("v", data.shape, TYPE.FLOAT64, data)
        y = x
        if extra:
            y = b.tensor("neg", (1,))
            b.op(OP.NEG, [x], y)
        b.graph.inputs, b.graph.outputs = [x], [y, v]
        return b.save(path)

    left, right = make(tmp_path / "a", 1), make(tmp_path / "b", -1)
    form = auto.Form("main", "main", [("data", {"x": np.ones(1, "f")}, None)], work=tmp_path)
    with np.errstate(over="raise", invalid="raise"):
        result = auto.compare(left, right, [form], "cpu")
    assert result["db"] == pytest.approx(-6.020599913)
    assert worst_db([math.inf, math.nan, 40]) == -math.inf


@pytest.mark.parametrize("dtype", [TYPE.INT16, TYPE.UINT8])
def test_integer_link(tmp_path, dtype):
    args = chain(tmp_path, 17)
    for i, before, after in [(1, TYPE.FLOAT32, dtype), (2, dtype, TYPE.FLOAT32)]:
        b = Builder()
        x, y = b.tensor("x", (1, 2), before), b.tensor("y", (1, 2), after)
        b.op(OP.CAST, [x], y, S.CastOptionsT(inDataType=before, outDataType=after))
        if dtype == TYPE.UINT8 and i == 2:
            z = b.tensor("negative", (1, 2))
            b.op(OP.NEG, [y], z)
            y = z
        b.graph.inputs, b.graph.outputs = [x], [y]
        args[i].rename(tmp_path / str(i))
        b.save(args[i])
    np.savez(tmp_path / "cal.npz", x=np.array([[60, 63]], "f"))
    np.savez(tmp_path / "held.npz", x=np.array([[62.999, 63.999]], "f"))
    assert cli(*args) == 2
    assert cli(*args, "--allow-linked-difference", "a.tflite/no") == 2
    assert cli(*args, "--allow-linked-difference", "a.tflite/y") == 0


@pytest.mark.parametrize("kind", [TYPE.INT8, TYPE.INT4])
def test_decoded_filter(tmp_path, kind):
    b = Builder()
    x = b.tensor("x", (1, 4))
    raw = b.tensor("raw", (1, 4), kind, np.ones(2 if kind == TYPE.INT4 else 4, "b"))
    b.graph.tensors[raw].quantization = S.QuantizationParametersT(scale=[.25], zeroPoint=[0])
    w, y = b.tensor("weights", (1, 4)), b.tensor("y", (1, 1))
    b.op(OP.DEQUANTIZE, [raw], w, S.DequantizeOptionsT())
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    assert small_weights(b.model)
    assert cli("cpu16", b.save(tmp_path / "src"), tmp_path / "dst") == 2


def test_double_dash():
    p = parser()
    cut = p.parse_args("cut -- -old -new 8=4".split())
    assert (cut.src, cut.dst, cut.length) == ("-old", "-new", ["8=4"])
    for command in ["time", "fit16"]:
        assert list(map(str, p.parse_args([command, "--", "-a", "-b"]).files)) == ["-a", "-b"]


def test_composite_entry(tmp_path):
    b, body = Builder(), Builder()
    body.model = b.model
    b.model.subgraphs.append(body.graph)
    dims = (1, 1, 5, 3)
    for graph in (b, body):
        graph.graph.inputs = [graph.tensor("x", dims)]
        graph.graph.outputs = [graph.tensor("y", dims)]
    b.op(OP.STABLEHLO_COMPOSITE, [0], 1)
    op = b.graph.operators[0]
    op.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
    op.builtinOptions2 = S.StableHLOCompositeOptionsT(
        name=b"example.transpose", decompositionSubgraphIndex=1, compositeAttributes=list(flexbuffers.Dumps({})))
    a = body.tensor("a", (1, 3, 1, 5))
    for src, dst, order in [(0, a, [0, 3, 1, 2]), (a, 1, [0, 2, 3, 1])]:
        p = body.tensor("perm", (4,), TYPE.INT32, np.array(order, "i"))
        body.op(OP.TRANSPOSE, [src, p], dst, S.TransposeOptionsT())
    src, dst = b.save(tmp_path / "src"), tmp_path / "dst"
    from copy import copy
    alias = copy(b.model.signatureDefs[0])
    alias.signatureKey, alias.subgraphIndex = b"body", 1
    b.model.signatureDefs.append(alias)
    b.save(src, named=False)
    assert cli("layout", src, dst, "--signature", "body") == 0
    model = Model(dst)
    index = model.model.subgraphs[0].operators[0].builtinOptions2.decompositionSubgraphIndex
    assert index != model.signatures["body"].graph
    assert [op_name(model.model, o) for o in model.model.subgraphs[index].operators] == ["TRANSPOSE"] * 2


def test_attention_limit(tmp_path, capsys):
    src = attention_graph(keys=2050).save(tmp_path / "src")
    assert cli("fuse", src, tmp_path / "default", "--parts", "attention") == 0
    assert "2050 keys exceed --max-keys 2048" in capsys.readouterr().out
    assert cli("fuse", src, tmp_path / "more", "--parts", "attention", "--max-keys", 2050) == 0
    assert "attention matched 1 of 1" in capsys.readouterr().out
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    assert "2,048" in readme


def test_forms_memory(tmp_path, capsys):
    a = fc(tmp_path / "a")
    assert cli("join", tmp_path / "two", f"a={a}", f"b={a}") == 0
    assert cli("cpu16", tmp_path / "two", tmp_path / "marked") == 0
    assert "2 forms × weights" in capsys.readouterr().out


def test_fit_without_held_must_simulate_every_output(tmp_path):
    b = Builder()
    x, large, scaled, raw, lost = [b.tensor(name, (2,)) for name in ("x", "large", "scaled", "raw", "lost")]
    b.op(OP.MUL, [x, scalar(b, 8192)], large)
    b.op(OP.MUL, [large, scalar(b, 1/8192)], scaled)
    bias = scalar(b, 8192)
    b.op(OP.ADD, [x, bias], raw)
    b.op(OP.SUB, [raw, bias], lost)
    b.graph.inputs, b.graph.outputs = [x], [scaled, lost]
    np.savez(tmp_path / "cal.npz", x=np.array([16, 1], "f"))
    assert cli("fit16", b.save(tmp_path / "src"), tmp_path / "out", "--inputs", tmp_path) == 2
    assert not (tmp_path / "out").exists()


def test_auto_report_failure_rolls_back_model(tmp_path, monkeypatch):
    from faster_tflite import model

    src = fc(tmp_path / "src.tflite", 16)
    out = tmp_path / "trial"
    link = model.os.link

    def fail(old, new):
        if new == out / "report.md":
            raise OSError("injected report failure")
        link(old, new)

    monkeypatch.setattr(model.os, "link", fail)
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
    assert cli("auto", src, "--out", out) == 2
    assert not list(out.iterdir())

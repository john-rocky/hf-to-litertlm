"""Regression cases for shortened forms, verification and replay."""
from copy import copy
import json
import shlex
import subprocess

import numpy as np
from flatbuffers import flexbuffers

from faster_tflite import auto
from faster_tflite.cli import parser
from faster_tflite.half_cpu import runner
from faster_tflite.model import Model, OP, TYPE, op_name, shape, write_verified
from faster_tflite.runtime import CpuRunner
from test_fuse import attention_graph, glu_graph
from test_tool import Builder, S, cli, fc


def test_flat_sum(tmp_path):
    b = Builder()
    x = b.tensor("x", (8, 4, 2))
    axis = b.tensor("axis", (), TYPE.INT32, np.array(0, "i"))
    reduced, y = b.tensor("sum", (4, 2)), b.tensor("y", (8,))
    b.op(OP.SUM, [x, axis], reduced, S.ReducerOptionsT())
    b.op(OP.RESHAPE, [reduced], y, S.ReshapeOptionsT(newShape=[8]))
    b.graph.inputs, b.graph.outputs = [x], [y]
    data = np.zeros((8, 4, 2), "f")
    data[0, 0, 0] = data[7, 0, 1] = 1
    case = tmp_path / "input.npz"
    np.savez(case, x=data, valid=1)
    src, dst = b.save(tmp_path / "src"), tmp_path / "out"
    assert cli("cut", src, dst, "8=4", "4=2", "--inputs", case) == 1
    form = auto.Form("main", "main", [("case", {"x": data}, 1)], 8, 4,
                     work=tmp_path, joint=((8, 4), (4, 2)))
    assert auto.compare(src, tmp_path / "out.failed", [form], "cpu")["db"] < 4


def test_abs_overflow(tmp_path):
    b = Builder()
    x, sq, y = [b.tensor(name, (1,)) for name in ("x", "sq", "y")]
    b.op(OP.SQUARE, [x], sq)
    b.op(OP.SQRT, [sq], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    case, dst = tmp_path / "input.npz", tmp_path / "out"
    np.savez(case, x=np.array([70000], "f"))
    assert cli("norm", b.save(tmp_path / "src"), dst, "--inputs", case) == 2
    assert not dst.exists()


def test_runtime_start(tmp_path):
    b = Builder()
    x, y = b.tensor("x", (8,)), b.tensor("y", (8,))
    update = b.tensor("update", (2,), data=np.array([3, 5], "f"))
    start = b.tensor("start", (1,), TYPE.INT32)
    b.op(OP.DYNAMIC_UPDATE_SLICE, [x, update, start], y)
    b.graph.inputs, b.graph.outputs = [x, start], [y]
    src, dst = b.save(tmp_path / "src"), tmp_path / "out"
    status = cli("cut", src, dst, "8=4")
    case = tmp_path / "input.npz"
    np.savez(case, x=np.zeros(8, "f"), start=np.array([5], "i"))
    assert cli("cut", src, tmp_path / "real", "8=4", "--inputs", case) == 1
    assert status == 1 and (tmp_path / "out.unchecked").exists()


def test_missing_form(tmp_path):
    def unary(name, length, kind):
        b = Builder()
        x, y = b.tensor("x", (length,)), b.tensor("y", (length,))
        b.op(kind, [x], y)
        b.graph.inputs, b.graph.outputs = [x], [y]
        return b.save(tmp_path / name)

    old, new = tmp_path / "old", tmp_path / "new"
    a = unary("a", 8, OP.NEG)
    for path, kind in [(old, OP.NEG), (new, OP.ABS)]:
        assert cli("join", path, f"A={a}", f"B={unary(path.name + 'b', 4, kind)}") == 0
    one, two = tmp_path / "A.npz", tmp_path / "B.npz"
    np.savez(one, x=np.ones(8, "f"))
    np.savez(two, x=np.ones(4, "f"))
    args = ("check", old, new, "--inputs", one)
    assert cli(*args, two) == 1
    assert cli(*args) == 2
    assert cli(*args, "--unmeasured") == 0


def test_empty_outputs(tmp_path):
    model = Model(fc(tmp_path / "full")).model
    model.signatureDefs[0].outputs = []
    model.subgraphs[0].outputs = []
    src = write_verified(tmp_path / "src", model).path
    case, dst = tmp_path / "input.npz", tmp_path / "out"
    np.savez(case, x=np.ones((5, 4), "f"))
    assert cli("int8", src, dst, "--inputs", case) == 2
    assert not dst.exists()


def test_half_composite(tmp_path):
    b, body = Builder(), Builder()
    body.model = b.model
    b.model.subgraphs.append(body.graph)
    for graph, kind in [(b, OP.STABLEHLO_COMPOSITE), (body, OP.NEG)]:
        x, y = graph.tensor("x", (2,)), graph.tensor("y", (2,))
        graph.op(kind, [x], y)
        graph.graph.inputs, graph.graph.outputs = [x], [y]
    op = b.graph.operators[0]
    op.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
    op.builtinOptions2 = S.StableHLOCompositeOptionsT(
        name=b"example.neg", decompositionSubgraphIndex=1, compositeAttributes=list(flexbuffers.Dumps({})))
    source = Model(b.save(tmp_path / "src"))
    half = runner(source, source.signatures["main"])
    np.testing.assert_array_equal(half.call({"x": np.ones(2, "f")})["y"], [-1, -1])


def test_depthwise(tmp_path, capsys):
    b = Builder()
    dims = (1, 2, 2, 2)
    x, y = b.tensor("x", dims), b.tensor("y", dims)
    w = b.tensor("w", (1, 1, 1, 2), data=np.array([2, 3], "f"))
    bias = b.tensor("bias", (2,), data=np.zeros(2, "f"))
    b.op(OP.DEPTHWISE_CONV_2D, [x, w, bias], y,
         S.DepthwiseConv2DOptionsT(depthMultiplier=1, strideW=1, strideH=1))
    b.graph.inputs, b.graph.outputs = [x], [y]
    dst = tmp_path / "out"
    assert cli("int8", b.save(tmp_path / "src"), dst, "--ops", "DEPTHWISE_CONV_2D") == 0
    assert capsys.readouterr().out.count("XNNPACK") == 1
    model = Model(dst)
    output = CpuRunner(model, model.signatures["main"]).call({"x": np.ones(dims, "f")})
    np.testing.assert_allclose(output["y"], np.broadcast_to([2, 3], dims), rtol=1e-6)


def test_cut_order(tmp_path):
    src = tmp_path / "src"
    assert cli("join", src, f"A={fc(tmp_path / 'fc', 8)}") == 0
    assert cli("cut", src, tmp_path / "out", "--min-db", 60, "8=4", "--signature", "A") == 0


def test_option_order():
    commands = parser()
    for line in ("auto --minutes 1 OLD --out NEW", "look --operators OLD",
                 "int8 OLD --min-db 32 NEW --inputs a.npz", "cpu16 OLD --min-db 60 NEW",
                 "layout OLD --min-db 60 NEW --signature A", "fuse OLD --max-keys 2049 NEW --signature A",
                 "check OLD --min-db 60 NEW --unmeasured", "time OLD --threads 1 NEW",
                 "fit16 OLD --margin 2 NEW --inputs a.npz"):
        args = commands.parse_args(line.split())
        if hasattr(args, "files"):
            assert list(map(str, args.files)) == ["OLD", "NEW"]


def masked(tmp_path, monkeypatch):
    b, inputs = Builder(), {}
    for name, length in [("aux", 16), ("text", 32)]:
        dims = (1, length)
        x, y = b.tensor(name, dims), b.tensor("out_" + name, dims)
        mask = b.tensor(name + "_mask", dims, TYPE.BOOL)
        b.graph.inputs.extend([x, mask])
        b.graph.outputs.append(y)
        b.op(OP.NEG, [x], y)
        inputs[name], inputs[name + "_mask"] = np.ones(dims, "f"), np.zeros(dims, bool)
    train, held = tmp_path / "train.npz", tmp_path / "held.npz"
    for path, length in [(train, 8), (held, 16)]:
        inputs["text_mask"][0, :length] = True
        np.savez(path, **inputs, valid=length)
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto.Run, "offer_cpu16", lambda *args: None)
    monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    return b.save(tmp_path / "src"), train, held


def test_replay(tmp_path, monkeypatch):
    src, train, _ = masked(tmp_path, monkeypatch)
    out = tmp_path / "out"
    assert cli("auto", src, "--out", out, "--inputs", train) == 0
    data = json.loads((out / "report.json").read_text())
    assert any("16=1 32=8" in cmd for cmd in data["commands"])
    for command in data["commands"]:
        args = shlex.split(command)
        if args[0] in ("mkdir", "cp"):
            subprocess.run(args, check=True)
        else:
            assert cli(*args[3:]) == 0
    assert (out / data["file"]).read_bytes() == (out / "replay" / data["file"]).read_bytes()


def test_key_notice(tmp_path, monkeypatch, capsys):
    src = attention_graph(keys=2049).save(tmp_path / "src")
    monkeypatch.setattr(auto, "SPEED", ("attention",))
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    monkeypatch.setattr(auto.Run, "lengths", lambda self: None)
    assert cli("auto", src, "--out", tmp_path / "out") == 0
    log = capsys.readouterr().out
    assert "2049 keys exceed --max-keys 2048" in log
    assert any("faster.py fuse" in line and "--max-keys 2049" in line for line in log.splitlines())


def test_mask_plan(tmp_path, monkeypatch):
    src, train, held = masked(tmp_path, monkeypatch)
    plans = []

    def record(self, *args, **kwargs):
        if kwargs.get("masked"):
            plans.append(kwargs["joint"])

    monkeypatch.setattr(auto.Run, "shorten", record)
    for i, flags in enumerate([[], ["--check-inputs", held], ["--shortest", 50]]):
        assert cli("auto", src, "--out", tmp_path / str(i), "--inputs", train, *flags) == 0
    assert plans == [{16: 1, 32: 8}] * 2


def alias_source(path):
    model = Model(path).model
    alias = copy(model.signatureDefs[0])
    alias.signatureKey = b"also"
    model.signatureDefs.append(alias)
    return write_verified(path.with_suffix(".shared"), model).path


def test_shared_cut(tmp_path):
    src, dst = alias_source(fc(tmp_path / "fc", 8)), tmp_path / "short"
    assert cli("cut", src, dst, "8=4", "--signature", "main") == 0
    model = Model(dst)
    for key, length in [("main", 4), ("also", 8)]:
        sig = model.signatures[key]
        assert shape(model.model.subgraphs[sig.graph].tensors[sig.inputs["x"]]) == (length, 4)


def test_shared_fuse(tmp_path):
    src, dst = alias_source(glu_graph().save(tmp_path / "glu")), tmp_path / "fused"
    assert cli("fuse", src, dst, "--parts", "glu", "--signature", "main") == 0
    model = Model(dst)
    for key, fused in [("main", True), ("also", False)]:
        ops = model.model.subgraphs[model.signatures[key].graph].operators
        assert any(op_name(model.model, op) == "STABLEHLO_COMPOSITE" for op in ops) == fused


def test_shared_layout(tmp_path):
    b = Builder()
    dims = (1, 1, 5, 3)
    x, y = b.tensor("x", dims), b.tensor("y", dims)
    a = b.tensor("a", (1, 3, 1, 5))
    for src, dst, order in [(x, a, [0, 3, 1, 2]), (a, y, [0, 2, 3, 1])]:
        p = b.tensor("perm", (4,), TYPE.INT32, np.array(order, "i"))
        b.op(OP.TRANSPOSE, [src, p], dst, S.TransposeOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    src, dst = alias_source(b.save(tmp_path / "single")), tmp_path / "out"
    assert cli("layout", src, dst, "--signature", "main") == 0
    result = Model(dst)

    def kinds(key):
        graph = result.model.subgraphs[result.signatures[key].graph]
        return [op_name(result.model, op) for op in graph.operators]

    assert kinds("main") == ["RESHAPE"]
    assert kinds("also") == ["TRANSPOSE", "TRANSPOSE"]

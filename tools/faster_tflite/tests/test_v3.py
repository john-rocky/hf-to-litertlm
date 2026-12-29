"""End-to-end checks of stable arithmetic, tracing and multi-axis forms."""

import json

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite import auto, segments
from faster_tflite.model import Model, op_name, shape
from faster_tflite.transforms import join
from test_tool import Builder, cli, fc

B = S.BuiltinOperator


def functions(path, *, shared=False, fused=False, value=1.0):
    b = Builder()
    dims = (4,)
    x = b.tensor("x", dims)
    one = b.tensor("one", (), data=np.array(value, "f"))
    b.graph.inputs = [x]

    def apply(name, kind, *args, options=None):
        y = b.tensor(name, dims)
        b.op(kind, list(args), y, options)
        return y

    exp = apply("exp", B.EXP, x)
    plus = apply("plus", B.ADD, one, exp, options=S.AddOptionsT(fusedActivationFunction=3 if fused else 0))
    soft = apply("soft", B.LOG, plus)
    minus = apply("minus", B.NEG, x)
    denom = apply("denom", B.ADD, apply("inverse", B.EXP, minus), one)
    sigmoid = apply("sigmoid", B.DIV, one, denom)
    magnitude = apply("magnitude", B.SQRT, apply("sq", B.MUL, x, x))
    b.graph.outputs = [soft, sigmoid, magnitude] + ([exp] if shared else [])
    return b.save(path)


@pytest.mark.parametrize("command", ["norm", "fit16", "cpu16"])
def test_stable_arithmetic(tmp_path, command):
    src = functions(tmp_path / "full")
    dst, case = tmp_path / "out", tmp_path / "sample.npz"
    x = np.array([32, -32, 0, 1.25], "f")
    np.savez(case, x=x)
    assert cli(command, src, dst, "--inputs", case) == 0
    result = Model(dst)
    names = [op_name(result.model, op) for op in result.model.subgraphs[0].operators]
    assert names.count("EXP") == 1 and "LOGISTIC" in names and "MAXIMUM" in names and "SQRT" not in names
    assert cli("check", src, dst, "--inputs", case, "--backend", "cpu16") == 0
    from faster_tflite.stable import stabilize
    assert stabilize(result.model, [0]) == 0


@pytest.mark.parametrize("kwargs", [{"shared": True}, {"fused": True}, {"value": 1.01}])
def test_unsafe_softplus_skipped(tmp_path, kwargs):
    from faster_tflite.stable import stabilize
    source = Model(functions(tmp_path / "model", **kwargs))
    stabilize(source.model, [0])
    assert "MAXIMUM" not in [op_name(source.model, op) for op in source.model.subgraphs[0].operators]


def test_large_residual(tmp_path):
    from test_tool import normalization
    src = normalization(tmp_path / "full", dims=(1, 768), eps=1.e-5)
    case, dst = tmp_path / "data.npz", tmp_path / "short"
    x = np.ones((1, 768), "f")
    x[0, 0] = -1300
    np.savez(case, x=x)
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    assert cli("check", src, dst, "--inputs", case) == 0


def test_partial_check_and_bad_case(tmp_path, capsys):
    src = fc(tmp_path / "single")
    both = tmp_path / "both"
    join(both, [f"first={src}", f"other={src}"])
    good, bad = tmp_path / "good.npz", tmp_path / "bad.npz"
    np.savez(good, **{"other/x": np.ones((5, 4), "f")})
    np.savez(bad, **{"first/x": np.ones((2, 3), "f")})
    assert cli("check", both, both, "--inputs", good, "--unmeasured") == 0
    out = capsys.readouterr().out
    assert "first/first not checked" in out and "other/other good.npz" in out
    assert cli("check", both, both, "--inputs", good, bad) == 2
    assert cli("check", both, both, "--inputs", bad) == 2


@pytest.mark.parametrize("block", [False, True])
def test_tap_delegate_retry(tmp_path, monkeypatch, capsys, block):
    src = functions(tmp_path / "full")
    case = tmp_path / "case.npz"
    np.savez(case, x=np.array([1., 0., -2., 2.], "f"))
    original = segments._runner
    if block:
        monkeypatch.setattr(segments, "BLOCK_BYTES", 128)

    def fail(model, sig, tap, work, *, reference=False):
        if not reference:
            raise RuntimeError("XNNPACK node 107 failed to invoke")
        return original(model, sig, tap, work, reference=True)

    monkeypatch.setattr(segments, "_runner", fail)
    assert cli("check", src, src, "--inputs", case, "--tap") == 0
    out = capsys.readouterr().out
    assert "without delegates" in out and "tapped 9 float outputs" in out
    if block:
        assert cli("look", src, "--inputs", case) == 0
        assert "Range scan for default failed with XNNPACK" in capsys.readouterr().out


def test_multi_cut_and_forms(tmp_path):
    b = Builder()
    dims = (8, 4, 8)
    x, y = b.tensor("x", dims), b.tensor("y", dims)
    b.op(B.NEG, [x], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    src, dst = b.save(tmp_path / "src"), tmp_path / "dst"
    assert cli("cut", src, dst, "8=4", "4=1") == 2
    assert cli("cut", src, dst, "8=4", "8=1", "--axis", "x:0") == 2
    assert cli("cut", src, dst, "8=4", "4=1", "--axis", "x:0") == 0
    assert shape(Model(dst).model.subgraphs[0].tensors[x]) == (4, 1, 8)
    spec, joined, case = tmp_path / "forms.json", tmp_path / "forms", tmp_path / "case.npz"
    spec.write_text(json.dumps({"both": {"8": 4, "4": 1}, "rows": ["main", {"8": 3}]}))
    np.savez(case, x=np.ones(dims, "f"), valid=3)
    assert cli("cut", src, joined, "--forms", spec, "--axis", "x:0", "--inputs", case) == 0
    model = Model(joined)
    assert list(model.signatures) == ["main", "both", "rows"]
    assert [shape(g.tensors[x]) for g in model.model.subgraphs] == [dims, (4, 1, 8), (3, 4, 8)]


def test_multi_cut_failed_outputs(tmp_path):
    b = Builder()
    x, y = b.tensor("x", (8, 4)), b.tensor("y", (8,))
    axis = b.tensor("axis", (), S.TensorType.INT32, np.array(1, np.int32))
    b.op(B.MEAN, [x, axis], y, S.ReducerOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    case, spec = tmp_path / "data.npz", tmp_path / "spec.json"
    np.savez(case, x=np.arange(32, dtype="f").reshape(8, 4))
    spec.write_text('{"pass":{"8":4},"fail":{"8":4,"4":1}}')
    assert cli("cut", b.save(tmp_path / "src"), tmp_path / "out", "--forms", spec, "--inputs", case) == 1
    assert not (tmp_path / "out").exists() and (tmp_path / "out.failed").exists()


def test_empty_masks_and_auto(tmp_path, monkeypatch, capsys):
    from test_auto import run
    b, values = Builder(), {}
    for label, n in (("voice", 16), ("style", 32), ("text", 8)):
        x = b.tensor(label, (1, n))
        mask = b.tensor(label + "_mask", (1, n), S.TensorType.BOOL)
        y = b.tensor("out_" + label, (1, n))
        b.graph.inputs.extend([x, mask])
        b.graph.outputs.append(y)
        b.op(B.NEG, [x], y)
        values[label] = np.ones((1, n), "f")
        values[label + "_mask"] = np.zeros((1, n), bool)
    src = b.save(tmp_path / "src.tflite")
    cases = [tmp_path / f"{i}.npz" for i in range(2)]
    for i, case in enumerate(cases):
        values["text_mask"][0, 7] = bool(i)
        np.savez(case, **values)
    assert cli("look", src, "--inputs", *cases) == 0
    assert "voice, style empty in all 2" in capsys.readouterr().out
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto.Run, "offer_cpu16", lambda *args: None)
    monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    data, rows = run(src, "--inputs", *cases)
    assert rows["cut 16=1 32=1"]["result"] == "faster"
    assert rows["final check"]["result"] == "verified"
    assert "main-masked-16to1-32to1" in Model(tmp_path / "out" / data["file"]).signatures


@pytest.mark.parametrize("axis,shared,expected", [(-1, False, 1), (0, False, 0), (1, True, 0)])
def test_manual_softmax(tmp_path, axis, shared, expected):
    from faster_tflite.stable import stabilize
    b = Builder()
    x, exp, y = (b.tensor(name, (2, 2)) for name in ("x", "exp", "y"))
    total = b.tensor("total", (1, 2) if axis == 0 else (2, 1))
    dim = b.tensor("axis", (), S.TensorType.INT32, np.array(axis, "i"))
    b.op(B.EXP, [x], exp)
    b.op(B.SUM, [exp, dim], total, S.ReducerOptionsT(keepDims=True))
    b.op(B.DIV, [exp, total], y)
    b.graph.inputs, b.graph.outputs = [x], [y, exp] if shared else [y]
    src, case = b.save(tmp_path / "full"), tmp_path / "data.npz"
    assert stabilize(Model(src).model, [0]) == expected
    if expected:
        np.savez(case, x=np.array([[32, 30], [-32, -32]], "f"))
        assert cli("cpu16", src, tmp_path / "result", "--inputs", case) == 0


def test_auto_joint_random(tmp_path, monkeypatch):
    from test_auto import run
    b = Builder()
    x, y = b.tensor("x", (16, 32)), b.tensor("y", (16, 32))
    b.op(B.NEG, [x], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    data, rows = run(b.save(tmp_path / "joint.tflite"))
    assert rows["cut 16=8 32=16"]["result"] == "faster"
    assert rows["final check"]["result"] == "verified"
    assert "main-joint-16to8-32to16" in Model(tmp_path / "out" / data["file"]).signatures


def test_valid_never_hides_secondary_output_errors(tmp_path):
    b = Builder()
    x = b.tensor("x", (8, 4))
    axis = b.tensor("axis", (), S.TensorType.INT32, np.array(0, "i"))
    y = b.tensor("y", (4,))
    b.op(B.SUM, [x, axis], y, S.ReducerOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    values = np.zeros((8, 4), "f")
    values[0, 0] = values[7, 1] = 1
    case = tmp_path / "case.npz"
    np.savez(case, x=values, valid=1)
    assert cli("cut", b.save(tmp_path / "full"), tmp_path / "out", "8=4", "4=2", "--inputs", case) == 1


def test_tiny_offset_before_log(tmp_path):
    b = Builder()
    x, z, y = (b.tensor(name, (3,)) for name in ("x", "z", "y"))
    tiny = b.tensor("tiny", (), data=np.array(2. ** -18, "f"))
    b.op(B.ADD, [x, tiny], z)
    b.op(B.LOG, [z], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    case = tmp_path / "case.npz"
    np.savez(case, x=np.array([0, .25, 1], "f"))
    assert cli("cpu16", b.save(tmp_path / "src"), tmp_path / "out", "--inputs", case) == 0


def test_padded_comparison_and_trace(tmp_path, capsys):
    src, dst, case = fc(tmp_path / "source", 8), fc(tmp_path / "short", 3), tmp_path / "data.npz"
    np.savez(case, x=np.arange(12, dtype="f").reshape(3,4))
    assert cli("check", src, dst, "--inputs", case, "--zero-pad") == 0
    assert cli("check", dst, src, "--inputs", case, "--zero-pad") == 2
    assert cli("check", dst, dst, "--inputs", case, "--tap-all") == 0
    assert "0 FULLY_CONNECTED" in capsys.readouterr().out


def test_energy_and_active_are_diagnostics(tmp_path, capsys):
    b = Builder()
    x = b.tensor('x', (1, 3, 2))
    bias = b.tensor('bias', (1, 1, 3))
    y = b.tensor('y', (1, 3, 2))
    b.op(B.RELU, [x], y)
    b.graph.inputs, b.graph.outputs = [x, bias], [y]
    src = b.save(tmp_path / "source")
    case = tmp_path / "case.npz"
    np.savez(case, x=np.array([[[1,1],[1,1],[.00001,.00001]]], "f"), bias=np.array([[[0,0,-1e4]]], "f"))
    assert cli("check", src, src, "--backend", "cpu16", "--inputs", case, "--min-db", 120,
               "--padding-bias", "bias", "--energy") == 1
    text = capsys.readouterr().out
    assert "2 unmasked entries inf dB" in text and "pooled 1 float outputs" in text

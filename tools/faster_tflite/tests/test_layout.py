import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.layout import channels_last
from faster_tflite.model import Model, op_name, write_verified
from faster_tflite.runtime import CpuRunner
from test_tool import Builder, cli


@pytest.mark.parametrize("leaky", [False, True])
@pytest.mark.parametrize("branch,full", [(False,False), (True,False), (False,True)])
def test_channels_last(tmp_path, branch, full, monkeypatch, leaky):
    b = S.BuiltinOperator
    f = Builder()
    x = f.tensor("x", (1, 1, 5, 3))
    mask = f.tensor("mask", (5,), S.TensorType.BOOL)
    p = f.tensor("perm", (4,), S.TensorType.INT32, np.array([0, 3, 1, 2], "<i4"))
    q = f.tensor("inverse", (4,), S.TensorType.INT32, np.array([0, 2, 3, 1], "<i4"))
    a = f.tensor("a", (1, 3, 1, 5))
    f.op(b.TRANSPOSE, [x, p], a, S.TransposeOptionsT())
    dims = (1, 3, 5)
    h = f.tensor("h", dims)
    f.op(b.RESHAPE, [a], h, S.ReshapeOptionsT(newShape=list(dims)))
    addend = np.arange(15 if full else 3, dtype=np.float32).reshape(1, 3, -1)
    bias = f.tensor("bias", addend.shape, data=addend)
    z = f.tensor("z", dims)
    f.op(b.ADD, [h, bias], z, S.AddOptionsT())
    activated = z
    if leaky:
        activated = f.tensor("leaky", dims)
        f.op(b.LEAKY_RELU, [z], activated, S.LeakyReluOptionsT(alpha=0.1))
    r = f.tensor("r", dims)
    f.op(b.SELECT_V2, [mask, activated, h], r, S.SelectV2OptionsT())
    t = f.tensor("t", (1, 3, 1, 5))
    f.op(b.RESHAPE, [r], t, S.ReshapeOptionsT(newShape=[1, 3, 1, 5]))
    y = f.tensor("y", (1, 1, 5, 3))
    f.op(b.TRANSPOSE, [t, q], y, S.TransposeOptionsT())
    f.graph.inputs, f.graph.outputs = [x, mask], [y, z] if branch else [y]
    src = Model(f.save(tmp_path / "full.tflite"))
    data = {"x": (np.arange(15, dtype=np.float32) - (8 if leaky else 0)).reshape(1, 1, 5, 3),
            "mask": np.array([True, False, True, False, True])}
    expected = CpuRunner(src, src.signatures["main"]).call(data)
    graph = src.model.subgraphs[0]
    assert channels_last(src.model, graph) == int(not full)
    assert sum(op_name(src.model, op) == "TRANSPOSE" for op in graph.operators) == (2 if full else int(branch))
    out = write_verified(tmp_path / "last.tflite", src.model)
    got = CpuRunner(out, out.signatures["main"]).call(data)
    for key, value in expected.items():
        np.testing.assert_array_equal(value, got[key])

    dst, case = tmp_path / "layout.tflite", tmp_path / "data.npz"
    np.savez(case, **data)
    assert cli("layout", src.path, dst, "--signature", "main", "--inputs", case) == 2 * full
    assert dst.exists() == (not full)
    if not full and not branch:
        from faster_tflite import auto
        from test_auto import run
        monkeypatch.setattr(auto, "SPEED", ())
        monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
        monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
        _, rows = run(src.path)
        assert rows["layout"]["result"] == "faster"
        assert rows["final check"]["result"] == "verified"


def test_layout_slice(tmp_path):
    b = S.BuiltinOperator
    f = Builder()
    x = f.tensor("x", (1, 1, 7, 4))
    a = f.tensor("a", (1, 4, 1, 7))
    p = f.tensor("perm", (4,), S.TensorType.INT32, np.array([0, 3, 1, 2], "<i4"))
    q = f.tensor("inverse", (4,), S.TensorType.INT32, np.array([0, 2, 3, 1], "<i4"))
    f.op(b.TRANSPOSE, [x, p], a, S.TransposeOptionsT())
    h = f.tensor("h", (1, 4, 7))
    f.op(b.RESHAPE, [a], h, S.ReshapeOptionsT(newShape=[1, 4, 7]))
    start = f.tensor("start", (3,), S.TensorType.INT32, np.array([0, 1, 2], "<i4"))
    size = f.tensor("size", (3,), S.TensorType.INT32, np.array([-1, 3, 4], "<i4"))
    crop = f.tensor("crop", (1, 3, 4))
    f.op(b.SLICE, [h, start, size], crop, S.SliceOptionsT())
    t = f.tensor("t", (1, 3, 1, 4))
    f.op(b.RESHAPE, [crop], t, S.ReshapeOptionsT(newShape=[1, 3, 1, 4]))
    y = f.tensor("y", (1, 1, 4, 3))
    f.op(b.TRANSPOSE, [t, q], y, S.TransposeOptionsT())
    f.graph.inputs, f.graph.outputs = [x], [y]
    dst = tmp_path / "last"
    assert cli("layout", f.save(tmp_path / "src"), dst) == 0
    model = Model(dst).model
    assert all(op_name(model, op) != "TRANSPOSE" for op in model.subgraphs[0].operators)

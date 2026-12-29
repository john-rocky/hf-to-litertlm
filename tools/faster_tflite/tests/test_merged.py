"""Checks across the arithmetic, simulation and weight storage changes."""
import numpy as np
import pytest

from faster_tflite.half_cpu import native
from faster_tflite.model import Model, OP, TYPE, op_name, payload_size, schema as S
from faster_tflite.runtime import CpuRunner
from faster_tflite.transforms import join
from test_tool import Builder, cli


@pytest.mark.parametrize("amplitude,eps", [(160., None), (160., .25), (1600., 1.e-5), (1100., 1.e-5)])
def test_reduced_root_ceiling(tmp_path, amplitude, eps):
    b = Builder()
    x, sq, same = [b.tensor(n, (1, 64)) for n in ("x", "sq", "same")]
    mean, root = [b.tensor(n, (1,)) for n in ("mean", "root")]
    axis = b.tensor("axis", (), TYPE.INT32, np.array(1, "i"))
    b.op(OP.SQUARE, [x], sq)
    b.op(OP.MEAN, [sq, axis], mean, S.ReducerOptionsT())
    if eps is not None:
        c = b.tensor("eps", (), data=np.array(eps, "f"))
        var = b.tensor("var", (1,))
        b.op(OP.ADD, [mean, c], var, S.AddOptionsT())
        mean = var
    b.op(OP.RSQRT, [mean], root)
    b.op(OP.ABS, [x], same)  # another use of x, which has to keep its scale
    b.graph.inputs, b.graph.outputs = [x], [root, same]
    values = np.full((1, 64), amplitude, "f")
    if amplitude > 200:
        values[0, 1:] = 1
    src, dst, case = b.save(tmp_path / "in"), tmp_path / "out", tmp_path / "cal.npz"
    np.savez(case, x=values)
    assert cli("cpu16", src, dst, "--inputs", case, "--min-db", 40) == 0
    m = Model(dst)
    runner = CpuRunner(m, m.signatures["main"], preserve=True)
    answers = runner.call({"x": values})
    op = next(o for o in m.model.subgraphs[0].operators if op_name(m.model, o) == "RSQRT")
    assert 0 < runner.tensor(op.inputs[0]).max() <= 4096
    np.testing.assert_allclose(answers["root"], 1 / np.sqrt(np.mean(values**2) + (eps or 0)), rtol=1e-3 if native() else 1e-6)
    np.testing.assert_array_equal(answers["same"], values)


@pytest.mark.parametrize("escape", [False, True])
def test_additive_mask_private_to_softmax(tmp_path, escape, capsys):
    b = Builder()
    x, mask, scores, y = [b.tensor(n, (2,)) for n in ("x", "mask", "scores", "y")]
    valid = b.tensor("valid", (2,), TYPE.BOOL)
    fill = b.tensor("fill", (), data=np.array(-1e9, "f"))
    zero = b.tensor("zero", (), data=np.array(0., "f"))
    b.op(OP.SELECT_V2, [valid, zero, fill], mask)
    b.op(OP.ADD, [mask, x], scores, S.AddOptionsT())
    b.op(OP.SOFTMAX, [scores], y, S.SoftmaxOptionsT(beta=1.))
    b.graph.inputs, b.graph.outputs = [x, valid], [y] + ([mask] if escape else [])
    src, dst, case = b.save(tmp_path / "in"), tmp_path / "out", tmp_path / "case.npz"
    np.savez(case, x=np.array([1., 2.], "f"), valid=np.array([True, escape]))
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    m = Model(dst).model
    g = m.subgraphs[0]
    t = g.tensors[g.operators[0].inputs[2]]
    assert np.frombuffer(m.buffers[t.buffer].data, "<f4").item() == (-1e9 if escape else -32768.)
    assert ("-32768" in capsys.readouterr().out) == (not escape)


@pytest.mark.parametrize("keep_float", [False, True])
def test_quantize_shared_half_weights(tmp_path, keep_float):
    b = Builder()
    weights = np.array([[.125, -.175, .6], [0., 0., 0.]], "<f2")
    raw = b.tensor("half", weights.shape, TYPE.FLOAT16, weights)
    w = b.tensor("weights", weights.shape)
    x, y = b.tensor("x", (1, 3)), b.tensor("y", (1, 2))
    b.op(OP.DEQUANTIZE, [raw], w, S.DequantizeOptionsT())
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y] + ([w] if keep_float else [])
    part = b.save(tmp_path / "part")
    src, dst = tmp_path / "both", tmp_path / "quant"
    join(src, [f"A={part}", f"B={part}"])
    assert cli("int8", src, dst) == 0
    m = Model(dst)
    buffers = set()
    for sig in m.signatures.values():
        g = m.model.subgraphs[sig.graph]
        assert len(g.operators) == 1 + keep_float
        t = g.tensors[g.operators[-1].inputs[1]]
        assert t.type == TYPE.INT8
        buffers.add(t.buffer)
        np.testing.assert_allclose(t.quantization.scale, [float(weights[0, 2])/127, 1])
        result = CpuRunner(m, sig).call({"x": np.ones((1, 3), "f")})
        np.testing.assert_allclose(result["y"], weights.astype("f").sum(1)[None], atol=.005)
        if keep_float:
            np.testing.assert_array_equal(result["weights"], weights)
    assert len(buffers) == 1
    assert sum(bytes(b.data) == weights.tobytes() for b in m.model.buffers if payload_size(b.data)) == keep_float


@pytest.mark.parametrize("shared", [False, True])
def test_reuse_centered_difference(tmp_path, shared):
    b = Builder()
    x = b.tensor("x", (2, 4))
    axis = b.tensor("axis", (), TYPE.INT32, np.array(1, "i"))
    dims = b.tensor("dims", (2,), TYPE.INT32, np.array([2, 1], "i"))
    eps = b.tensor("eps", (), data=np.array(.01, "f"))
    zero = b.tensor("zero", (), data=np.array(0., "f"))

    def node(kind, inputs, size=(2,), opts=None):
        out = b.tensor(str(len(b.graph.tensors)), size)
        b.op(kind, inputs, out, opts)
        return out

    def column(i):
        return node(OP.RESHAPE, [i, dims], (2, 1), S.ReshapeOptionsT())

    avg = node(OP.MEAN, [x, axis], opts=S.ReducerOptionsT())
    centered = node(OP.SUB, [x, column(avg)], (2, 4))
    sq = node(OP.SQUARE, [centered], (2, 4))
    var = node(OP.MEAN, [sq, axis], opts=S.ReducerOptionsT())
    root = node(OP.RSQRT, [node(OP.ADD, [var, eps])])
    prod = node(OP.MUL, [avg, root])
    offset = column(node(OP.SUB, [zero, prod]))
    linear = node(OP.MUL, [x, column(root)], (2, 4))
    out = node(OP.ADD, [linear, offset], (2, 4))
    b.graph.inputs, b.graph.outputs = [x], [out] + ([prod] if shared else [])
    src, dst, case = b.save(tmp_path / "input"), tmp_path / "marked", tmp_path / "cal.npz"
    np.savez(case, x=np.arange(8, dtype="f").reshape(2, 4))
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    m = Model(dst).model
    last = m.subgraphs[0].operators[-1]
    assert op_name(m, last) == ("ADD" if shared else "MUL")
    if not shared:
        assert last.inputs[0] == centered


@pytest.mark.parametrize("eps", [None, 1.e-5])
def test_large_and_quiet_rows_share_one_reduction(tmp_path, eps):
    b = Builder()
    x, sq = [b.tensor(n, (2, 4)) for n in ("x", "sq")]
    mean, root = [b.tensor(n, (2,)) for n in ("mean", "root")]
    axis = b.tensor("axis", (), TYPE.INT32, np.array(1, "i"))
    b.op(OP.SQUARE, [x], sq)
    b.op(OP.MEAN, [sq, axis], mean, S.ReducerOptionsT())
    if eps:
        var = b.tensor("var", (2,))
        b.op(OP.ADD, [mean, b.tensor("eps", (), data=np.array(eps, "f"))], var, S.AddOptionsT())
        mean = var
    b.op(OP.RSQRT, [mean], root)
    b.graph.inputs, b.graph.outputs = [x], [root]
    src, dst, case = b.save(tmp_path / "in"), tmp_path / "out", tmp_path / "cal.npz"
    v = np.array([[160.] * 4, [0. if eps else .001] * 4], "f")
    np.savez(case, x=v)
    assert cli("cpu16", src, dst, "--inputs", case, "--min-db", 40) == 0
    m = Model(dst)
    runner = CpuRunner(m, m.signatures["main"], preserve=True)
    answers = runner.call({"x": v})
    op = next(o for o in m.model.subgraphs[0].operators if op_name(m.model, o) == "RSQRT")
    assert runner.tensor(op.inputs[0]).max() <= 4096
    np.testing.assert_allclose(answers["root"], 1 / np.sqrt(np.mean(v**2, axis=1) + (eps or 0)), rtol=1e-3 if native() else 1e-6)


@pytest.mark.parametrize("large,expected", [(45., 0), (46., 2)])
def test_rsqrt_lift_ceiling(tmp_path, large, expected):
    # The small square needs a factor of four. That puts the other
    # operand just below or just above the 8192 scaling ceiling.
    b = Builder()
    x, sq, y = [b.tensor(name, (2,)) for name in ("x", "square", "y")]
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.SQUARE, [x], sq)
    b.op(OP.RSQRT, [sq], y)
    case, dst = tmp_path / "case.npz", tmp_path / "out"
    values = np.array([large, .005], "f")
    np.savez(case, x=values)
    assert cli("cpu16", b.save(tmp_path / "src"), dst, "--inputs", case) == expected
    assert dst.exists() == (expected == 0)
    if not expected:
        model = Model(dst)
        runner = CpuRunner(model, model.signatures["main"], preserve=True)
        runner.invoke({"x": values})
        root = next(op for op in model.model.subgraphs[0].operators if op_name(model.model, op) == "RSQRT")
        assert runner.tensor(root.inputs[0]).max() == 8100


@pytest.mark.parametrize("peak", [20., 300.])
def test_an_angle_near_the_limit_asks_for_the_largest_inputs(tmp_path, peak, capsys):
    b = Builder()
    x, y = b.tensor("x", (1, 8)), b.tensor("y", (1, 8))
    b.op(OP.COS, [x], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    np.savez(tmp_path / "case.npz", x=np.linspace(0, peak, 8).round().astype("f")[None])
    assert cli("cpu16", b.save(tmp_path / "in"), tmp_path / "out", "--inputs", tmp_path / "case.npz") == 0
    assert ("include your largest inputs" in capsys.readouterr().out) == (peak == 300)

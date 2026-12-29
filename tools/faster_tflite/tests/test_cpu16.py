"""The mark must be readable by the plain Interpreter, including on payload files."""

import json
import zipfile

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.model import Model, append_buffer, has_cpu16, shape, write_verified
from test_split import matmul
from test_tool import cli, fc


@pytest.mark.parametrize("external", [False, True])
def test_mark_and_replace(tmp_path, external, capsys):
    src = fc(tmp_path / "source", external=external)
    with zipfile.ZipFile(src, "a") as archive:
        archive.writestr("labels.txt", "one")
    dst, again = tmp_path / "marked", tmp_path / "again"
    assert cli("cpu16", src, dst) == cli("cpu16", dst, again) == 0
    assert not has_cpu16(Model(src).model)
    assert Model(src).signatures == Model(again).signatures
    assert dst.read_bytes() == again.read_bytes()
    with zipfile.ZipFile(again) as archive:
        assert archive.read("labels.txt") == b"one"
    packed = S.Model.GetRootAs(again.read_bytes())
    assert packed.MetadataLength() == 1
    entry = packed.Metadata(0)
    assert entry.Name() == b"reduced_precision_support"
    assert packed.Buffers(entry.Buffer()).DataAsNumpy().tobytes() == b"fp16accfp16"
    assert packed.Buffers(1).Offset() > 0
    assert cli("look", again) == 0
    assert "reduced_precision_support=fp16accfp16" in capsys.readouterr().out
    for a, b in [(src, again), (again, src), (again, again)]:
        assert cli("check", a, b, "--backend", "cpu") == 0
        assert capsys.readouterr().out.count("--backend cpu16") == (b == again)


def test_replace_duplicate_marks_without_changing_shared_buffer(tmp_path):
    model = Model(fc(tmp_path / "model")).model
    old = append_buffer(model, np.frombuffer(b"fp16accfp32", np.uint8))
    model.metadata = [S.MetadataT(name=key, buffer=old)
                      for key in (b"other", b"reduced_precision_support", b"reduced_precision_support")]
    src, dst = tmp_path / "old", tmp_path / "new"
    write_verified(src, model)
    assert not has_cpu16(Model(src).model)
    assert cli("cpu16", src, dst) == 0
    result = Model(dst).model
    assert has_cpu16(result)
    assert [entry.name for entry in result.metadata] == [b"other", b"reduced_precision_support"]
    assert bytes(result.buffers[result.metadata[0].buffer].data) == b"fp16accfp32"


def test_cpu16_inputs_gate(tmp_path, capsys):
    src, dst = fc(tmp_path / "source"), tmp_path / "out"
    case = tmp_path / "data.npz"
    np.savez(case, x=np.full((5, 4), 0.12345, np.float32))
    assert cli("cpu16", src, dst, "--inputs", case, "--min-db", 120) == 2
    assert not dst.exists()
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    assert "met the 30 dB threshold" in capsys.readouterr().out


def test_constant_rhs_diagnostic(tmp_path, capsys):
    src = matmul((2, 3), (3, 4), weights="right").save(tmp_path / "matmul")
    case = tmp_path / "case.npz"
    np.savez(case, a=np.ones((2, 3), np.float32))
    dst = tmp_path / "marked"
    assert cli("cpu16", src, dst, "--inputs", case) == 2
    error = capsys.readouterr().err
    assert "BATCH_MATMUL" in error and "fc" in error
    assert not dst.exists()


def _unmarked(path):
    """A copy without the mark, for the answers in 32-bit floats. An ARM CPU obeys the mark."""
    source = Model(path)
    source.model.metadata = [e for e in source.model.metadata if e.name != b"reduced_precision_support"]
    return write_verified(path.with_name(path.name + "-float32"), source.model).path


def _normalization(path, masked, maximum, duplicate=False):
    from test_tool import Builder
    b = Builder()
    op = S.BuiltinOperator
    x = b.tensor("x", (1, 4))
    b.graph.inputs = [x]
    eps = b.tensor("epsilon", (), data=np.array(1.e-5, "<f4"))
    axis = b.tensor("axis", (1,), S.TensorType.INT32, np.array([1], "<i4"))
    mask = b.tensor("mask", (1, 4), data=np.array([1., 1., 0., 0.], "<f4"))
    ratio = b.tensor("ratio", (), data=np.array(2., "<f4"))
    for j in range(1 + duplicate):
        def node(kind, inputs, dims=(1, 4), opts=None):
            out = b.tensor(f"v{len(b.graph.tensors)}", dims)
            b.op(kind, inputs, out, opts)
            return out
        value = node(op.MUL, [mask, x]) if masked else x
        sq = node(op.SQUARE, [value])
        variance = node(op.MEAN, [sq, axis], (1, 1), S.ReducerOptionsT(keepDims=True))
        if masked:
            variance = node(op.MUL, [ratio, variance], (1, 1))
        adjusted = node(op.MAXIMUM if maximum else op.ADD, [eps, variance], (1, 1))
        root = node(op.RSQRT, [adjusted], (1, 1))
        b.graph.outputs.append(node(op.MUL, [root, x]))
    b.graph.outputs.append(node(op.NEG, [x]))
    return b.save(path)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("maximum", [False, True])
def test_pre_square_lift(tmp_path, masked, maximum, capsys):
    from faster_tflite.model import op_name
    src = _normalization(tmp_path / "norm", masked, maximum, True)
    case, silence = tmp_path / "input.npz", tmp_path / "silence.npz"
    np.savez(case, x=np.array([[1., -2., 3., -4.]], "f"))
    np.savez(silence, x=np.zeros((1, 4), "f"))
    dst = tmp_path / "repaired"
    # Epsilon would vanish even though no root input is small on the calibration case.
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    m = Model(dst).model
    g = m.subgraphs[0]
    assert len(g.operators) == len(Model(src).model.subgraphs[0].operators) + 2
    adds = [op for op in g.operators if op_name(m, op) in ("ADD", "MAXIMUM")]
    assert adds[0].inputs[0] == adds[1].inputs[0]
    assert g.operators[-1].inputs[0] == 0
    assert cli("check", src, _unmarked(dst), "--inputs", case, silence, "--min-db", 96) == 0
    assert cli("check", src, dst, "--inputs", silence, "--backend", "cpu16") == 0
    assert cli("check", src, src, "--inputs", silence, "--tap") == 1
    text = capsys.readouterr().out
    assert "RSQRT tensor" in text and "nonfinite, inputs" in text


def test_raise_epsilon_without_headroom(tmp_path, capsys):
    src = _normalization(tmp_path / "norm", True, False)
    case, silence = tmp_path / "input.npz", tmp_path / "silence.npz"
    np.savez(case, x=np.array([[90., -90., 3., -4.]], "f"))
    np.savez(silence, x=np.zeros((1, 4), "f"))
    dst = tmp_path / "out"
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    assert "Raised to" in capsys.readouterr().out
    assert cli("check", src, _unmarked(dst), "--inputs", case, "--min-db", 60) == 0
    assert cli("check", src, dst, "--inputs", silence, "--backend", "cpu16") == 0


def test_refuse_without_headroom(tmp_path, capsys):
    src = _normalization(tmp_path / "norm", True, False)
    large, small = tmp_path / "large.npz", tmp_path / "small.npz"
    np.savez(large, x=np.array([[90., -90., 3., -4.]], "f"))
    np.savez(small, x=np.array([[1.e-3, -1.e-3, 3., -4.]], "f"))
    assert cli("cpu16", src, tmp_path / "out", "--inputs", large, small) == 2
    assert "no safe k" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_signature_coverage(tmp_path, capsys):
    from faster_tflite.transforms import join
    src, dst = tmp_path / "multi", tmp_path / "out"
    one = fc(tmp_path / "one")
    join(src, [f"A={one}", f"B={one}"])
    case = tmp_path / "case.npz"
    np.savez(case, **{"A/x": np.ones((5, 4), "f")})
    assert cli("cpu16", src, dst, "--inputs", case) == 2
    assert "B have no cases and were not measured" in capsys.readouterr().err
    assert cli("cpu16", src, dst, "--inputs", case, "--unmeasured") == 0
    assert "not measured" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["LOG", "SQRT", "RSQRT", "DIV"])
def test_tiny_producer_is_scaled_before_loss(tmp_path, kind, capsys):
    from test_tool import Builder
    b = Builder()
    x = b.tensor("x", (2,))
    tiny = b.tensor("tiny", (), data=np.array(2.**-18, "<f4"))
    a = b.tensor("a", (2,))
    y = b.tensor("y", (2,))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(S.BuiltinOperator.MUL, [x, tiny], a)
    b.op(getattr(S.BuiltinOperator, kind), [x, a] if kind == "DIV" else [a], y)
    src, dst, case = b.save(tmp_path / "model"), tmp_path / "out", tmp_path / "case.npz"
    np.savez(case, x=np.array([1., 2.], "f"))
    if kind == "DIV":
        # The true quotient must also fit.
        b.graph.operators[-1].inputs[0] = b.tensor("num", (), data=np.array(0.125, "<f4"))
        src = b.save(tmp_path / "divide")
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    assert "becomes 0 on an ARM CPU" in capsys.readouterr().out
    assert cli("check", src, _unmarked(dst), "--inputs", case, "--min-db", 95) == 0


def test_tiny_graph_input_refused(tmp_path, capsys):
    from test_tool import Builder
    b = Builder()
    x, y = b.tensor("x", (2,)), b.tensor("y", (2,))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(S.BuiltinOperator.LOG, [x], y)
    case = tmp_path / "input.npz"
    np.savez(case, x=np.array([1., 1.e-5], "f"))
    assert cli("cpu16", b.save(tmp_path / "log"), tmp_path / "out", "--inputs", case) == 2
    assert "becomes 0 on an ARM CPU" in capsys.readouterr().err


def test_simulation_boundaries(tmp_path):
    from test_tool import Builder
    from faster_tflite.half_cpu import runner, NORMAL
    b = Builder()
    x = b.tensor("x", (4,))
    small = b.tensor("small", (), data=np.array(-NORMAL/2, "f"))
    added = b.tensor("added", (4,))
    b.op(S.BuiltinOperator.ADD, [x, small], added)
    half = b.tensor("half", (), data=np.array(.5, "f"))
    y = b.tensor("y", (4,))
    b.op(S.BuiltinOperator.MUL, [added, half], y)
    b.graph.inputs, b.graph.outputs = [x], [added, y]
    model = Model(b.save(tmp_path / "model"))
    r = runner(model, model.signatures["main"])
    result = r.call({"x": np.array([NORMAL, -NORMAL, NORMAL/2, 2*NORMAL], "f")})
    np.testing.assert_array_equal(result["added"], [NORMAL, -NORMAL, 0, 2*NORMAL])
    np.testing.assert_array_equal(result["y"], [0, 0, 0, NORMAL])


@pytest.mark.parametrize("kind", ["MEAN", "SUM"])
def test_fp32_reduction(tmp_path, kind):
    from test_tool import Builder
    from faster_tflite.half_cpu import runner
    b = Builder()
    x, y = b.tensor("x", (5,)), b.tensor("y", ())
    axis = b.tensor("axis", (), S.TensorType.INT32, np.array(0, "<i4"))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(getattr(S.BuiltinOperator, kind), [x, axis], y, S.ReducerOptionsT())
    model = Model(b.save(tmp_path / "reduce"))
    r = runner(model, model.signatures["main"])
    result = r.call({"x": np.array([65504, 65504, 5, -65504, -65504], "f")})
    assert result["y"] == (1 if kind == "MEAN" else 5)


def test_tap_reports_finite_loss(tmp_path, capsys):
    from test_tool import Builder
    b = Builder()
    x, y = b.tensor("x", (2,)), b.tensor("negative", (2,))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(S.BuiltinOperator.MUL, [x, b.tensor("one", (), data=np.array(1., "f"))], y)
    src = b.save(tmp_path / "model")
    case = tmp_path / "case.npz"
    np.savez(case, x=np.array([1.e-5, -2.e-5], "f"))
    assert cli("check", src, src, "--inputs", case, "--tap") == 1
    text = capsys.readouterr().out
    assert "MUL tensor 1 negative" in text and "inputs 0 x=" in text
    assert "1 finite below 25 dB" in text


def test_split_lift_preserves_outliers_and_silence(tmp_path):
    src = _normalization(tmp_path / "norm", False, False)
    dst, case = tmp_path / "out", tmp_path / "input.npz"
    np.savez(case, x=np.array([[63., 0., 0., 0.]], "f"))
    assert cli("cpu16", src, dst, "--inputs", case) == 0
    assert cli("check", src, _unmarked(dst), "--inputs", case, "--min-db", 96) == 0
    np.savez(case, x=np.zeros((1, 4), "f"))
    assert cli("check", src, dst, "--inputs", case, "--backend", "cpu16") == 0


@pytest.mark.parametrize('paired',[False,True])
def test_epsilon_split_through_reshape(tmp_path,paired):
    from test_tool import Builder
    b = Builder()
    op = S.BuiltinOperator
    x = b.tensor('x',(1,64))
    b.graph.inputs = [x]
    def emit(kind, ins, dims, opt=None):
        out = b.tensor(str(len(b.graph.tensors)),dims)
        b.op(kind,ins,out,opt)
        return out
    axis = b.tensor('axis',(1,),S.TensorType.INT32,np.array([1],'<i4'))
    eps = b.tensor('eps',(),data=np.array(1.e-6,'<f4'))
    sq = emit(op.SQUARE,[x],(1,64))
    mean = emit(op.MEAN,[sq,axis],(1,),S.ReducerOptionsT())
    var = emit(op.ADD,[mean,eps],(1,))
    dims = b.tensor('shape',(2,),S.TensorType.INT32,np.array([1,1],'<i4'))
    var = emit(op.RESHAPE,[var,dims],(1,1),S.ReshapeOptionsT())
    root = emit(op.RSQRT,[var],(1,1))
    b.graph.outputs = [emit(op.MUL,[x,root],(1,64)) if paired else root]
    path = b.save(tmp_path/'base')
    dst,case=tmp_path/'marked',tmp_path/'data.npz'
    a=np.zeros((1,64),'f')
    a[0,0]=100
    np.savez(case,x=a)
    assert cli('cpu16',path,dst,'--inputs',case)==0
    from faster_tflite.half_cpu import native
    # An ARM CPU runs the marked file in 16-bit floats here too.
    assert cli('check',path,dst,'--inputs',case,'--min-db',60 if native() else 96)==0
    np.savez(case,x=np.zeros_like(a))
    assert cli('check',path,dst,'--inputs',case,'--backend','cpu16')==0


def test_mixed_signature_inputs_are_all_checked(tmp_path):
    from faster_tflite.transforms import join
    one = fc(tmp_path / "fc")
    src, dst = tmp_path / "both", tmp_path / "marked"
    join(src, [f"A={one}", f"B={one}"])
    case = tmp_path / "mixed.npz"
    np.savez(case, x=np.full((5, 4), 1.e-6, 'f'), **{"A/x": np.ones((5, 4), 'f')})
    assert cli("cpu16", src, dst, "--inputs", case) == 2
    assert not dst.exists()


def test_raise_only_small_epsilons(tmp_path):
    from test_tool import Builder
    from faster_tflite.runtime import CpuRunner
    b = Builder()
    x, sq, adjusted, y = [b.tensor(n, (2,)) for n in ("x", "sq", "adjusted", "y")]
    eps = b.tensor("epsilon", (2,), data=np.array([1.e-5, .04], "f"))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(S.BuiltinOperator.SQUARE, [x], sq)
    b.op(S.BuiltinOperator.ADD, [sq, eps], adjusted, S.AddOptionsT())
    b.op(S.BuiltinOperator.RSQRT, [adjusted], y)
    case, dst = tmp_path / "case.npz", tmp_path / "out"
    values = {"x": np.array([100., 1.], "f")}
    np.savez(case, **values)
    assert cli("cpu16", b.save(tmp_path / "model"), dst, "--inputs", case) == 0
    m = Model(dst)
    actual = CpuRunner(m, m.signatures["main"], reference=True).call(values)["y"]
    np.testing.assert_allclose(actual, [1/100, 1/np.sqrt(1.04)], rtol=.0025)


def test_case_directory_with_appledouble(tmp_path):
    src = fc(tmp_path / "source")
    np.savez(tmp_path / "cal.npz", x=np.ones((5, 4), "f"))
    (tmp_path / "._cal.npz").write_bytes(b"\x00\x05\x16\x07")
    assert cli("cpu16", src, tmp_path / "out", "--inputs", tmp_path) == 0


def test_mixed_integer_output_precision(tmp_path):
    from test_tool import Builder
    b = Builder()
    x = b.tensor("x", (1,), S.TensorType.INT64)
    b.graph.inputs = b.graph.outputs = [x]
    base = b.save(tmp_path / "source")
    y = b.tensor("x", (1,), S.TensorType.FLOAT32)
    b.graph.outputs = [y]
    b.op(S.BuiltinOperator.CAST, [x], y, S.CastOptionsT(inDataType=S.TensorType.INT64,
                                                       outDataType=S.TensorType.FLOAT32))
    case = tmp_path / "input.npz"
    np.savez(case, x=np.array([2**54 + 1], np.int64))
    assert cli("check", base, b.save(tmp_path / "cast"), "--inputs", case) == 1


def test_consistent_float_reference(tmp_path, monkeypatch):
    from faster_tflite import segments
    from faster_tflite.fit16 import _measure
    from faster_tflite.runtime import Case
    from test_tool import Builder
    b = Builder()
    x = b.tensor('x', (1, 8))
    w = b.tensor('w', (1, 8), data=np.ones((1, 8), 'f'))
    y = b.tensor('y', (1, 1))
    one = b.tensor('one', (1, 1))
    r = b.tensor('r', (1, 1))
    b.graph.inputs, b.graph.outputs = [x, one], [y, r]
    b.op(S.BuiltinOperator.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.op(S.BuiltinOperator.SQRT, [one], r)
    src = Model(b.save(tmp_path / "fc"))
    small = 2**-13
    case = Case(tmp_path / 'case.npz', {'one': np.ones((1, 1), 'f'), 'x': np.array([[4096, small, -4096] + [small]*5], 'f')})
    np.savez(case.path, **case.values)
    selected = {'main': [(case, case.values)]}
    expected = _measure(src, selected)[1]['main', case.path]['y']
    monkeypatch.setattr(segments, 'BLOCK_BYTES', 3)
    actual = _measure(src, selected)[1]['main', case.path]['y']
    result = cli("cpu16", src.path, tmp_path / "out", "--inputs", case.path)
    checked = cli("check", src.path, src.path, "--inputs", case.path, "--backend", "cpu16")
    assert (result == 0) == (checked == 0)
    np.testing.assert_array_equal(actual, expected)


def test_raised_epsilon_before_sum_is_bounded(tmp_path, capsys):
    from test_tool import Builder
    b = Builder()
    x, sq, adjusted = [b.tensor(name, (8,)) for name in ('x', 'sq', 'adjusted')]
    total, scaled, y = [b.tensor(name, ()) for name in ('total', 'scaled', 'y')]
    b.graph.inputs, b.graph.outputs = [x], [y]
    axis = b.tensor('axis', (), S.TensorType.INT32, np.array(0, 'i'))
    eps = b.tensor('epsilon', (), data=np.array(1.e-5, 'f'))
    half = b.tensor('half', (), data=np.array(.5, 'f'))
    b.op(S.BuiltinOperator.SQUARE, [x], sq)
    b.op(S.BuiltinOperator.ADD, [sq, eps], adjusted, S.AddOptionsT())
    b.op(S.BuiltinOperator.SUM, [adjusted, axis], total, S.ReducerOptionsT())
    b.op(S.BuiltinOperator.MUL, [total, half], scaled)
    b.op(S.BuiltinOperator.RSQRT, [scaled], y)
    for n in [150, .16]:
        np.savez(tmp_path / f'{n}.npz', x=np.array([n] + [0]*7, 'f'))
    assert cli('cpu16', b.save(tmp_path / 'src'), tmp_path / 'out', '--inputs', tmp_path) == 2
    assert "no safe k" in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()


def test_invalid_prefixed_input_is_not_skipped(tmp_path, capsys):
    from faster_tflite.transforms import join
    one = fc(tmp_path / 'fc')
    src, dst = tmp_path / 'both', tmp_path / 'marked'
    join(src, [f'A={one}', f'B={one}'])
    np.savez(tmp_path / 'cal.npz', **{'A/x': np.ones((5, 4), 'f'), 'B/x': np.ones((5, 4), 'i')})
    np.savez(tmp_path / 'other.npz', **{'B/x': np.ones((5, 4), 'f')})
    assert cli('check', src, src, '--inputs', tmp_path) == 2
    assert cli('cpu16', src, dst, '--inputs', tmp_path) == 2
    assert 'cal.npz' in capsys.readouterr().err
    assert not dst.exists()


def _unary(path, kind, size):
    from test_tool import Builder
    b = Builder()
    x, y = b.tensor("x", (size,)), b.tensor("y", (size,))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(getattr(S.BuiltinOperator, kind), [x], y)
    return b.save(path)


def test_large_reciprocal_root(tmp_path, capsys):
    """ARM's 16-bit RSQRT is 1.5 times too large from 16384 on. The simulation must show it and cpu16 must refuse."""
    src, dst, case = _unary(tmp_path / "root", "RSQRT", 3), tmp_path / "out", tmp_path / "case.npz"
    np.savez(case, x=np.array([4., 16368., 16384.], "f"))
    assert cli("check", src, src, "--inputs", case, "--backend", "cpu16") == 0
    np.savez(case, x=np.array([16368., 16384., 40000.], "f"))
    assert cli("check", src, src, "--inputs", case, "--backend", "cpu16") == 1
    assert cli("cpu16", src, dst, "--inputs", case) == 2
    assert "run fit16 with --inputs-dir" in capsys.readouterr().err and not dst.exists()


def test_advice_for_large_reciprocal_root(tmp_path, capsys):
    """fit16, which the refusal names, has to make cpu16 possible."""
    from faster_tflite.model import OP
    from test_tool import Builder
    b = Builder()
    x, square, root, y = [b.tensor(n, (1, 8)) for n in ("x", "square", "root", "y")]
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.MUL, [x, x], square, S.MulOptionsT())
    b.op(OP.RSQRT, [square], root)
    b.op(OP.MUL, [x, root], y, S.MulOptionsT())
    src, fitted, dst, case = b.save(tmp_path / "model"), tmp_path / "fitted", tmp_path / "out", tmp_path / "case.npz"
    np.savez(case, x=np.linspace(-250, 250, 8, dtype="f")[None])
    assert cli("cpu16", src, dst, "--inputs", case) == 2
    assert cli("fit16", src, fitted, "--inputs", case) == 0
    capsys.readouterr()
    assert cli("cpu16", fitted, dst, "--inputs", case) == 0
    assert "include your largest inputs" in capsys.readouterr().out


def test_simulated_reciprocal_root_is_that_of_this_cpu(tmp_path):
    from faster_tflite.half_cpu import NORMAL, native, runner
    from faster_tflite.model import mark_cpu16
    from faster_tflite.runtime import CpuRunner
    every = np.arange(0x400, 0x7c00, dtype=np.uint16).view(np.float16).astype("f")
    assert every[0] == NORMAL and every[-1] == 65504
    src = Model(_unary(tmp_path / "root", "RSQRT", len(every)))
    simulated = runner(src, src.signatures["main"]).call({"x": every})["y"]
    ratio = simulated * np.sqrt(every.astype("d"))
    np.testing.assert_allclose(ratio, np.where(every < 16384, 1, 1.5), rtol=2e-3)
    if native():
        marked = mark_cpu16(src, tmp_path / "marked")
        answers = CpuRunner(marked, marked.signatures["main"]).call({"x": every})["y"]
        np.testing.assert_allclose(answers, simulated, rtol=4e-3)


@pytest.mark.parametrize("kind,safe,lost", [("SIN", 899., 901.), ("COS", 439., 441.)])
def test_simulation_refuses_large_angles(tmp_path, kind, safe, lost):
    from faster_tflite.half_cpu import runner
    src = Model(_unary(tmp_path / "wave", kind, 2))
    answers = runner(src, src.signatures["main"]).call({"x": np.array([safe, -lost], "f")})["y"]
    assert np.isfinite(answers[0]) and np.isnan(answers[1])


def test_check_obeys_the_mark(tmp_path, capsys):
    from faster_tflite.half_cpu import native
    src, dst, case = fc(tmp_path / "source"), tmp_path / "marked", tmp_path / "case.npz"
    np.savez(case, x=np.full((5, 4), 0.12345, "f"))
    assert cli("cpu16", src, dst) == 0
    capsys.readouterr()
    assert cli("check", src, dst, "--inputs", case) == 0
    text = capsys.readouterr().out
    assert ("met the 30 dB" in text and "is marked for 16-bit floats" in text) if native() else ("met the 60 dB" in text and "ignores the cpu16 mark" in text)


@pytest.mark.parametrize("kind", ["COS", "SIN"])
def test_large_angles_repaired(tmp_path, kind):
    src = _unary(tmp_path / "source", kind, 5)
    case, dst = tmp_path / "angle.npz", tmp_path / "result"
    np.savez(case, x=np.array([-1440, -440, 0, 0.125, 980], "f"))
    assert cli("cpu16", src, dst, "--inputs", case, "--min-db", 40) == 0
    assert cli("check", src, dst, "--inputs", case) == 0


def test_split_frequency_pair(tmp_path):
    from test_tool import Builder
    b = Builder()
    op = S.BuiltinOperator
    x = b.tensor("x", (5, 1))
    w = b.tensor("freq", (2,), data=np.array([1., 0.123], "f"))
    a = b.tensor("angles", (5, 2))
    b.op(op.MUL, [x, w], a, S.MulOptionsT())
    t = b.tensor("repeat", (5, 4))
    b.op(op.CONCATENATION, [a, a], t, S.ConcatenationOptionsT(axis=-1))
    s = b.tensor("sin", (5, 4))
    c = b.tensor("cos", (5, 4))
    b.op(op.SIN, [t], s)
    b.op(op.COS, [t], c)
    b.graph.inputs, b.graph.outputs = [x], [s,c]
    src = b.save(tmp_path / "source")
    case, dst = tmp_path / "angle.npz", tmp_path / "result"
    np.savez(case, x=np.array([[-800], [0], [1.25], [501], [2080]], "f"))
    assert cli("cpu16", src, dst, "--inputs", case, "--min-db", 40) == 0
    assert cli("check", src, dst, "--inputs", case) == 0


def test_half_runner_isolates_selected_signature(tmp_path):
    from faster_tflite.half_cpu import simulate, runner
    src = tmp_path / "joined"
    assert cli("join", src, f"small={fc(tmp_path/'a', 2)}", f"big={fc(tmp_path/'b', 8)}") == 0
    source = Model(src)
    simulation = simulate(source, tmp_path / "sim", 1)
    assert list(simulation.signatures) == ["big"]
    assert simulation.signatures["big"].graph == 0 and source.signatures["big"].graph == 1
    result = runner(source, source.signatures["big"]).call({"x": np.ones((8, 4), "f")})
    np.testing.assert_array_equal(result["y"], [[1., -2., 3.]] * 8)
 

def test_never_with_small_weights(tmp_path, capsys):
    """On an ARM CPU, LiteRT 2.5.0 answers wrong with both, so no command may write such a file."""
    from faster_tflite.model import NO_PAIR, small_weights
    from test_tool import fc
    src, small, marked = fc(tmp_path / "src"), tmp_path / "small", tmp_path / "marked"
    case = tmp_path / "case.npz"
    np.savez(case, x=np.random.default_rng(0).normal(0, 1, Model(src).model.subgraphs[0].tensors[0].shape).astype("f"))
    assert cli("int8", src, small) == 0 and cli("cpu16", src, marked) == 0
    assert small_weights(Model(small).model) and not small_weights(Model(marked).model)
    capsys.readouterr()
    both = tmp_path / "both"
    for command in (["cpu16", small, both], ["int8", marked, both], ["int8", marked, both, "--inputs", case], ["join", both, f"a={marked}", f"b={small}"],
                    ["join", both, f"a={small}", f"b={marked}"], ["auto", small, "--backend", "cpu16", "--out", both]):
        assert cli(*command) == 2 and NO_PAIR in capsys.readouterr().err, command
        assert not both.is_file()
    assert cli("check", src, small, "--backend", "cpu16", "--min-db", 1) in (0, 1)
    assert f"WARNING: {NO_PAIR}" in capsys.readouterr().out
    assert cli("auto", src, "--backend", "cpu16", "--out", tmp_path / "trial") == 0
    rows = json.loads((tmp_path / "trial" / "report.json").read_text())["steps"]
    assert [r["result"] for r in rows if r["step"] == "int8"] == ["excluded"]


def test_never_with_fused_attention(tmp_path, capsys):
    """An ARM CPU can not open such a file in 16-bit floats, and x86 would not show it."""
    from faster_tflite.half_cpu import native
    from faster_tflite.model import NO_FUSED, fused_attention
    from test_fuse_attention import attention
    src = attention(t=3, n=2, s=16, split_q=False, split_k=False, center=False).save(tmp_path / "src")
    fused, marked, both, case = (tmp_path / n for n in ("fused", "marked", "both", "case.npz"))
    rng = np.random.default_rng(0)
    np.savez(case, **{key: rng.normal(0, 1, shape(Model(src).model.subgraphs[0].tensors[i])).astype("f")
                      for key, i in Model(src).signatures["main"].inputs.items()})
    assert cli("fuse", src, fused) == 0 and cli("cpu16", src, marked, "--inputs", case) == 0
    assert fused_attention(Model(fused).model) and not fused_attention(Model(marked).model)
    capsys.readouterr()
    for command in (["cpu16", fused, both], ["cpu16", fused, both, "--inputs", case], ["fuse", marked, both],
                    ["join", both, f"a={marked}", f"b={fused}"]):
        assert cli(*command) == 2 and NO_FUSED in capsys.readouterr().err, command
        assert not both.exists()
    code = cli("check", src, fused, "--backend", "cpu16")
    said = capsys.readouterr()
    assert NO_FUSED in said.out + said.err and (native() or code == 2)
    for backend, offered in (("cpu16", True), ("cpu", False)):
        trial = tmp_path / backend
        assert cli("auto", src if offered else fused, "--backend", backend, "--inputs", case, "--out", trial) == 0
        rows = {r["step"]: r["result"] for r in json.loads((trial / "report.json").read_text())["steps"]}
        assert rows["attention"] == "excluded" if offered else "cpu16" not in rows


def test_a_marked_file_runs_as_in_an_app(tmp_path, monkeypatch):
    """The flag that forces 16-bit floats chooses other kernels than the mark does, and hid wrong answers of int8 weights."""
    from faster_tflite import half_cpu, runtime
    src, marked, seen = fc(tmp_path / "src"), tmp_path / "marked", []
    assert cli("cpu16", src, marked) == 0

    class Stub:
        @staticmethod
        def from_file(path, *, options):
            seen.append(options.cpu_options.xnnpack_flags)
            return len(seen)

    monkeypatch.setattr(runtime, "CompiledModel", Stub)
    for arm, path, flags in ((True, marked, [runtime.XNNPACK_FORCE_FP16, None]), (True, src, [runtime.XNNPACK_FORCE_FP16]),
                             (False, marked, [runtime.XNNPACK_FORCE_FP16])):
        seen.clear()
        monkeypatch.setattr(half_cpu, "native", lambda: arm)
        assert runtime.compile_model(path, "cpu16")[0] == len(flags) and seen == flags

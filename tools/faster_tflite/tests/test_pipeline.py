"""Linked powers, actual half handoff, external scales and publication."""
import json

import numpy as np
import pytest

from faster_tflite.model import Model, OP
from faster_tflite.runtime import CpuRunner
from test_tool import Builder, S, cli
from test_fit16 import scalar, run


def mul(tmp_path, filename, factor):
    b = Builder()
    x = b.tensor('x', (1, 2))
    y = b.tensor('y', (1, 2))
    b.op(OP.MUL, [x, scalar(b, factor)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    return b.save(tmp_path / filename)


def chain(tmp_path, held):
    first = mul(tmp_path, 'a.tflite', 8192)
    last = mul(tmp_path, 'b.tflite', 1/8192)
    links = tmp_path / 'links.json'
    links.write_text(json.dumps([[first.name, 'y', last.name, 'x']]))
    np.savez(tmp_path / 'cal.npz', x=np.array([[16, -16]], 'f'))
    np.savez(tmp_path / 'held.npz', x=np.array([[held, -held]], 'f'))
    return ('fit16', first, last, '--links', links, '--out-dir', tmp_path / 'out',
            '--inputs-dir', tmp_path)


def test_pipeline(tmp_path):
    assert cli(*chain(tmp_path, 17)) == 0
    values = np.array([[17., -17.]], 'f')
    for file in ('a.tflite', 'b.tflite'):
        model = Model(tmp_path / 'out' / file)
        values = CpuRunner(model, model.signatures['main']).call({'x': values})['y']
        assert np.max(np.abs(values)) < 65504
    np.testing.assert_array_equal(values, [[17, -17]])


def test_held_handoff_rejects_overflow(tmp_path, capsys):
    assert cli(*chain(tmp_path, 256)) == 2
    assert 'Below 30 dB' in capsys.readouterr().out
    assert not list((tmp_path / 'out').glob('*.tflite'))


def test_print_host_scales(tmp_path, capsys):
    path = mul(tmp_path, 'a.tflite', 1/256)
    np.savez(tmp_path / 'cal.npz', x=np.array([[131072, -131072]], 'f'))
    args = ('fit16', path, '--out-dir', tmp_path / 'out', '--inputs-dir', tmp_path)
    assert cli(*args) == 2
    assert cli(*args, '--print-scales') == 0
    assert 'In your app, multiply a.tflite/x by ' in capsys.readouterr().out


def test_tiny_fold(tmp_path):
    b = Builder()
    x = b.tensor('x', (2,))
    a, y = [b.tensor(name, (2,)) for name in ('a', 'y')]
    b.op(OP.MUL, [x, scalar(b, 2**20)], a)
    b.op(OP.MUL, [a, scalar(b, 5.99e-9)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    result, output = run(b, tmp_path, [10, 4])
    assert result['added'] == 0
    graph = output.model.subgraphs[0]
    t = graph.tensors[graph.operators[1].inputs[1]]
    assert output.model.buffers[t.buffer].data.view('<f4')[0] >= 2**-14


def test_reciprocal_times_epsilon(tmp_path):
    b = Builder()
    x = b.tensor('x', (2,))
    sq, inv, product, y = [b.tensor(name, (2,)) for name in ('sq', 'inv', 'product', 'y')]
    b.op(OP.MUL, [x, x], sq)
    b.op(OP.DIV, [scalar(b, 1), sq], inv)
    b.op(OP.MUL, [inv, scalar(b, 1.e-6)], product)
    b.op(OP.ADD, [product, scalar(b, .1)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    _, output = run(b, tmp_path, [13., 12.])
    runner = CpuRunner(output, output.signatures['main'], preserve=True)
    runner.invoke({'x': np.array([13., 12.], 'f')})
    assert np.min(runner.tensor(product)) >= 2**-22


def test_check_inputs_cannot_disappear(tmp_path, capsys):
    args = chain(tmp_path, 17)
    check = tmp_path / "other"
    check.mkdir()
    assert cli(*args, "--check-inputs", check) == 2
    assert "Supply NPZ cases" in capsys.readouterr().err
    np.savez(check / "held.npz", x=np.array([[256, -256]], "f"))
    assert cli(*args, "--check-inputs", check, tmp_path / "held.npz") == 2
    assert "distinct case filenames" in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*"))


def test_dotted_held_file_is_not_calibration(tmp_path, capsys):
    args = chain(tmp_path, 256)
    (tmp_path / "held.npz").rename(tmp_path / "ex.held.npz")
    assert cli(*args) == 2
    assert "Below 30 dB at b.tflite/y on ex.held.npz" in capsys.readouterr().out
    assert not list((tmp_path / "out").glob("*"))


def test_check_calibration_on_cpu16_even_with_held_cases(tmp_path, capsys):
    args = chain(tmp_path, 16)
    b = Builder()
    x, a, c, y = [b.tensor(n, (1, 2)) for n in ("x", "a", "c", "y")]
    b.op(OP.MUL, [x, scalar(b, 1/8192)], a)
    large = scalar(b, 8192)
    b.op(OP.ADD, [a, large], c)
    b.op(OP.SUB, [c, large], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.save(args[2])
    np.savez(tmp_path / "cal.npz", x=np.array([[16, -1]], "f"))
    assert cli(*args) == 2
    assert "Below 30 dB at b.tflite/y on cal.npz" in capsys.readouterr().out
    assert not list((tmp_path / "out").glob("*"))


def test_check_held_mask_on_float32(tmp_path, capsys):
    b = Builder()
    x, c, y = [b.tensor(n, (1, 2)) for n in ("x", "c", "y")]
    mask = b.tensor("mask", (1, 2), data=np.array([[0., -1e5]], "f"))
    b.op(OP.ADD, [x, mask], c, S.AddOptionsT())
    b.op(OP.SOFTMAX, [c], y, S.SoftmaxOptionsT(beta=1.))
    b.graph.inputs, b.graph.outputs = [x], [y]
    np.savez(tmp_path / "cal.npz", x=np.zeros((1, 2), "f"))
    np.savez(tmp_path / "held.npz", x=np.array([[0, 59]], "f"))
    dst = tmp_path / "out"
    assert cli("fit16", b.save(tmp_path / "in"), "--out-dir", dst, "--inputs-dir", tmp_path) == 2
    assert "held.npz, below 60 dB" in capsys.readouterr().err
    assert not list(dst.glob("*"))


def test_linked_index_must_agree_even_if_final_float_is_close(tmp_path, capsys):
    args = chain(tmp_path, 17)
    b = Builder()
    x, c = [b.tensor(n, (1, 2)) for n in ("x", "c")]
    i = b.tensor("id", (1,), S.TensorType.INT32)
    axis = b.tensor("axis", (), S.TensorType.INT32, np.array(1, "i"))
    b.op(OP.ARG_MAX, [x, axis], i, S.ArgMaxOptionsT(outputType=S.TensorType.INT32))
    b.op(OP.MUL, [x, scalar(b, 8192)], c)
    b.graph.inputs, b.graph.outputs = [x], [c, i]
    b.save(args[1])
    b = Builder()
    x, v, y = [b.tensor(n, (1, 2)) for n in ("x", "v", "y")]
    i = b.tensor("id", (1,), S.TensorType.INT32)
    table = b.tensor("table", (2,), data=np.array([0., .01], "f"))
    bias = b.tensor("bias", (1,))
    b.op(OP.GATHER, [table, i], bias, S.GatherOptionsT(axis=0))
    b.op(OP.MUL, [x, scalar(b, 1/8192)], v)
    b.op(OP.ADD, [v, bias], y, S.AddOptionsT())
    b.graph.inputs, b.graph.outputs = [x, i], [y]
    b.save(args[2])
    args[4].write_text(json.dumps([["a.tflite", "c", "b.tflite", "x"], ["a.tflite", "id", "b.tflite", "id"]]))
    np.savez(tmp_path / "held.npz", x=np.array([[16, 16.001]], "f"))
    assert cli(*args) == 2
    assert "Linked integer output a.tflite/id changed" in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*"))


def test_concatenation_with_incompatible_ranks(tmp_path, capsys):
    args = chain(tmp_path, 17)
    args[4].write_text(json.dumps([["a.tflite", "y", "b.tflite", "x"]] * 2))
    b = Builder()
    x, y = [b.tensor(n, (1, 2, 2)) for n in ("x", "y")]
    b.op(OP.MUL, [x, scalar(b, 1/8192)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.save(args[2])
    assert cli(*args) == 2
    assert "same rank" in capsys.readouterr().err


def test_single_stage_usage(tmp_path, capsys):
    src = mul(tmp_path, "one.tflite", 2)
    assert cli("fit16", src, "--inputs", tmp_path) == 2
    assert "plus --links for multiple files" in capsys.readouterr().err


@pytest.mark.parametrize("small,code", [(1.e-5, 0), (1.e-8, 2)])
def test_pipeline_checks_calibration_with_held(tmp_path, capsys, small, code):
    """An ARM CPU turns both into zero. The first is a half subnormal, which a GPU can keep."""
    args = chain(tmp_path, 17)
    np.savez(tmp_path / "cal2.npz", x=np.array([[small, -small]], "f"))
    assert cli(*args) == code
    printed = capsys.readouterr()
    assert ("run cpu16 on the new file" in printed.out) == (not code) and ("No files written" in printed.err) == bool(code)


def test_fanout_keeps_external_scales(tmp_path):
    b = Builder()
    x, y, side = [b.tensor(name, (1, 2)) for name in ('x', 'y', 'side')]
    b.graph.inputs, b.graph.outputs = [x], [y, side]
    b.op(OP.MUL, [x, scalar(b, 8192)], y)
    b.op(OP.NEG, [x], side)
    a = b.save(tmp_path / 'a.tflite')
    paths = [mul(tmp_path, name, scale) for name, scale in [('b.tflite', 1/8192), ('c.tflite', -1/8192)]]
    links = tmp_path / 'links.json'
    links.write_text(json.dumps([[a.name, 'y', p.name, 'x'] for p in paths]))
    x = np.array([[16, -16]], 'f')
    np.savez(tmp_path / 'cal.npz', x=x)
    out = tmp_path / 'out'
    assert cli('fit16', a, *paths, '--links', links, '--out-dir', out, '--inputs-dir', tmp_path) == 0

    def execute(path, values):
        model = Model(out / path.name)
        return CpuRunner(model, model.signatures['main']).call({'x': values})

    first = execute(a, x)
    np.testing.assert_array_equal(first['side'], -x)
    assert np.abs(first['y']).max() <= 65504/4
    for path, sign in zip(paths, [1, -1]):
        np.testing.assert_array_equal(execute(path, first['y'])['y'], sign*x)


@pytest.mark.parametrize("linked,held,code", [(True, 17, 0), (False, 1e-5, 2), (True, 1e-5, 2)])
def test_one_simulation_for_all_stages(tmp_path, capsys, linked, held, code):
    from test_fit16 import add_index
    args = chain(tmp_path, held)
    b = Builder()
    x, y = [b.tensor(name, (1, 2)) for name in ("x", "y")]
    b.op(OP.MUL, [x, scalar(b, 8192)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    add_index(b)
    b.save(args[1])
    if linked:
        b = Builder()
        x, y = [b.tensor(name, (1, 2)) for name in ("x", "y")]
        i = b.tensor("id", (1,), S.TensorType.INT32)
        b.op(OP.MUL, [x, scalar(b, 1/8192)], y)
        b.graph.inputs, b.graph.outputs = [x, i], [y]
        b.save(args[2])
        args[4].write_text(json.dumps([["a.tflite", "y", "b.tflite", "x"], ["a.tflite", "id", "b.tflite", "id"]]))
    for name, value in [("cal", 16), ("held", held)]:
        np.savez(tmp_path / name, x=np.array([[value, -value]], "f"), v=np.array([[2e-8, 4e-8]], "f"))
    assert cli(*args) == code
    printed = capsys.readouterr()
    if code:
        assert "No files written" in printed.err and not list((tmp_path / "out").iterdir())
    else:
        assert "Below 30 dB" not in printed.out and "simulation of an ARM CPU" not in printed.out

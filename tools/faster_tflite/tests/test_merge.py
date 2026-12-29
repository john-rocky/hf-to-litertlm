"""Cases that combine several checks."""

import json

import numpy as np
import pytest

from faster_tflite import Buckets, auto, half_cpu
from faster_tflite.model import Model, OP, TYPE, operation, schema as S
from faster_tflite.transforms import join
from faster_tflite.weights import execution_model, weight_session
from test_auto import controlled, run
from test_cpu16 import _unary
from test_deconv import example
from test_fit16 import residual, scalar
from test_tool import Builder, cli, fc


@pytest.mark.parametrize("kind,limit", [(OP.SIN, 900), (OP.COS, 440), (OP.RSQRT, 16384)])
@pytest.mark.parametrize("dtype", [TYPE.FLOAT16, TYPE.FLOAT32])
def test_dynamic_unary(tmp_path, kind, limit, dtype):
    b = Builder()
    x, y = [b.tensor(name, (1,), dtype) for name in ("x", "y")]
    for t in b.graph.tensors:
        t.shapeSignature = [-1]
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(kind, [x], y)
    m = Model(b.save(tmp_path / "model"))
    r = half_cpu.runner(m, m.signatures["main"])
    values = np.array([limit, -limit, np.inf, -np.inf, np.nan, 1],
                      np.float16 if dtype == TYPE.FLOAT16 else np.float32)
    for v in (values, values[:0], values[-1:]):
        result = r.call({"x": v})["y"]
        assert result.shape == v.shape and result.dtype == v.dtype
        if v.size == 6:
            if kind == OP.RSQRT:
                assert result[0] == 1.5 / 128 and result[2] == 0
                assert np.isnan(result[[1, 3, 4]]).all()
            else:
                assert np.isnan(result[:5]).all()
        if v.size:
            assert np.isfinite(result[-1])


def test_scalar_half_tap(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(half_cpu, "native", lambda: False)
    b = Builder()
    x, y = [b.tensor(n, (), TYPE.FLOAT16) for n in ("x", "y")]
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.RSQRT, [x], y)
    m = Model(b.save(tmp_path / "scalar"))
    value = np.float16(16384)
    r = half_cpu.runner(m, m.signatures["main"])
    assert r.call({"x": value})["y"] == 1.5 / 128
    np.savez(tmp_path / "case.npz", x=value)
    assert cli("check", m.path, m.path, "--tap", "--inputs", tmp_path) == 1
    assert "op 0 RSQRT tensor 1 y 6.02 dB" in capsys.readouterr().out


@pytest.mark.parametrize("loop", [False, True])
def test_branch_unary(tmp_path, loop):
    b = Builder()
    main = b.graph
    x, y = [b.tensor(n, (1,)) for n in ("x", "y")]
    main.inputs, main.outputs = [x], [y]
    if loop:
        main.operators.append(operation(b.model, OP.WHILE, [x], [y],
                              S.WhileOptionsT(condSubgraphIndex=1, bodySubgraphIndex=2)))
    else:
        pred = b.tensor("pred", (), TYPE.BOOL, np.array(False))
        b.op(OP.IF, [pred, x], y, S.IfOptionsT(thenSubgraphIndex=1, elseSubgraphIndex=2))
    for j in (1, 2):
        b.graph = S.SubGraphT(name=b"branch", tensors=[], inputs=[0], outputs=[1], operators=[])
        b.model.subgraphs.append(b.graph)
        x = b.tensor("x", (1,))
        if j == 1 and loop:
            pred = b.tensor("pred", (1,), TYPE.BOOL)
            b.op(OP.GREATER, [x, scalar(b, 1)], pred, S.GreaterOptionsT())
        else:
            b.op(OP.RSQRT if j == 2 else OP.SIN, [x], b.tensor("out", (1,)))
    b.graph = main
    m = Model(b.save(tmp_path / "branch"))
    r = half_cpu.runner(m, m.signatures["main"])
    assert r.call({"x": np.array([16384], "f")})["y"].item() == 1.5 / 128
    rounded = half_cpu.runner(m, m.signatures["main"], arm=False)
    assert rounded.call({"x": np.array([16384], "f")})["y"].item() == 1 / 128


def test_rounded_root_limit(tmp_path, capsys):
    src = _unary(tmp_path / "root", "RSQRT", 2)
    for n, code in [(4094, 0), (4096, 0), (16376, 0), (16380, 2), (16384, 2)]:
        np.savez(tmp_path / "case.npz", x=np.array([4., n], "f"))
        dst = tmp_path / str(n)
        assert cli("cpu16", src, dst, "--inputs", tmp_path) == code
        assert dst.exists() == (code == 0)
        text = capsys.readouterr()
        if code:
            assert "16384" in text.err
        else:
            assert ("include your largest inputs" in text.out) == (n >= 4096)


@pytest.mark.parametrize("square", [True, False])
def test_scaled_root_warning(tmp_path, square, capsys):
    b = Builder()
    x, a, y = [b.tensor(n, (2,)) for n in ("x", "a", "y")]
    b.graph.inputs, b.graph.outputs = [x], [y]
    if square:
        b.op(OP.SQUARE, [x], a)
        values = [33., .005]
    else:
        b.op(OP.MUL, [x, scalar(b, 1/4)], a, S.MulOptionsT())
        values = [4096., 2**-14]
    b.op(OP.RSQRT, [a], y)
    np.savez(tmp_path / "cal.npz", x=np.array(values, "f"))
    assert cli("cpu16", b.save(tmp_path / "model"), tmp_path / "out", "--inputs", tmp_path) == 0
    assert "include your largest inputs" in capsys.readouterr().out
    # Both repairs now need to lift the largest operand to 16384.
    values[0] = 64. if square else 16384.
    np.savez(tmp_path / "cal.npz", x=np.array(values, "f"))
    assert cli("cpu16", tmp_path / "model", tmp_path / "bad", "--inputs", tmp_path) == 2
    assert not (tmp_path / "bad").exists()
    b.graph.operators.pop()
    b.op(OP.SQRT, [a], y)
    assert cli("cpu16", b.save(tmp_path / "sqrt"), tmp_path / "safe", "--inputs", tmp_path) == 0


def test_explicit_lengths_in_file_order(tmp_path, capsys):
    path = tmp_path / "joined"
    join(path, [f"4={fc(tmp_path / 'long', 8)}", f"8={fc(tmp_path / 'short', 4)}"])
    assert Buckets(path, [8, 4]).pick(3) == "8"
    assert cli("pick", path, "--lengths", "8,4", 3) == 0
    assert capsys.readouterr().out == "8\n"


def test_invalid_case_for_one_of_many(tmp_path, capsys):
    src = fc(tmp_path / "one")
    joined = tmp_path / "both"
    join(joined, [f"A={src}", f"B={src}"])
    np.savez(tmp_path / "mixed.npz", **{"A/x": np.ones((5, 4), "f"), "B/x": np.ones((5, 4), "i")})
    np.savez(tmp_path / "other.npz", **{"B/x": np.ones((5, 4), "f")})
    for args in [("check", src, joined), ("check", joined, src),
                 ("time", joined, "--rounds", 1, "--output", tmp_path / "time.json")]:
        assert cli(*args, "--inputs", tmp_path) == 2
        error = capsys.readouterr().err
        assert "mixed.npz" in error and "signature B" in error and "FLOAT32" in error


def test_transpose_conv_reference(tmp_path):
    b = example((1, 2), (1, 2), dims=(1, 1, 1, 4), kind="int8", bias=False)
    data = b.model.buffers[b.graph.tensors[1].buffer].data.reshape(-1)
    data[:] = 0
    data[1::4] = 100
    src = Model(b.save(tmp_path / "q.tflite"))
    with weight_session():
        ref = execution_model(src, "cpu16")
        assert ref.model.subgraphs[0].tensors[1].type == TYPE.FLOAT32
        assert execution_model(src, "cpu16", candidate=True) is src
    np.savez(tmp_path / "cal.npz", x=np.array([[[[1024, 1, 0, 0]]]], "f"))
    assert cli("fit16", src.path, "--inputs-dir", tmp_path, "--out-dir", tmp_path / "out") == 0
    assert cli("check", src.path, src.path, "--backend", "cpu16", "--inputs", tmp_path) == 1
    assert cli("cpu16", src.path, tmp_path / "marked", "--inputs", tmp_path) == 2
    assert not (tmp_path / "marked").exists()


def test_integer_stage(tmp_path):
    b = Builder()
    x, y = [b.tensor(n, (1,), TYPE.INT32) for n in ("x", "y")]
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.NEG, [x], y)
    np.savez(tmp_path / "cal.npz", x=np.array([-5], "i"))
    assert cli("fit16", b.save(tmp_path / "int"), "--inputs-dir", tmp_path, "--out-dir", tmp_path / "out") == 0


def test_forward_calibration_float32(tmp_path, capsys):
    b = Builder()
    x, mask, penalty, logits, y = [b.tensor(n, (1, 2)) for n in ("x", "mask", "penalty", "logits", "y")]
    b.graph.inputs, b.graph.outputs = [x, mask], [y]
    b.op(OP.MUL, [mask, scalar(b, -10000)], penalty)
    b.op(OP.ADD, [x, penalty], logits, S.AddOptionsT())
    b.op(OP.SOFTMAX, [logits], y, S.SoftmaxOptionsT(beta=1.))
    a = b.save(tmp_path / "a")
    b = Builder()
    x, y = [b.tensor(n, (1, 2)) for n in ("x", "y")]
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.SUB, [x, b.tensor("bias", (1, 2), data=np.array([[.9, 0]], "f"))], y, S.SubOptionsT())
    links = tmp_path / "links"
    links.write_text(json.dumps([["a", "y", "b", "x"]]))
    np.savez(tmp_path / "cal.npz", x=np.zeros((1, 2), "f"), mask=np.array([[0, .125]], "f"))
    out = tmp_path / "out"
    assert cli("fit16", a, b.save(tmp_path / "b"), "--inputs-dir", tmp_path,
               "--links", links, "--out-dir", out) == 2
    assert "cal.npz, below 60 dB" in capsys.readouterr().err
    assert not list(out.iterdir())


def test_last_line_after_fit(tmp_path, monkeypatch, controlled, capsys):
    src = residual().save(tmp_path / "overflow.tflite")
    np.savez(tmp_path / "cal.npz", x=np.full((1, 4), 8, "f"))
    monkeypatch.setattr(auto, "SPEED", ())
    data, _ = run(src, "--inputs", tmp_path, "--backend", "cpu16")
    last = capsys.readouterr().out.splitlines()[-1]
    assert "overflow.new.tflite" in last and "repaired" in last and last == data["status"]


@pytest.mark.parametrize("native", [False, True])
def test_mark_and_explicit_limit(tmp_path, native, monkeypatch, capsys):
    from faster_tflite import cli as commands
    # Exercise backend selection independently of available CPU arithmetic.
    monkeypatch.setattr(commands, "native", lambda: native)
    monkeypatch.setattr(half_cpu, "native", lambda: False)
    src, changed = fc(tmp_path / "source"), fc(tmp_path / "changed", scale=1.01)
    dst = tmp_path / "marked"
    assert cli("cpu16", changed, dst) == 0
    np.savez(tmp_path / "case.npz", x=np.ones((5, 4), "f"))
    assert cli("check", src, dst, "--inputs", tmp_path) == (0 if native else 1)
    assert ("30 dB threshold" if native else "60 dB threshold") in capsys.readouterr().out
    assert cli("check", src, dst, "--inputs", tmp_path, "--min-db", 50) == 1
    assert "50 dB threshold" in capsys.readouterr().out
    assert cli("check", src, dst, "--inputs", tmp_path, "--min-db", 0) == 0
    assert "met the 0 dB threshold" in capsys.readouterr().out
    assert cli("check", dst, src, "--inputs", tmp_path) == 1
    text = capsys.readouterr().out
    assert "60 dB threshold" in text and "--backend cpu16" not in text


@pytest.mark.parametrize("pipeline", [True, False])
def test_blockwise_int4_simulation(tmp_path, pipeline, monkeypatch):
    from faster_tflite import runtime
    b = Builder()
    x = b.tensor("x", (1, 4))
    w = b.tensor("w", (2, 4), TYPE.INT4, np.full((2, 2), 0x11, np.int8))
    scales = b.tensor("scales", (2, 2), TYPE.FLOAT16, np.ones((2, 2), np.float16))
    b.graph.tensors[w].quantization = S.QuantizationParametersT(quantizedDimension=1,
        detailsType=S.QuantizationDetails.BlockwiseQuantization,
        details=S.BlockwiseQuantizationT(scales=scales, zeroPoints=-1, blockSize=2))
    a, big, y = [b.tensor(name, (1, 2)) for name in ("a", "big", "y")]
    b.op(OP.FULLY_CONNECTED, [x, w, -1], a, S.FullyConnectedOptionsT())
    b.op(OP.MUL, [a, scalar(b, 8192)], big)
    b.op(OP.MUL, [big, scalar(b, 1/8192)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    src = b.save(tmp_path / "q.tflite")
    for label in ("cal", "held"):
        np.savez(tmp_path / (label + ".npz"), x=np.ones((1, 4), "f"))
    monkeypatch.setattr(runtime.CompiledModel, "from_file", lambda *a, **k: pytest.fail("native compile"))
    monkeypatch.setattr(half_cpu, "native", lambda: True)
    out = tmp_path / "out"
    if pipeline:
        assert cli("fit16", src, "--inputs-dir", tmp_path, "--out-dir", out) == 0
        out = out / src.name
    else:
        assert cli("fit16", src, out, "--inputs", tmp_path) == 0
    assert Model(out).model.subgraphs[0].tensors[w].type == TYPE.INT4


def test_deconv_no_sites(tmp_path):
    dst = tmp_path / "unused"
    assert cli("deconv", fc(tmp_path / "dense"), dst, "--all") == 2
    assert not dst.exists()


def test_check_changed_output_name(tmp_path, capsys):
    from faster_tflite.model import write_verified
    one = fc(tmp_path / "fc")
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    join(base, [f"A={one}", f"B={one}"])
    source = Model(base)
    source.model.signatureDefs[1].outputs[0].name = b"other"
    write_verified(candidate, source.model)
    assert cli("check", base, candidate) == 2
    assert "B/B" in capsys.readouterr().err


def test_root_input_guidance(tmp_path, capsys):
    src = _unary(tmp_path / "source", "RSQRT", 1)
    np.savez(tmp_path / "case.npz", x=np.array([16384], "f"))
    assert cli("fit16", src, tmp_path / "fitted", "--inputs", tmp_path) == 2
    assert "must keep a fixed scale" in capsys.readouterr().err
    assert cli("cpu16", src, tmp_path / "marked", "--inputs", tmp_path) == 2
    assert "--print-scales" in capsys.readouterr().err
    assert cli("fit16", src, "--out-dir", tmp_path / "out", "--inputs-dir", tmp_path, "--print-scales") == 0
    assert "In your app, multiply source/x" in capsys.readouterr().out

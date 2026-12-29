"""Small executable transpose-convolution graphs, including a waveform decoder."""

import numpy as np
import pytest

from faster_tflite import auto
from faster_tflite.deconv import multiply_adds
from faster_tflite.model import Model, op_name, shape
from test_tool import Builder, S, cli

B, T = S.BuiltinOperator, S.TensorType
SAME, VALID = S.Padding.SAME, S.Padding.VALID


def layer(b, x, kernel, stride, padding=SAME, *, bias=True, activation=0, kind="float",
          computed=False, trim=(0, 0), channels=4):
    rng = np.random.default_rng(len(b.graph.tensors))
    n, h, w, ci = shape(b.graph.tensors[x])
    kh, kw = kernel
    sh, sw = stride
    co = channels
    dims = (n, h * sh, w * sw, co) if padding == SAME else (n, (h - 1) * sh + kh, (w - 1) * sw + kw, co)
    dims = (n, dims[1] - trim[0], dims[2] - trim[1], co)
    tag = f"layer_{x}/"
    weights = rng.normal(0, .2, (co, kh, kw, ci)).astype("f")
    if kind == "half":
        raw = b.tensor(tag + "half", weights.shape, T.FLOAT16, weights.astype("e"))
        filt = b.tensor(tag + "filter", weights.shape)
        b.op(B.DEQUANTIZE, [raw], filt, S.DequantizeOptionsT())
    elif kind == "int8":
        filt = b.tensor(tag + "filter", weights.shape, T.INT8, (weights * 100).astype("i1"))
        b.graph.tensors[filt].quantization = S.QuantizationParametersT(
            scale=[.01 * (j + 1) for j in range(co)], zeroPoint=[0] * co, quantizedDimension=0)
    else:
        filt = b.tensor(tag + "filter", weights.shape, data=weights)
    if computed:
        source = b.tensor(tag + "input_shape", [4], T.INT32)
        b.op(B.SHAPE, [x], source, S.ShapeOptionsT(outType=T.INT32))
        mult = b.tensor(tag + "mult", [4], T.INT32, np.array([1, sh, sw, 0], "i"))
        base = b.tensor(tag + "base", [4], T.INT32)
        b.op(B.MUL, [source, mult], base, S.MulOptionsT())
        delta = b.tensor(tag + "delta", [4], T.INT32, np.array([0, dims[1]-h*sh, dims[2]-w*sw, co], "i"))
        size = b.tensor(tag + "shape", [4], T.INT32)
        b.op(B.ADD, [base, delta], size, S.AddOptionsT())
    else:
        size = b.tensor(tag + "shape", [4], T.INT32, np.array(dims, "i"))
    args = [size, filt, x]
    if bias:
        args.append(b.tensor(tag + "bias", [co], data=rng.normal(size=co).astype("f")))
    y = b.tensor(tag + "output", dims)
    b.op(B.TRANSPOSE_CONV, args, y, S.TransposeConvOptionsT(
        strideH=sh, strideW=sw, padding=padding, fusedActivationFunction=activation))
    return y


def example(kernel=(1, 4), stride=(1, 2), padding=SAME, dims=(2, 1, 12, 3), **kw):
    b = Builder()
    x = b.tensor("x", dims)
    b.graph.inputs = [x]
    b.graph.outputs = [layer(b, x, kernel, stride, padding, **kw)]
    return b


def check(tmp_path, b, *args, named=True):
    src = b.save(tmp_path / "source.tflite", named=named)
    dst = tmp_path / "result.tflite"
    assert cli("deconv", src, dst, *args) == 0
    before, after = Model(src), Model(dst)
    assert before.signatures == after.signatures
    return before, after


def names(s):
    return [op_name(s.model, op) for g in s.model.subgraphs for op in g.operators]


@pytest.mark.parametrize("kernel,stride,dims,padding,ops", [
    ((1, 4), (1, 2), (2, 1, 8, 3), SAME, "PAD CONV_2D RESHAPE SLICE"),
    ((5, 1), (2, 1), (3, 10, 1, 3), SAME, "CONV_2D RESHAPE"),
    ((1, 3), (1, 5), (2, 1, 9, 3), SAME, "CONV_2D RESHAPE"),
    ((1, 3), (1, 5), (2, 1, 9, 3), VALID, "CONV_2D RESHAPE SLICE"),
    ((3, 3), (1, 1), (2, 9, 8, 3), SAME, "CONV_2D"),
    ((2, 4), (1, 1), (2, 9, 8, 3), SAME, "PAD CONV_2D"),
    ((2, 2), (2, 2), (2, 9, 8, 3), VALID, "CONV_2D DEPTH_TO_SPACE"),
    ((4, 4), (2, 2), (2, 9, 8, 3), VALID, "PAD CONV_2D DEPTH_TO_SPACE"),
    ((3, 5), (2, 2), (2, 9, 8, 3), VALID, "PAD CONV_2D DEPTH_TO_SPACE SLICE"),
    ((4, 6), (2, 3), (2, 9, 8, 3), SAME, "PAD CONV_2D RESHAPE TRANSPOSE RESHAPE SLICE"),
    ((3, 3), (2, 1), (2, 9, 8, 3), SAME, "PAD CONV_2D RESHAPE TRANSPOSE RESHAPE"),
])
def test_layouts(tmp_path, kernel, stride, dims, padding, ops):
    b = example(kernel, stride, padding, dims, bias=False)
    _, out = check(tmp_path, b, "--all", named=False)
    assert names(out) == ops.split()


@pytest.mark.parametrize("activation", [S.ActivationFunctionType.RELU, S.ActivationFunctionType.RELU6,
                                        S.ActivationFunctionType.RELU_N1_TO_1])
def test_activation_and_partial_last_group(tmp_path, activation):
    b = example((1, 6), (1, 4), activation=activation, trim=(0, 2))
    _, out = check(tmp_path, b, "--all")
    conv = next(o for o in out.model.subgraphs[0].operators if op_name(out.model, o) == "CONV_2D")
    assert conv.builtinOptions.fusedActivationFunction == activation


@pytest.mark.parametrize("kind", ["half", "int8"])
def test_stored_weights(tmp_path, kind):
    b = example((4, 4), (2, 2), dims=(2, 8, 8, 3), kind=kind)
    _, out = check(tmp_path, b)
    graph = out.model.subgraphs[0]
    conv = next(o for o in graph.operators if op_name(out.model, o) == "CONV_2D")
    if kind == "int8":
        q = graph.tensors[conv.inputs[1]].quantization
        np.testing.assert_allclose(q.scale, [.01, .02, .03, .04] * 4)
        np.testing.assert_array_equal(q.zeroPoint, np.zeros(16))
    else:
        assert names(out).count("DEQUANTIZE") == 1
        assert graph.tensors[graph.operators[0].inputs[0]].type == T.FLOAT16


@pytest.mark.parametrize("padding", [SAME, VALID])
def test_free_lengths(tmp_path, padding):
    b = example((1, 5), (1, 3), padding, computed=True)
    for i in [*b.graph.inputs, *b.graph.outputs]:
        t = b.graph.tensors[i]
        t.shapeSignature = list(t.shape)
        t.shapeSignature[2] = -1
    for length in (4, 15):
        np.savez(tmp_path / f"{length}.npz", x=np.random.default_rng(length).normal(size=(2, 1, length, 3)).astype("f"))
    _, out = check(tmp_path, b, "--all", "--inputs", tmp_path)
    assert "TRANSPOSE_CONV" not in names(out)


def test_counts_limit_and_look(tmp_path, capsys):
    b = example((1, 3), (1, 5))
    src, dst = b.save(tmp_path / "in"), tmp_path / "out"
    assert cli("look", src) == 0
    printed = capsys.readouterr().out
    assert "100.00%" in printed and "on ARM CPUs try deconv" in printed
    assert cli("deconv", src, dst) == 2 and not dst.exists()
    assert "864 -> 1,440 MACs" in capsys.readouterr().out
    assert cli("deconv", src, dst, "--all") == 0
    assert multiply_adds(Model(dst).model) == (0, 1440)
    # Padding adds exactly 50% to the work at length two.
    _, out = check(tmp_path, example(dims=(2, 1, 2, 3)))
    assert multiply_adds(out.model) == (0, 288)


def test_failed_check_writes_no_file(tmp_path, capsys):
    src = example().save(tmp_path / "in")
    dst = tmp_path / "out"
    assert cli("deconv", src, dst, "--min-db", "500") != 0
    assert "below 500 dB" in capsys.readouterr().err
    assert not dst.exists()


@pytest.mark.parametrize("reason", ["integer", "not constant", "free input"])
def test_refuse(tmp_path, capsys, reason):
    b = example()
    if reason == "integer":
        b.graph.tensors[0].type = T.INT8
        b.graph.tensors[b.graph.outputs[0]].type = T.INT8
    elif reason == "not constant":
        i = b.graph.operators[0].inputs[1]
        b.graph.tensors[i].buffer = 0
        b.graph.inputs.append(i)
    else:
        b.graph.tensors[0].shapeSignature = [2, 1, -1, 3]
    assert cli("deconv", b.save(tmp_path / "in"), tmp_path / "out", "--all") == 2
    assert reason in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_vocoder_and_signatures(tmp_path):
    files = []
    for length in (12, 27):
        b = Builder()
        x = b.tensor("mel", (2, 1, length, 16))
        b.graph.inputs = [x]
        for stride, channels in [(4, 16), (3, 8), (2, 4)]:
            up = layer(b, x, (1, 2 * stride), (1, stride), channels=channels)
            x = b.tensor(f"features{stride}", shape(b.graph.tensors[up]))
            b.op(B.LEAKY_RELU, [up], x, S.LeakyReluOptionsT(alpha=.1))
        w = b.tensor("head", (1, 1, 5, 4), data=np.full((1, 1, 5, 4), .05, "f"))
        bias = b.tensor("bias", (1,), data=np.zeros(1, "f"))
        data = b.tensor("samples", (2, 1, length * 24, 1))
        b.op(B.CONV_2D, [x, w, bias], data, S.Conv2DOptionsT(strideH=1, strideW=1))
        out = b.tensor("audio", shape(b.graph.tensors[data]))
        b.op(B.TANH, [data], out)
        b.graph.outputs = [out]
        files.append(f"{length}={b.save(tmp_path / str(length))}")
    src, dst = tmp_path / "joined", tmp_path / "fast"
    assert cli("join", src, *files) == 0
    assert cli("deconv", src, dst) == 0
    assert names(Model(dst)).count("CONV_2D") == 8
    assert cli("check", src, dst) == 0


def test_runtime_bias_and_shared_weights(tmp_path):
    b = example(kind="half")
    _, wi, _, bi = b.graph.operators[-1].inputs
    b.graph.tensors[bi].buffer = 0
    b.graph.inputs.append(bi)
    b.graph.outputs.append(wi)
    _, out = check(tmp_path, b)
    assert names(out).count("DEQUANTIZE") == 1
    graph = out.model.subgraphs[0]
    np.testing.assert_array_equal(np.frombuffer(out.model.buffers[graph.tensors[wi].buffer].data, "<f4"),
                                  np.frombuffer(b.model.buffers[1].data, "<f2").astype("f"))
    assert "TILE" in names(out)


@pytest.mark.parametrize("device,ms,force,expected", [
    ("gpu16", 50, True, None), ("gpu32", 50, False, None),
    ("cpu", 105, False, "too little gain"), ("cpu", 105, True, "requested"),
    ("cpu", 90, False, "faster"), ("cpu16", 90, False, "faster")])
def test_auto(tmp_path, monkeypatch, device, ms, force, expected):
    from test_auto import run
    src = example().save(tmp_path / "in.tflite")
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto, "suggestions", lambda source: [])
    monkeypatch.setattr(auto, "isolated", lambda *args: dict(db=100, exercised=True, outputs=[]))
    monkeypatch.setattr(auto, "time_pair", lambda row, *args, **kw: row.update(before=100, after=ms))
    data, rows = run(src, "--backend", device, *(["--keep-deconv"] if force else []))
    assert rows.get("deconv", {}).get("result") == expected
    assert bool(data["file"]) == (expected in ("requested", "faster"))
    assert auto.decide("deconv", 100, 60, 100, 101, 1000, 700) == "too little gain"


def test_dynamic_cost_uses_supplied_lengths(tmp_path, capsys):
    b = example(computed=True, dims=(2, 1, 1, 3))
    b.graph.tensors[0].shapeSignature = [2, 1, -1, 3]
    b.graph.tensors[b.graph.outputs[0]].shapeSignature = [2, 1, -1, 4]
    np.savez(tmp_path / "long.npz", x=np.ones((2, 1, 8, 3), "f"))
    check(tmp_path, b, "--inputs", tmp_path)
    assert "768 -> 864 MACs on supplied inputs" in capsys.readouterr().out
    np.savez(tmp_path / "short.npz", x=np.ones((2, 1, 1, 3), "f"))
    assert cli("deconv", tmp_path / "source.tflite", tmp_path / "blocked", "--inputs", tmp_path) == 2
    assert "96 -> 192 MACs" in capsys.readouterr().out
    assert not (tmp_path / "blocked").exists()


def test_filter_shared_with_an_unchanged_site(tmp_path):
    b = example(kind="half")
    _, w, _, bias = b.graph.operators[-1].inputs
    x = b.tensor("short", (2, 1, 1, 3))
    y = b.tensor("small", (2, 1, 2, 4))
    b.graph.inputs.append(x)
    b.graph.outputs.append(y)
    dims = b.tensor("shape", [4], T.INT32, np.array([2, 1, 2, 4], "i"))
    b.op(B.TRANSPOSE_CONV, [dims, w, x, bias], y, S.TransposeConvOptionsT(strideH=1, strideW=2))
    _, out = check(tmp_path, b)
    assert names(out).count("TRANSPOSE_CONV") == 1
    assert names(out).count("DEQUANTIZE") == 2


def test_unequal_strides_with_free_width(tmp_path):
    b = example((4, 6), (2, 3), dims=(2, 5, 1, 3), computed=True)
    b.graph.tensors[0].shapeSignature = [2, 5, -1, 3]
    b.graph.tensors[b.graph.outputs[0]].shapeSignature = [2, 10, -1, 4]
    for width in (6, 9):
        np.savez(tmp_path / f"case{width}.npz",
                 x=np.random.default_rng(width).normal(size=(2, 5, width, 3)).astype("f"))
    _, out = check(tmp_path, b, "--inputs", tmp_path)
    assert "TRANSPOSE" in names(out)


def test_deconv_variants_share_convolution(tmp_path):
    from faster_tflite.cut import variants
    from faster_tflite.runtime import CpuRunner
    src = example((1,2), (1,2), VALID).save(tmp_path/'input')
    dst = tmp_path/'output'
    variants(src, dst, {'6': ('main', [(12,6)]), '12': ('main', [])}, convert_deconv=True)
    base, result = Model(src), Model(dst)
    a = np.random.default_rng(42).standard_normal((2,1,12,3)).astype('f')
    y, = CpuRunner(base,base.signatures['main']).call({'x':a}).values()
    buffers = set()
    for key,sig in result.signatures.items():
        g = result.model.subgraphs[sig.graph]
        conv = next(op for op in g.operators if op_name(result.model,op) == 'CONV_2D')
        buffers.add(g.tensors[conv.inputs[1]].buffer)
        z, = CpuRunner(result,sig).call({'x':a[:,:,:int(key)].copy()}).values()
        np.testing.assert_allclose(z,y[:,:,:2*int(key)],atol=1.e-6)
    assert len(buffers) == 1


@pytest.mark.parametrize("kernel,scales,reason", [
    (2, None, "1x1 int8"), (4, [.01], "equal int8"), (4, [.01] * 4, "equal int8"),
])
def test_hybrid_rounding(tmp_path, capsys, kernel, scales, reason):
    b = example(kernel=(1, kernel), kind="int8", dims=(2, 1, 9, 3))
    if scales:
        t = b.graph.tensors[b.graph.operators[-1].inputs[1]]
        t.quantization.scale = scales
        t.quantization.zeroPoint = [0] * len(scales)
    # Silence hides the change in input rounding on XNNPACK.
    np.savez(tmp_path / "silence.npz", x=np.zeros((2, 1, 9, 3), "f"))
    args = [] if scales else ["--inputs", tmp_path / "silence.npz"]
    assert cli("deconv", b.save(tmp_path / "in"), tmp_path / "out", "--all", *args) == 2
    assert reason in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_missing_internal_shape_signatures(tmp_path, capsys):
    b = Builder()
    x, r = [b.tensor(label, (1, 4, 1, 3)) for label in ("x", "relu")]
    b.graph.inputs = [x]
    b.graph.tensors[x].shapeSignature = [1, 4, -1, 3]
    b.op(B.RELU, [x], r)
    up = layer(b, r, (4, 1), (2, 1), computed=True)
    y = b.tensor("y", (1, 8, 1, 4))
    b.op(B.RELU, [up], y)
    b.graph.outputs = [y]
    b.graph.tensors[y].shapeSignature = [1, 8, -1, 4]
    assert cli("deconv", b.save(tmp_path / "in"), tmp_path / "out") == 2
    assert "free reshape axis" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()

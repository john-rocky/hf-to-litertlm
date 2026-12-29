"""Small executable scale systems and operator semantics for fit16."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.auto import rewrite
from faster_tflite.fit16 import Plan, Program, SAME, fit16
from faster_tflite.model import Error, Model, OP, TYPE
from faster_tflite.runtime import Case, CpuRunner, load_cases
from test_tool import Builder, cli, normalization


def scalar(b, value):
    return b.tensor(str(value), (), data=np.array(value, dtype='<f4'))


def run(b, tmp_path, x, **kwargs):
    src = b.save(tmp_path / 'src.tflite')
    dst = tmp_path / 'out.tflite'
    case = Case(tmp_path / 'case.npz', {'x': np.array(x, dtype=np.float32)})
    result = fit16(src, dst, [case], **kwargs)
    assert result['db'] >= 100
    assert result['after'] <= 65504 / 2 ** kwargs.get('margin', 2)
    return result, Model(dst)


@pytest.mark.parametrize('kind', sorted(SAME))
def test_equal_ports(kind):
    # Construct one operator with data ports and a second output where applicable.
    plan = object.__new__(Plan)
    p = plan.program = Program()
    x, y = p.variable(4), p.variable()
    args, outputs = {0: x}, [y]
    if kind in (OP.ADD, OP.SUB, OP.MAXIMUM, OP.MINIMUM, OP.CONCATENATION, OP.PRELU, OP.PACK):
        args[1] = p.variable()
    if kind in (OP.SELECT, OP.SELECT_V2):
        args = {1: x, 2: p.variable()}
    if kind in (OP.SPLIT, OP.SPLIT_V, OP.UNPACK):
        outputs.append(p.variable())
    plan.rule(S.OperatorT(), kind, args, outputs)
    assert p.solve('test') == ([4, 4, 0] if kind == OP.PRELU else [4] * len(p.bounds))


@pytest.mark.parametrize('kind', [
    OP.SOFTMAX, OP.LOGISTIC, OP.RELU6, OP.POW, OP.GELU, OP.EXP, OP.COS, OP.LOG, OP.HARD_SWISH,
    OP.SIN, OP.TANH, OP.GREATER, OP.CAST, OP.IF, OP.WHILE, OP.CUSTOM, OP.FLOOR,
])
def test_boundary(kind):
    plan = object.__new__(Plan)
    p = plan.program = Program()
    plan.rule(S.OperatorT(), kind, {0: p.variable()}, [p.variable()])
    assert p.bounds == [[0, 0], [0, 0]]


@pytest.mark.parametrize('kind,exps', [
    (OP.MUL, (4, 2, 6)), (OP.BATCH_MATMUL, (4, 2, 6)), (OP.DIV, (4, 2, 2)),
    (OP.SQUARE, (4, 8)), (OP.SQUARED_DIFFERENCE, (4, 4, 8)),
    (OP.SQRT, (4, 2)), (OP.RSQRT, (4, -2)),
])
def test_arithmetic(kind, exps):
    plan = object.__new__(Plan)
    p = plan.program = Program()
    plan.rule(S.OperatorT(), kind, {j: p.variable(e, e) for j, e in enumerate(exps[:-1])}, [p.variable()])
    assert p.solve('test') == list(exps)


@pytest.mark.parametrize('kind', [OP.CONV_2D, OP.TRANSPOSE_CONV, OP.FULLY_CONNECTED, OP.DEPTHWISE_CONV_2D])
def test_weight_and_bias(kind):
    plan = object.__new__(Plan)
    p = plan.program = Program()
    plan.constants = {1}
    plan.matcher = SimpleNamespace(producer={})
    x, w, bias, y = p.variable(2, 2), p.variable(), p.variable(), p.variable(6)
    args = {2: x, 1: w, 3: bias} if kind == OP.TRANSPOSE_CONV else {0: x, 1: w, 2: bias}
    plan.rule(S.OperatorT(inputs=[0, 1, 2, 3]), kind, args, [y])
    assert p.solve('test') == [2, 4, 6, 6]


@pytest.mark.parametrize('kind', ['multiply', 'square', 'difference'])
@pytest.mark.parametrize('divide', [True, False])
def test_normalization(tmp_path, kind, divide):
    src = normalization(tmp_path / 'norm.tflite', square_kind=kind, use_div=divide, eps=1.e-5)
    case = tmp_path / 'case.npz'
    np.savez(case, x=np.array([[512, -512, 1024, -1024]], np.float32))
    assert cli('fit16', src, tmp_path / 'out.tflite', '--inputs', case) == 0


@pytest.mark.parametrize('masked', [True, False])
def test_reductions(tmp_path, masked):
    b = Builder()
    dims = (1, 256)
    x = b.tensor('x', dims)
    axis = b.tensor('axis', (1,), TYPE.INT32, np.array([1], dtype='<i4'))
    sq = b.tensor('square', dims)
    b.op(OP.MUL, [x, x], sq)
    total = b.tensor('total', (1, 1))
    b.op(OP.SUM, [sq, axis], total, S.ReducerOptionsT(keepDims=True))
    mean = b.tensor('mean', (1, 1))
    if masked:
        count = b.tensor('count', (1, 1))
        denom = b.tensor('denom', (1, 1))
        b.op(OP.SUM, [x, axis], count, S.ReducerOptionsT(keepDims=True))
        b.op(OP.MUL, [count, scalar(b, 256)], denom)
        b.op(OP.DIV, [total, denom], mean)
    else:
        raw = b.tensor('mean0', (1, 1))
        b.op(OP.MUL, [total, scalar(b, 1/256)], raw)
        b.op(OP.MUL, [raw, scalar(b, 256)], mean)
    adjusted = b.tensor('adjusted', (1, 1))
    b.op(OP.ADD, [mean, scalar(b, 1.e-5)], adjusted, S.AddOptionsT())
    root = b.tensor('root', (1, 1))
    b.op(OP.SQRT, [adjusted], root)
    y = b.tensor('y', dims)
    b.op(OP.DIV, [x, root], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    result, _ = run(b, tmp_path, np.full(dims, 64.))
    assert result['before'] >= 2 ** 20


def residual():
    b = Builder()
    x = b.tensor('x', (1, 4))
    a, stream, y = (b.tensor(label, (1, 4)) for label in ('a', 'stream', 'y'))
    b.op(OP.MUL, [x, scalar(b, 8192)], a)
    b.op(OP.ADD, [a, a], stream, S.AddOptionsT())
    b.op(OP.DIV, [stream, scalar(b, 4096)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    return b


def test_residual(tmp_path):
    result, _ = run(residual(), tmp_path, [[8, 1, -8, 2]])
    assert result['added'] == 0 and result['constants'] == 2


def test_partial_sum(tmp_path):
    b = Builder()
    x = b.tensor('x', (256,))
    axis = b.tensor('axis', (), TYPE.INT32, np.array(0, '<i4'))
    y = b.tensor('y', ())
    b.op(OP.SUM, [x, axis], y, S.ReducerOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    result, _ = run(b, tmp_path, [512, -512] * 128)
    assert result['before'] == 131072 and result['added'] == 2


@pytest.mark.parametrize('bad', [True, False])
def test_refuse_and_leave_no_file(tmp_path, bad):
    b = residual()
    with pytest.raises(Error, match='fixed scale' if bad else 'all measured tensors fit'):
        run(b, tmp_path, [[100000 if bad else .5, 0, 0, 0]])
    assert not (tmp_path / 'out.tflite').exists()


def test_mask(tmp_path):
    b = Builder()
    x = b.tensor('x', (1, 4))
    mask = b.tensor('mask', (4,), data=np.array([0, -1e9, 0, -1e9], '<f4'))
    a = b.tensor('masked', (1, 4))
    b.op(OP.ADD, [x, mask], a, S.AddOptionsT())
    y = b.tensor('y', (1, 4))
    b.op(OP.SOFTMAX, [a], y, S.SoftmaxOptionsT(beta=1.))
    b.graph.inputs, b.graph.outputs = [x], [y]
    result, _ = run(b, tmp_path, [[1, 2, 3, 4]])
    assert result['masks'] and result['after'] == 64


@pytest.mark.parametrize('half', [True, False])
def test_weight_storage(tmp_path, half):
    b = Builder()
    x = b.tensor('x', (1, 4))
    weights = np.array([[16, 16, 16, 16]], np.float16 if half else np.int8)
    w = b.tensor('w', weights.shape, TYPE.FLOAT16 if half else TYPE.INT8, weights)
    f = w
    if half:
        f = b.tensor('float', weights.shape)
        b.op(OP.DEQUANTIZE, [w], f)
    else:
        b.graph.tensors[w].quantization = S.QuantizationParametersT(scale=[1.], zeroPoint=[0])
    a, y = b.tensor('a', (1, 1)), b.tensor('y', (1, 1))
    b.op(OP.FULLY_CONNECTED, [x, f, -1], a, S.FullyConnectedOptionsT())
    b.op(OP.MUL, [a, scalar(b, 1/128)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    result, output = run(b, tmp_path, [[2048]*4])
    assert result['added'] == 0
    t = output.model.subgraphs[0].tensors[w]
    data = output.model.buffers[t.buffer].data
    if half:
        np.testing.assert_array_equal(data.view(np.float16), np.ones(4))
    else:
        np.testing.assert_array_equal(data.view(np.int8), weights.ravel())
        assert t.quantization.scale[0] == 1/16


def test_shared_signatures(tmp_path):
    b = residual()
    b.model.subgraphs.append(deepcopy(b.graph))
    b.save(tmp_path / 'base.tflite')
    sig = deepcopy(b.model.signatureDefs[0])
    sig.subgraphIndex, sig.signatureKey = 1, b'other'
    b.model.signatureDefs.append(sig)
    src = b.save(tmp_path / 'shared.tflite', named=False)
    case = Case(tmp_path/'case.npz', {k+'/x': np.full((1, 4), v, np.float32)
                                      for k, v in [('main', 16), ('other', .125)]})
    dst = tmp_path / 'out.tflite'
    assert fit16(src, dst, [case])['db'] == np.inf
    a, b = Model(dst).model.subgraphs
    assert a.tensors[4].buffer != b.tensors[4].buffer


def test_random_allowed_scales(tmp_path):
    rng = np.random.default_rng(42)
    values = {'x': rng.normal(size=(1, 4)).astype('f')}
    for n in range(12):
        b = residual()
        # The two scalar shifts cancel through the residual addition.
        e = int(rng.integers(-10, 11))
        for i in (4, 5):
            data = b.model.buffers[b.graph.tensors[i].buffer].data.view('<f4')
            data[:] = np.ldexp(data, -e)
        model = Model(b.save(tmp_path / f'{n}.tflite'))
        answer = CpuRunner(model, model.signatures['main'], reference=True).call(values)
        np.testing.assert_array_equal(answer['y'], 4 * values['x'])


def test_clamped_add_is_a_boundary(tmp_path):
    b = residual()
    b.graph.operators[1].builtinOptions.fusedActivationFunction = S.ActivationFunctionType.RELU6
    with pytest.raises(Error, match='float16'):
        run(b, tmp_path, [[16, 16, 16, 16]])


def test_weight_cannot_lose_a_bit():
    from faster_tflite.fit16 import _constant_bounds
    b = Builder()
    weights = np.array([1., 2.**-24], dtype='<f2')
    w = b.tensor('half', (2,), TYPE.FLOAT16, weights)
    assert _constant_bounds(b.model, b.graph.tensors[w]) == (0, 0)


def test_constant_mask_also_visible(tmp_path):
    b = Builder()
    x = b.tensor('x', (4,))
    mask = b.tensor('both', (4,), data=np.array([0, -1e9, 0, -1e9], '<f4'))
    a = b.tensor('masked', (4,))
    b.op(OP.ADD, [x, mask], a, S.AddOptionsT())
    y = b.tensor('y', (4,))
    b.op(OP.SOFTMAX, [a], y, S.SoftmaxOptionsT(beta=1.))
    b.graph.inputs, b.graph.outputs = [x], [y, a]
    with pytest.raises(Error, match='float16'):
        run(b, tmp_path, [1, 2, 3, 4])


def test_only_troubled_component_is_solved():
    p = Program()
    x, y = p.variable(5), p.variable()
    p.equal(x, y)
    boundary = p.variable(0, 0)
    p.wires.append((x, boundary, 4))
    for _ in range(5000):
        p.wires.append((p.variable(), boundary, 4))
    assert list(p.components()) == [{x, y}]
    assert p.solve('components') == [5, 5] + [0]*5001


def test_prefer_small_edges():
    p = Program()
    a, b, c = p.variable(0, 0), p.variable(), p.variable(2)
    p.wires.extend([(a, b, 1), (b, c, 512)])
    assert p.solve('sizes') == [0, 2, 2]


def homogeneous_graph(kind):
    """Put the operator between two free scales, with a large intermediate."""
    b = Builder()
    dims = (1, 2, 2, 4)
    x = b.tensor('x', dims)
    a = b.tensor('a', dims)
    b.op(OP.MUL, [x, scalar(b, 8192)], a)
    b.graph.inputs = [x]

    def attr(value):
        data = np.asarray(value, '<i4')
        return b.tensor(f'attr_{len(b.graph.tensors)}', data.shape, TYPE.INT32, data)

    args, out, options = [a], dims, None
    if kind == OP.RESHAPE:
        out = (1, 16)
        args.append(attr(out))
    elif kind == OP.TRANSPOSE:
        args.append(attr([0, 2, 1, 3]))
    elif kind in (OP.SLICE, OP.STRIDED_SLICE):
        args.extend([attr([0]*4), attr(dims)])
        if kind == OP.STRIDED_SLICE:
            args.append(attr([1]*4))
            options = S.StridedSliceOptionsT()
    elif kind == OP.SQUEEZE:
        options = S.SqueezeOptionsT(squeezeDims=[0])
        out = dims[1:]
    elif kind == OP.EXPAND_DIMS:
        args.append(attr(0))
        out = (1, *dims)
    elif kind == OP.PACK:
        args.append(a)
        options = S.PackOptionsT(axis=0, valuesCount=2)
        out = (2, *dims)
    elif kind == OP.CONCATENATION:
        args.append(a)
        options = S.ConcatenationOptionsT(axis=0)
        out = (2, *dims[1:])
    elif kind in (OP.PAD, OP.MIRROR_PAD, OP.PADV2):
        args.append(attr([[0, 0], [1, 1], [1, 1], [0, 0]]))
        out = (1, 4, 4, 4)
        if kind == OP.MIRROR_PAD:
            options = S.MirrorPadOptionsT()
        if kind == OP.PADV2:
            args.append(scalar(b, 0))
    elif kind in (OP.TILE, OP.BROADCAST_TO):
        out = (2, *dims[1:])
        args.append(attr([2, 1, 1, 1] if kind == OP.TILE else out))
    elif kind == OP.GATHER:
        args.append(attr([0]))
        options = S.GatherOptionsT(axis=0)
    elif kind == OP.GATHER_ND:
        args.append(attr([[0]]))
    elif kind in (OP.SUM, OP.MEAN, OP.REDUCE_MAX, OP.REDUCE_MIN):
        args.append(attr(1))
        options = S.ReducerOptionsT(keepDims=True)
        out = (1, 1, 2, 4)
    elif kind in (OP.AVERAGE_POOL_2D, OP.MAX_POOL_2D, OP.L2_POOL_2D):
        options = S.Pool2DOptionsT(padding=S.Padding.VALID, strideW=1, strideH=1,
                                   filterWidth=2, filterHeight=2)
        out = (1, 1, 1, 4)
    elif kind in (OP.RESIZE_BILINEAR, OP.RESIZE_NEAREST_NEIGHBOR):
        args.append(attr([3, 3]))
        out = (1, 3, 3, 4)
        options = S.ResizeBilinearOptionsT() if kind == OP.RESIZE_BILINEAR else S.ResizeNearestNeighborOptionsT()
    elif kind == OP.LEAKY_RELU:
        options = S.LeakyReluOptionsT(alpha=.25)
    elif kind == OP.PRELU:
        args.append(b.tensor('alpha', (4,), data=np.full((4,), .25, '<f4')))
    elif kind in (OP.ADD, OP.SUB, OP.MAXIMUM, OP.MINIMUM):
        args.append(scalar(b, 1))
        options = {OP.ADD: S.AddOptionsT(), OP.SUB: S.SubOptionsT()}.get(kind)
    elif kind in (OP.SELECT, OP.SELECT_V2):
        cond = b.tensor('cond', dims, TYPE.BOOL, np.ones(dims, bool))
        args = [cond, a, a]
    elif kind in (OP.DEPTH_TO_SPACE, OP.SPACE_TO_DEPTH):
        if kind == OP.DEPTH_TO_SPACE:
            out, options = (1, 4, 4, 1), S.DepthToSpaceOptionsT(blockSize=2)
        else:
            out, options = (1, 1, 1, 16), S.SpaceToDepthOptionsT(blockSize=2)
    elif kind in (OP.SPACE_TO_BATCH_ND, OP.BATCH_TO_SPACE_ND):
        args.extend([attr([1, 1]), attr([[0, 0], [0, 0]])])
    elif kind == OP.REVERSE_V2:
        args.append(attr([1]))
    elif kind in (OP.SPLIT, OP.SPLIT_V, OP.UNPACK):
        if kind == OP.SPLIT:
            args, options = [attr(1), a], S.SplitOptionsT(numSplits=2)
        elif kind == OP.SPLIT_V:
            args, options = [a, attr([1, 1]), attr(1)], S.SplitVOptionsT(numSplits=2)
        else:
            options = S.UnpackOptionsT(num=2, axis=1)
        out = (1, 2, 4) if kind == OP.UNPACK else (1, 1, 2, 4)
    else:
        assert kind in (OP.NEG, OP.ABS, OP.RELU)
    c = b.tensor('c', out)
    b.op(kind, args, c, options)
    if kind == OP.BROADCAST_TO:
        b.model.operatorCodes[b.graph.operators[-1].opcodeIndex].version = 2
    if kind in (OP.SPLIT, OP.SPLIT_V, OP.UNPACK):
        b.graph.operators[-1].outputs.append(b.tensor('unused', out))
    y = b.tensor('y', out)
    b.op(OP.MUL, [c, scalar(b, 1/8192)], y)
    b.graph.outputs = [y]
    return b


@pytest.mark.parametrize('kind', sorted(SAME | {OP.PADV2}))
def test_homogeneous_graph(tmp_path, kind):
    result, _ = run(homogeneous_graph(kind), tmp_path, np.arange(-8, 8).reshape(1, 2, 2, 4))
    assert result['added'] == 0


@pytest.mark.parametrize('kind', [OP.CONV_2D, OP.DEPTHWISE_CONV_2D, OP.TRANSPOSE_CONV])
def test_scaled_kernel(tmp_path, kind):
    b = Builder()
    dims = (1, 2, 2, 1)
    x = b.tensor('x', dims)
    w = b.tensor('w', (1, 1, 1, 1), data=np.array([32.], dtype='<f4'))
    bias = b.tensor('bias', (1,), data=np.array([8.], dtype='<f4'))
    a = b.tensor('a', dims)
    args = [x, w, bias]
    options = dict(padding=S.Padding.VALID, strideW=1, strideH=1)
    if kind == OP.TRANSPOSE_CONV:
        args = [b.tensor('shape', (4,), TYPE.INT32, np.array(dims, '<i4')), w, x, bias]
        opts = S.TransposeConvOptionsT(**options)
    elif kind == OP.DEPTHWISE_CONV_2D:
        opts = S.DepthwiseConv2DOptionsT(depthMultiplier=1, **options)
    else:
        opts = S.Conv2DOptionsT(**options)
    b.op(kind, args, a, opts)
    y = b.tensor('y', dims)
    b.op(OP.MUL, [a, scalar(b, 1/32)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    result, _ = run(b, tmp_path, np.full(dims, 4096.))
    assert result['added'] == 0 and result['constants'] == 3


def test_all_masked_and_overlapping_rows(tmp_path):
    b = Builder()
    x = b.tensor('x', (2, 4))
    m = b.tensor('mask', (2, 4))
    first = b.tensor('first', (2, 4))
    b.op(OP.MUL, [m, scalar(b, -10000)], first)
    second = b.tensor('second', (2, 4), data=np.array([[-1000]*4, [0, -1000]*2], '<f4'))
    combined = b.tensor('combined', (2, 4))
    b.op(OP.ADD, [first, second], combined, S.AddOptionsT())
    logits = b.tensor('logits', (2, 4))
    b.op(OP.ADD, [x, combined], logits, S.AddOptionsT())
    y = b.tensor('y', (2, 4))
    b.op(OP.SOFTMAX, [logits], y, S.SoftmaxOptionsT(beta=1.))
    b.graph.inputs, b.graph.outputs = [x, m], [y]
    case = Case(tmp_path / 'case.npz', {'x': np.array([[.25, .5, .75, 1]]*2, 'f'),
                                        'mask': np.array([[1]*4, [0, 0, 0, 1]], 'f')})
    src, dst = b.save(tmp_path / 'src.tflite'), tmp_path / 'out.tflite'
    res = fit16(src, dst, [case], check_cases=[case])
    assert res['held'] >= 30 and res['db'] >= 60
    assert len(res['masks']) == 2 and all(s.endswith(' -64') for s in res['masks'])


def test_mask_falls_back_independently(tmp_path):
    b = Builder()
    x = b.tensor('x', (1, 4))
    b.graph.inputs = [x]
    for j, beta in enumerate([.001, 1.]):
        m = b.tensor(f'm{j}', (4,), data=np.array([0, -10000, 0, -10000], '<f4'))
        a = b.tensor(f'a{j}', (1, 4))
        b.op(OP.ADD, [x, m], a, S.AddOptionsT())
        y = b.tensor(f'y{j}', (1, 4))
        b.op(OP.SOFTMAX, [a], y, S.SoftmaxOptionsT(beta=beta))
        b.graph.outputs.append(y)
    result, _ = run(b, tmp_path, [[1, 2, 3, 4]])
    assert len(result['masks']) == 1
    assert result['after'] == 10000


def test_reuse_intersects_all_signatures(tmp_path, monkeypatch):
    from faster_tflite.transforms import join
    a = residual().save(tmp_path / "a.tflite")
    src = tmp_path / "multi.tflite"
    join(src, [f"short={a}", f"long={a}"])
    case = Case(tmp_path / "case.npz", {k + "/x": np.full((1, 4), n, np.float32)
                                        for k, n in [("short", 8), ("long", 64)]})
    calls = []
    solve = Program.solve

    def counted(self, label):
        calls.append(label)
        return solve(self, label)

    monkeypatch.setattr(Program, "solve", counted)
    result = fit16(src, tmp_path / "out.tflite", [case])
    assert result["reused"] == 1 and len(calls) == 1
    assert result["after"] <= 65504 / 4 and result["db"] >= 100


def test_skip_solver_when_already_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(Program, "solve", lambda *a: pytest.fail("unnecessary solve"))
    with pytest.raises(Error, match="No solve needed"):
        run(residual(), tmp_path, [[.5, 0, 0, 0]])


def test_solver_crash_diagnostic(monkeypatch):
    import os
    p = Program()
    p.variable(1)
    monkeypatch.setattr(p, "_solve_components", os._exit)
    with pytest.raises(Error, match="fit16 solver failed.*code 17"):
        p.solve(17)


def test_segment_outputs(tmp_path, monkeypatch):
    from faster_tflite import segments
    from faster_tflite.fit16 import _measure
    b = residual()
    passthrough = b.tensor('length', (1,), TYPE.INT32)
    b.graph.inputs.append(passthrough)
    b.graph.outputs.extend([passthrough, scalar(b, .25)])
    src = Model(b.save(tmp_path / 'model'))
    values = {'x': np.array([[8, 1, -8, 2]], 'f'), 'length': np.array([3], 'i')}
    case = Case(tmp_path / 'input.npz', values)
    selected = {'main': [(case, values)]}
    expected = _measure(src, selected)[1]['main', case.path]
    monkeypatch.setattr(segments, 'BLOCK_BYTES', 8)
    actual = _measure(src, selected)[1]['main', case.path]
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize('kind', [OP.MEAN, OP.SUM])
def test_dynamic_reduction(tmp_path, monkeypatch, kind):
    from faster_tflite import segments
    from faster_tflite.norm import trace
    b = Builder()
    x, a, y = b.tensor('x', (4,)), b.tensor('a', (4,)), b.tensor('y', ())
    axis = b.tensor('axis', (), TYPE.INT32)
    b.graph.inputs, b.graph.outputs = [x, axis], [y]
    b.op(OP.NEG, [x], a)
    b.op(kind, [a, axis], y, S.ReducerOptionsT())
    src = Model(b.save(tmp_path / 'model'))
    values = {'x': np.array([9000, -9000]*2, 'f'), 'axis': np.array(0, 'i')}
    case = Case(tmp_path / 'case.npz', values)
    monkeypatch.setattr(segments, 'BLOCK_BYTES', 8)
    stats = trace(src, {'main': [(case, values)]}, sums=True)
    assert stats[0].reductions == {y: 36000}


def test_held_trace_uses_original_indices(tmp_path, monkeypatch):
    from faster_tflite import fit16 as module
    b = Builder()
    x, y = b.tensor('x', (4,)), b.tensor('y', ())
    axis = b.tensor('axis', (), TYPE.INT32, np.array(0, 'i'))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.SUM, [x, axis], y, S.ReducerOptionsT())
    case = Case(tmp_path / 'held.npz', {'x': np.array([9000, -9000]*2, 'f')})
    original = module._measure

    def checked(model, picked):
        # Catch stale indices before passing them to the native interpreter.
        assert len(model.model.subgraphs[0].tensors) == len(Model(model.path).model.subgraphs[0].tensors)
        return original(model, picked)

    monkeypatch.setattr(module, '_measure', checked)
    result, _ = run(b, tmp_path, [8000, -8000]*2, check_cases=[case])
    assert result['held'] == np.inf


def test_segment_fallback_includes_last_output(tmp_path, monkeypatch):
    from faster_tflite import segments
    from faster_tflite.fit16 import _measure
    b = residual()
    labels = b.tensor('labels', (2,), TYPE.STRING)
    key = b.tensor('key', (1,), TYPE.INT32, np.array([1], 'i'))
    picked = b.tensor('picked', (1,), TYPE.STRING)
    b.op(OP.GATHER, [labels, key], picked, S.GatherOptionsT(axis=0))
    b.graph.inputs.append(labels)
    b.graph.outputs.append(picked)
    src = Model(b.save(tmp_path / 'model'))
    values = {'x': np.array([[8, 1, -8, 2]], 'f'), 'labels': np.array([b'a', b'b'], object)}
    case = Case(tmp_path / 'input.npz', values)
    monkeypatch.setattr(segments, 'BLOCK_BYTES', 8)
    actual = _measure(src, {'main': [(case, values)]})[1]['main', case.path]
    assert set(actual) == {'y', 'picked'}
    assert actual['picked'].item() == b'b'


def test_warn_and_check_softmax_mask_approximation(tmp_path, capsys):
    b = Builder()
    x, mask, penalty, logits, y = [b.tensor(name, (1, 2)) for name in ('x', 'mask', 'penalty', 'logits', 'y')]
    b.graph.inputs, b.graph.outputs = [x, mask], [y]
    b.op(OP.MUL, [mask, scalar(b, -10000)], penalty)
    b.op(OP.ADD, [x, penalty], logits, S.AddOptionsT())
    b.op(OP.SOFTMAX, [logits], y, S.SoftmaxOptionsT(beta=1.))
    src = b.save(tmp_path / 'src')
    cal, held = tmp_path / 'cal.npz', tmp_path / 'held.npz'
    for path, weight in [(cal, 1.), (held, .01)]:
        np.savez(path, x=np.array([[0, 1]], 'f'), mask=np.array([[0, weight]], 'f'))
    assert cli('fit16', src, tmp_path / 'out', '--inputs', cal) == 0
    assert cli('fit16', src, tmp_path / 'checked', '--inputs', cal, '--check-inputs', held) == 2
    assert not (tmp_path / 'checked').exists()
    assert 'approximate' in capsys.readouterr().out


def test_check_does_not_need_this_cpu(tmp_path, monkeypatch):
    """The file may be for a GPU, so an operator that the 16-bit CPU kernels refuse must not stop fit16."""
    from faster_tflite import runtime

    def refuse(*args, **options):
        raise AssertionError("compiled for this machine")

    monkeypatch.setattr(runtime.CompiledModel, "from_file", refuse)
    b = Builder()
    x, y = b.tensor("x", (1, 2)), b.tensor("y", (1, 2))
    big = b.tensor("big", (1, 2))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.MUL, [x, scalar(b, 4096.)], big, S.MulOptionsT())
    b.op(OP.MUL, [big, scalar(b, 1 / 4096)], y, S.MulOptionsT())
    src = b.save(tmp_path / "model")
    np.savez(tmp_path / "cal.npz", x=np.array([[100., -3.]], "f"))
    np.savez(tmp_path / "held.npz", x=np.array([[50., 2.]], "f"))
    assert cli("fit16", src, tmp_path / "out", "--inputs", tmp_path / "cal.npz", "--check-inputs", tmp_path / "held.npz") == 0


def small_root(path):
    """A normalization of a nearly silent row: its square, 1e-5, is a half subnormal. Beside it, a number too large for half."""
    b = Builder()
    x, square, root, y, big, z = [b.tensor(n, (1, 2)) for n in ("x", "square", "root", "y", "big", "z")]
    b.graph.inputs, b.graph.outputs = [x], [y, z]
    b.op(OP.MUL, [x, x], square, S.MulOptionsT())
    b.op(OP.RSQRT, [square], root)
    b.op(OP.MUL, [x, root], y, S.MulOptionsT())
    b.op(OP.MUL, [x, scalar(b, 1e8)], big, S.MulOptionsT())
    b.op(OP.MUL, [big, scalar(b, 1e-6)], z, S.MulOptionsT())
    return b.save(path)


@pytest.mark.parametrize("pipeline", [False, True])
def test_small_numbers_are_kept_for_a_gpu(tmp_path, capsys, pipeline):
    src, cal, held = small_root(tmp_path / "src.tflite"), tmp_path / "cal.npz", tmp_path / "held.npz"
    for path, value in ((cal, .0032), (held, .0033)):
        np.savez(path, x=np.array([[value, -.02]], "f"))
    if pipeline:
        assert cli("fit16", src, "--inputs-dir", tmp_path, "--out-dir", tmp_path / "fitted") == 0
        out = tmp_path / "fitted" / "src.tflite"
    else:
        out = tmp_path / "out.tflite"
        assert cli("fit16", src, out, "--inputs", cal, "--check-inputs", held) == 0
    assert "run cpu16 on the new file" in capsys.readouterr().out
    assert cli("check", src, out, "--inputs", held, "--backend", "cpu16") == 1
    assert cli("cpu16", out, tmp_path / "marked.tflite", "--inputs", cal, held) == 0


@pytest.mark.parametrize("half", [False, True])
def test_simulation_that_only_rounds(tmp_path, half):
    from faster_tflite.half_cpu import runner
    kind, dtype = (TYPE.FLOAT16, "e") if half else (TYPE.FLOAT32, "f")
    b = Builder()
    x, y, z = [b.tensor(n, (1, 4), kind) for n in ("x", "y", "z")]
    b.graph.inputs, b.graph.outputs = [x], [y, z]
    b.op(OP.RSQRT, [x], y)
    b.op(OP.SIN, [x], z)
    model = Model(b.save(tmp_path / "model"))
    values = np.array([[1e-5, 4, 20000, 1000]], dtype)
    got = runner(model, model.signatures["main"], arm=False).call({"x": values})
    wide = values.astype(np.float16).astype("f")
    np.testing.assert_allclose(got["y"], 1 / np.sqrt(wide), rtol=1e-3)
    np.testing.assert_allclose(got["z"], np.sin(wide), atol=1e-3)
    assert got["y"].dtype == np.dtype(dtype)
    lost = runner(model, model.signatures["main"]).call({"x": values})
    assert not np.isfinite(lost["y"][0, 0]) and np.isnan(lost["z"][0, 3])


def add_index(b):
    # The two products tie in float32 and after ARM flushes the inputs.
    # Rounding alone takes [2e-8, 4e-8] to [0, 2**-24], changing the index.
    v, scores = [b.tensor(name, (1, 2)) for name in ("v", "scores")]
    factors = b.tensor("factors", (2,), data=np.array([2., 1.], "f"))
    axis = b.tensor("axis", (), TYPE.INT32, np.array(1, "i"))
    i = b.tensor("id", (1,), TYPE.INT32)
    b.op(OP.MUL, [v, factors], scores)
    b.op(OP.ARG_MAX, [scores, axis], i, S.ArgMaxOptionsT(outputType=TYPE.INT32))
    b.graph.inputs.append(v)
    b.graph.outputs.append(i)


@pytest.mark.parametrize("reverse", [False, True])
def test_one_simulation_for_calibration_and_held(tmp_path, reverse, capsys):
    b = Builder()
    x, y, z = [b.tensor(name, (1, 2)) for name in ("x", "y", "z")]
    # Scaling the large weight forces the other weight below the normal range.
    w = b.tensor("w", (2,), data=np.array([131072, 2**-14], "f"))
    b.op(OP.MUL, [x, w], y)
    b.op(OP.MUL, [y, scalar(b, 1/8192)], z)
    b.graph.inputs, b.graph.outputs = [x], [z]
    add_index(b)
    src, dst = b.save(tmp_path / "source"), tmp_path / "out"
    cases = [(1., [2e-8, 4e-8]), (1e-5, [1., 1.])]
    for name, (value, v) in zip(("cal", "held"), reversed(cases) if reverse else cases):
        np.savez(tmp_path / name, x=np.array([[value, 0]], "f"), v=np.array([v], "f"))
    assert cli("fit16", src, dst, "--inputs", tmp_path) == 2
    assert "main/id" in capsys.readouterr().err
    assert not dst.exists()


def test_kernel_failure_does_not_imply_underflow(tmp_path, capsys, monkeypatch):
    from faster_tflite import half_cpu
    monkeypatch.setattr(half_cpu, "native", lambda: False)
    b = residual()
    angle, sine = [b.tensor(name, (1,)) for name in ("angle", "sine")]
    b.op(OP.SIN, [angle], sine)
    b.graph.inputs.append(angle)
    b.graph.outputs.append(sine)
    src, dst = b.save(tmp_path / "source"), tmp_path / "out"
    for name in ("cal", "held"):
        np.savez(tmp_path / name, x=np.full((1, 4), 8, "f"), angle=np.array([1000], "f"))
    assert cli("fit16", src, dst, "--inputs", tmp_path) == 0
    text = capsys.readouterr().out
    assert "not in the simulation of an ARM CPU" in text and "with --inputs" in text
    # Rounding alone passes. The large sine still needs cpu16's angle reduction.
    assert cli("check", src, dst, "--backend", "cpu16", "--inputs", tmp_path) == 1
    marked = tmp_path / "marked"
    assert cli("cpu16", dst, marked, "--inputs", tmp_path) == 0
    assert "reducing angle" in capsys.readouterr().out
    assert cli("check", src, marked, "--backend", "cpu16", "--inputs", tmp_path) == 0


@pytest.mark.parametrize("pipeline", [False, True])
def test_retry_when_arm_cannot_return_an_answer(tmp_path, pipeline, capsys):
    # Flushing u to zero selects index 1 in a one-element table.
    b = residual()
    u, y = [b.tensor(name, (1,)) for name in ("u", "g")]
    p = b.tensor("p", (1,), TYPE.BOOL)
    i = b.tensor("i", (1,), TYPE.INT32)
    w = b.tensor("w", (1,), data=np.array([1.], "f"))
    b.op(OP.LESS_EQUAL, [u, scalar(b, 0)], p, S.LessEqualOptionsT())
    b.op(OP.CAST, [p], i, S.CastOptionsT(inDataType=TYPE.BOOL, outDataType=TYPE.INT32))
    b.op(OP.GATHER, [w, i], y, S.GatherOptionsT(axis=0))
    b.graph.inputs.append(u)
    b.graph.outputs.append(y)
    src, dst = b.save(tmp_path / "source"), tmp_path / "out"
    for name in ("cal", "held"):
        np.savez(tmp_path / name, x=np.full((1, 4), 8, "f"), u=np.array([1e-5], "f"))
    if pipeline:
        assert cli("fit16", src, "--inputs-dir", tmp_path, "--out-dir", dst) == 0
        dst = dst / src.name
    else:
        assert cli("fit16", src, dst, "--inputs", tmp_path) == 0
    assert dst.is_file() and "not in the simulation of an ARM CPU" in capsys.readouterr().out


@pytest.mark.parametrize('called', [False, True])
def test_unmeasured_signature_is_kept(tmp_path, capsys, called):
    b = residual()
    other = deepcopy(b.graph)
    b.model.subgraphs.append(other)
    b.save(tmp_path / 'base.tflite')
    sig = deepcopy(b.model.signatureDefs[0])
    sig.subgraphIndex, sig.signatureKey = (0 if called else 1), b'other'
    b.model.signatureDefs.append(sig)
    src, dst = b.save(tmp_path / 'two.tflite', named=False), tmp_path / 'out.tflite'
    case = tmp_path / 'case.npz'
    np.savez(case, **{'main/x': np.full((1, 4), 16, 'f')})
    assert cli('fit16', src, dst, '--inputs', case) == 2
    assert not dst.exists() and 'use --unmeasured' in capsys.readouterr().err
    assert cli('fit16', src, dst, '--inputs', case, '--unmeasured') == 0
    assert 'other had no cases' in capsys.readouterr().out
    assert 'no inputs for other' in rewrite('fit16', src, tmp_path / 'auto.tflite', load_cases([case]))
    old, new = Model(src), Model(dst)
    x = {'x': np.random.default_rng(1).normal(size=(1, 4)).astype('f')}
    for key in ('main', 'other'):
        np.testing.assert_array_equal(*(CpuRunner(m, m.signatures[key], reference=True).call(x)['y'] for m in (old, new)))
    if not called:
        assert len(new.model.subgraphs[1].operators) == len(old.model.subgraphs[1].operators)


@pytest.mark.parametrize('held', [False, True])
def test_unmeasured_signature_keeps_its_mask(tmp_path, held):
    # Both signatures call one graph. Only the measured one may get a smaller mask.
    b = Builder()
    x, z, y = (b.tensor(label, (1, 2)) for label in ('x', 'z', 'y'))
    mask = b.tensor('mask', (1, 2), data=np.array([[0, -1e9]], 'f'))
    b.op(OP.ADD, [x, mask], z, S.AddOptionsT())
    b.op(OP.SOFTMAX, [z], y, S.SoftmaxOptionsT(beta=1.))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.save(tmp_path / 'base.tflite')
    sig = deepcopy(b.model.signatureDefs[0])
    sig.signatureKey = b'other'
    b.model.signatureDefs.append(sig)
    src, dst = b.save(tmp_path / 'two.tflite', named=False), tmp_path / 'out.tflite'
    np.savez(tmp_path / 'train.npz', **{'main/x': np.zeros((1, 2), 'f')})
    probe = np.array([[0, 100]], 'f')
    np.savez(tmp_path / 'probe.npz', **{'other/x': probe})
    options = ['--check-inputs', tmp_path / 'probe.npz'] if held else []
    assert cli('fit16', src, dst, '--inputs', tmp_path / 'train.npz', *options, '--unmeasured') == 0
    new = Model(dst)
    assert len(new.model.subgraphs) == 2 and new.signatures['main'].graph != new.signatures['other'].graph
    np.testing.assert_array_equal(CpuRunner(new, new.signatures['other'], reference=True).call({'x': probe})['y'], [[1, 0]])


def test_unmeasured_signature_may_return_nan(tmp_path):
    # Random inputs are negative in places, so the square root of the kept signature is NaN before and after.
    b = Builder()
    x, square, y, root = (b.tensor(label, (1, 4)) for label in ('x', 'square', 'y', 'root'))
    b.op(OP.MUL, [x, x], square)
    b.op(OP.SQRT, [square], y)
    b.op(OP.SQRT, [x], root)
    b.graph.inputs, b.graph.outputs = [x], [y, root]
    b.save(tmp_path / 'base.tflite')
    sig = deepcopy(b.model.signatureDefs[0])
    sig.signatureKey = b'spare'
    b.model.signatureDefs.append(sig)
    src, dst = b.save(tmp_path / 'two.tflite', named=False), tmp_path / 'out.tflite'
    np.savez(tmp_path / 'train.npz', **{'main/x': np.full((1, 4), 300, 'f')})
    assert cli('fit16', src, dst, '--inputs', tmp_path / 'train.npz', '--unmeasured') == 0

from itertools import product

import numpy as np
import pytest
from flatbuffers import flexbuffers

from faster_tflite.cli import main
from faster_tflite.fuse import Graph, SWAP_HEADS, fuse, out
from faster_tflite.model import OP, TYPE, Model, code, schema as S, shape
from faster_tflite.runtime import CpuRunner
from test_tool import Builder


class Tiny(Builder):
    def input(self, dims):
        i = self.tensor(str(len(self.graph.inputs)), dims)
        self.graph.inputs.append(i)
        return i

    def const(self, value, dtype=TYPE.INT32):
        data = np.asarray(value, '<i4' if dtype == TYPE.INT32 else '<f4')
        return self.tensor('', data.shape, dtype, data)

    def dims(self, i):
        return shape(self.graph.tensors[i])

    def emit(self, kind, args, dims, opts=None):
        y = self.tensor('result', dims)
        self.op(kind, args, y, opts)
        return y

    def transpose(self, i, perm):
        return self.emit(OP.TRANSPOSE, [i, self.const(perm)], [self.dims(i)[a] for a in perm])

    def cut(self, i, axis, start, length):
        dims = list(self.dims(i))
        if dims[axis] == length:
            return i
        begin = [0] * len(dims)
        begin[axis], dims[axis] = start, length
        return self.emit(OP.SLICE, [i, self.const(begin), self.const(dims)], dims)

    def add(self, i, j):
        return self.emit(OP.ADD, [i, j], self.dims(i), S.AddOptionsT())


def attention(t=5, s=7, n=3, center=True, split_q=True, split_k=True, scale=(1., 1.), adj=False,
              fault=None, head_major=False, block_size=3):
    b = Tiny()
    q = b.input((1, t, n, 8))
    k, v = [b.input((1, s, n, 8)) for _ in range(2)]

    def scaled(i, factor):
        if factor == 1.:
            return i
        return b.emit(OP.MUL, [b.const(factor, TYPE.FLOAT32), i], b.dims(i), S.MulOptionsT())

    q = b.transpose(scaled(q, scale[0]), SWAP_HEADS)
    k = b.transpose(scaled(k, scale[1]), SWAP_HEADS if adj else (0, 2, 3, 1))
    v = b.transpose(v, SWAP_HEADS)
    if center:
        mean = b.emit(OP.MEAN, [v, b.const([3 if fault == 'axis' else 2])],
                      (1, n, 1, 8), S.ReducerOptionsT(keepDims=True))
        v = b.emit(OP.SUB, [v, mean], b.dims(v), S.SubOptionsT())
    chunks = []
    for start in range(0, s, block_size if split_k else s):
        width = min(block_size, s - start) if split_k else s
        chunks.append((start, width, b.cut(v, 2, start, width)))
    rows = []
    for start in range(0, t, 2 if split_q else t):
        length = min(2, t - start) if split_q else t
        part = b.cut(q, 2, start, length)
        dims = (1, n, length, s)
        logits = b.emit(OP.BATCH_MATMUL, [part, k], dims, S.BatchMatMulOptionsT(adjY=adj))
        beta = .5 if start == 2 and fault == 'beta' else 1.
        p = b.emit(OP.SOFTMAX, [logits], dims, S.SoftmaxOptionsT(beta=beta))
        y = None
        for offset, width, val in chunks:
            if fault == 'missing' and start == 2 and offset == 3:
                continue
            prob = b.cut(p, 3, 0 if fault == 'offset' and offset == 3 else offset, width)
            term = b.emit(OP.BATCH_MATMUL, [prob, val], b.dims(part), S.BatchMatMulOptionsT())
            y = term if y is None else b.add(term, y)
        if center and not (fault == 'mean' and start == 2):
            y = b.add(y, mean)
        rows.append(y if head_major else b.transpose(y, SWAP_HEADS))
    if fault == 'order':
        rows.reverse()
    layout = (1, n, t, 8) if head_major else (1, t, n, 8)
    result = rows[0] if len(rows) == 1 else b.emit(OP.CONCATENATION, rows, layout,
                                                  S.ConcatenationOptionsT(axis=2 if head_major else 1))
    b.graph.outputs = [result]
    if fault == 'public':
        b.graph.tensors[p].name = b'prob'
        b.graph.outputs.append(p)
    return b


def compare(src, dst):
    left, right = Model(src), Model(dst)
    rng = np.random.default_rng(0)
    inputs = {k: rng.standard_normal(shape(left.model.subgraphs[0].tensors[i]), dtype=np.float32)
              for k, i in left.signatures['main'].inputs.items()}
    a, b = [CpuRunner(m, m.signatures['main']).call(inputs) for m in (left, right)]
    for label in a:
        assert np.linalg.norm(a[label] - b[label]) < 1e-5 * np.linalg.norm(a[label])
    return right.model


@pytest.mark.parametrize('center,split_q,split_k,cross', list(product([False, True], repeat=4)))
def test_blocks(tmp_path, center, split_q, split_k, cross):
    s, n = (7, 3) if cross else (5, 1)
    src = attention(5, s, n, center, split_q, split_k, adj=not cross).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    row = fuse(src, dst)['signatures']['main']
    assert row['parts']['attention'][:2] == (1, 1)
    model = compare(src, dst)
    graph, body = model.subgraphs
    assert len(graph.operators) == (4 if center else 1)
    op = graph.operators[2 if center else 0]
    assert code(model.operatorCodes[op.opcodeIndex]) == OP.STABLEHLO_COMPOSITE
    assert model.operatorCodes[op.opcodeIndex].version == 1
    assert op.builtinOptions2.name == b'odml.scaled_dot_product_attention'
    assert flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes)) == {'scale': 1.}
    assert [shape(graph.tensors[i]) for i in op.inputs] == [(1, x, n, 8) for x in (5, s, s)]
    assert len(body.operators) == 7


@pytest.mark.parametrize('split', [False, True])
def test_head_major_output(tmp_path, split):
    src = attention(split_q=split, head_major=True).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    assert fuse(src, dst)['checked']
    model = compare(src, dst)
    assert len(model.subgraphs[0].operators) == 5


@pytest.mark.parametrize('scale,attr', [((.125, 1), 1.), ((1, .25), 1.), ((2, 1), 2.),
                                       ((1, 3), 3.), ((2, 3), 6.)])
def test_scale(tmp_path, scale, attr):
    src = attention(scale=scale).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    fuse(src, dst, 'attention-flash')
    model = compare(src, dst)
    op, = (op for op in model.subgraphs[0].operators if op.builtinOptions2)
    assert flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes)) == {'scale': attr}
    assert sum(code(model.operatorCodes[o.opcodeIndex]) == OP.MUL
               for o in model.subgraphs[0].operators) == sum(f < 1 for f in scale)


@pytest.mark.parametrize('fault', ['axis', 'mean', 'order', 'beta', 'offset', 'missing', 'public'])
def test_refuse_whole_group(tmp_path, fault):
    src = attention(fault=fault).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    row = fuse(src, dst, 'attention-flash')['signatures']['main']
    matched, total, reasons = row['parts']['attention-flash']
    assert (matched, total, sum(reasons.values())) == (0, 1, 1)
    assert row['before'] == row['after'] and len(Model(dst).model.subgraphs) == 1


@pytest.mark.parametrize('t,s', [(4097, 8192), (32769, 8192), (1023, 65536)])
def test_large_fallback(t, s):
    b = attention(t, s, 8, False, False, False)
    g = Graph(b.model, b.graph, {'params': {}, 'bodies': {}}, max_keys=s)
    g.fuse_attention(next(g.attention_groups()), False)
    body = b.model.subgraphs[1]
    scores = [shape(body.tensors[out(op)]) for op in body.operators if g.kind(op) == OP.SOFTMAX]
    assert sum(d[2] for d in scores) == t and max(map(np.prod, scores)) <= 2 ** 28
    assert len(b.graph.operators) == 1


def lora(fc, dynamic=None, shared=False):
    b = Tiny()
    rng = np.random.default_rng(13)
    x = b.input((1, 5, 8))

    def param(name, dims):
        return b.input(dims) if name == dynamic else b.const(rng.normal(size=dims), TYPE.FLOAT32)

    def linear(i, name, width):
        dims = b.dims(i)
        w = param(name, (width, dims[-1]) if fc else (dims[-1], width))
        if fc:
            bias = param('bias', (width,)) if name == 'base' else -1
            return b.emit(OP.FULLY_CONNECTED, [i, w, bias], (*dims[:-1], width),
                          S.FullyConnectedOptionsT(keepNumDims=True))
        return b.emit(OP.BATCH_MATMUL, [i, w], (*dims[:-1], width), S.BatchMatMulOptionsT())

    low = linear(x, 'down', 2)
    gated = b.emit(OP.MUL, [param('gate', (1, 2)), low], b.dims(low), S.MulOptionsT())
    for width in ([6, 4] if shared else [6]):
        y = linear(x, 'base', width)
        if not fc:
            y = b.add(y, param('bias', (width,)))
        result = b.add(linear(gated, 'up', width), y)
        b.graph.tensors[result].name = b'other' if width == 4 else b'result'
        b.graph.outputs.append(result)
    return b


@pytest.mark.parametrize('fc,dynamic', list(product([True, False], [None, 'gate', 'down', 'base', 'up'])))
def test_lora(tmp_path, capsys, fc, dynamic):
    src = lora(fc, dynamic, shared=True).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    assert not fuse(src, tmp_path / 'default')['checked']
    assert main(['fuse', str(src), str(dst), '--merge-lora']) == 0
    log = capsys.readouterr().out
    if dynamic:
        assert 'lora matched 0 of 2' in log and ('gate' if dynamic == 'gate' else 'weights') in log
    else:
        assert 'lora matched 2 of 2' in log
        model = compare(src, dst)
        assert len(model.subgraphs[0].operators) == (2 if fc else 4)


def test_lora_flattened_base(tmp_path):
    b = lora(True)
    _, base, _ = [op for op in b.graph.operators if code(b.model.operatorCodes[op.opcodeIndex])
                  == OP.FULLY_CONNECTED]
    base.builtinOptions.keepNumDims = False
    b.graph.tensors[out(base)].shape = [5, 6]
    src = b.save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    assert fuse(src, dst, merge_lora=True)['checked']
    model = compare(src, dst)
    assert len(model.subgraphs[0].operators) == 2


@pytest.mark.parametrize("part", ["attention", "attention-flash"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("keys,extra,fused", [
    (2048, [], True), (2049, [], False), (2049, ["--max-keys", "2049"], True),
    (2048, ["--max-keys", "2047"], False),
])
def test_key_limit(tmp_path, capsys, part, masked, keys, extra, fused):
    from test_fuse import attention_graph
    # Short queries and several smaller key blocks still have one long softmax.
    b = attention_graph(keys=keys) if masked else attention(s=keys, block_size=1024)
    src, dst = b.save(tmp_path / "source"), tmp_path / "out"
    assert main(["fuse", str(src), str(dst), "--parts", part, *extra]) == 0
    log = capsys.readouterr().out
    assert log.count("GPU FP16 accumulation") == int(not fused)
    model = Model(dst).model
    assert len(model.subgraphs) == 1 + fused
    if not fused:
        assert f"{keys} keys exceed --max-keys" in log
        def kinds(m):
            return [code(m.operatorCodes[o.opcodeIndex]) for o in m.subgraphs[0].operators]
        assert kinds(model) == kinds(b.model)
    compare(src, dst)


def test_rank3_key_limit(tmp_path):
    from test_fuse import vision_attention
    src = vision_attention(rank3=True).save(tmp_path / "source")
    result = fuse(src, tmp_path / "out", "attention-flash", max_keys=4)
    assert not result["checked"]
    reasons = result["signatures"]["main"]["parts"]["attention-flash"][2]
    assert "5 keys exceed --max-keys 4" in next(iter(reasons))

from itertools import product
import shlex

import numpy as np
import pytest
from flatbuffers import flexbuffers

from faster_tflite.cli import main
from faster_tflite.fuse import Graph, NoMatch, SWAP_HEADS, fuse, out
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
              fault=None, head_major=False, block_size=3, q_step=2, constants=False, builder=None):
    b = builder or Tiny()
    q = b.input((1, t, n, 8))
    rng = np.random.default_rng(3)
    k, v = [b.const(rng.normal(size=(1, s, n, 8)), TYPE.FLOAT32) if constants else b.input((1, s, n, 8))
            for _ in range(2)]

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
    for start in range(0, t, q_step if split_q else t):
        length = min(q_step, t - start) if split_q else t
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
    b.graph.outputs.append(result)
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


@pytest.mark.parametrize('parts', [None, 'attention', 'attention-flash'])
def test_long_sum_requires_opt_in(tmp_path, capsys, parts):
    src = attention(s=3072, split_k=False).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    flags = ['--parts', parts] if parts else []
    assert main(['fuse', str(src), str(dst), *flags]) == 0
    log = capsys.readouterr().out
    assert f"{parts or 'attention'} matched 0 of 1 (1 skipped)" in log
    assert '3072 keys exceed --max-keys 2048' in log
    assert 'attention-blocks matched' not in log
    assert ('qkv matched' in log) == (parts is None)
    assert src.read_bytes() == dst.read_bytes()


@pytest.mark.parametrize('width', [1024, 2048])
def test_short_sums_unchanged(tmp_path, capsys, width):
    src = attention(t=25, n=16, s=12294, q_step=2, block_size=width).save(tmp_path / 'src')
    assert not fuse(src, tmp_path / 'default')['checked']
    assert src.read_bytes() == (tmp_path / 'default').read_bytes()
    dst = tmp_path / 'dst'
    result = fuse(src, dst, 'attention-blocks')
    matched, total, reasons = result['signatures']['main']['parts']['attention-blocks']
    assert (matched, total) == (0, 1)
    assert f'{width} keys at a time' in next(iter(reasons))
    assert src.read_bytes() == dst.read_bytes()
    assert main(['look', str(src)]) == 0
    assert 'attention-blocks' not in capsys.readouterr().out


@pytest.mark.parametrize('size,width', [(1088, 1088), (2049, 1025), (2050, 1024)])
def test_blocks_must_shorten_sum(tmp_path, size, width):
    src = attention(s=size, block_size=width).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    result = fuse(src, dst, 'attention-blocks', max_keys=1000)
    reasons = result['signatures']['main']['parts']['attention-blocks'][2]
    assert 'shorten' in next(iter(reasons))
    assert src.read_bytes() == dst.read_bytes()


@pytest.mark.parametrize('part', ['attention', 'attention-flash'])
def test_pack_and_block_together(tmp_path, capsys, part):
    b = attention(s=7, split_k=False, split_q=False, center=False)
    b.graph.tensors[b.graph.outputs[0]].name = b'short'
    src = attention(s=3072, split_k=False, builder=b).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    assert main(['fuse', str(src), str(dst), '--parts', f'{part},attention-blocks']) == 0
    log = capsys.readouterr().out
    assert f'{part} matched 1 of 2' in log and 'attention-blocks matched 1 of 1' in log
    model = compare(src, dst)
    g = Graph(model, model.subgraphs[0], {})
    assert sum(g.kind(op) == OP.STABLEHLO_COMPOSITE for op in g.graph.operators) == 1
    assert [g.dims(out(op)) for op in g.graph.operators if g.kind(op) == OP.SOFTMAX] == [
        (1, 3, t, 3072) for t in (2, 2, 1)]


def test_look_reports_longest_repairable_sum(tmp_path, capsys):
    from faster_tflite.transforms import join
    from test_fuse import attention_graph

    a = attention(s=3000, block_size=2300).save(tmp_path / 'a')
    b = attention(s=4000, block_size=2800).save(tmp_path / 'b')
    masked = attention_graph(keys=5000).save(tmp_path / 'masked')
    shared = attention(s=6000, split_k=False, fault='public').save(tmp_path / 'shared')
    src = tmp_path / 'several groups.tflite'
    join(src, [f'a={a}', f'b={b}', f'masked={masked}', f'shared={shared}'])
    src.with_suffix('.blocked.tflite').touch()
    assert main(['look', str(src)]) == 0
    line, = [line for line in capsys.readouterr().out.splitlines() if 'attention-blocks' in line]
    assert '2800 keys' in line and 'GPU' in line and '16-bit' in line and 'accuracy' in line
    assert 'check --backend gpu16' in line and 'Try fuse --parts' not in line
    args = shlex.split(line[line.index('uv run faster.py fuse'):])
    assert args[-2:] == ['--parts', 'attention-blocks']
    assert main(args[3:]) == 0
    assert capsys.readouterr().out.count('attention-blocks matched 1') == 2


def test_blocks_ignore_mask_and_rank3(tmp_path, capsys):
    from test_fuse import attention_graph, vision_attention

    for name, b in [('masked', attention_graph(keys=3072)), ('rank3', vision_attention(rank3=True))]:
        src, dst = b.save(tmp_path / name), tmp_path / (name + '-out')
        assert not fuse(src, dst, 'attention-blocks', max_keys=4)['checked']
        assert src.read_bytes() == dst.read_bytes()
        assert main(['look', str(src)]) == 0
        assert 'attention-blocks' not in capsys.readouterr().out


@pytest.mark.parametrize('part', ['attention', 'attention-flash'])
@pytest.mark.parametrize('center,adj,constants,head_major', [(False, True, False, True), (True, False, True, False)])
def test_reblock_cross(tmp_path, part, center, adj, constants, head_major):
    src = attention(t=7, s=3101, n=2, center=center, adj=adj, constants=constants,
                    head_major=head_major, block_size=2400, scale=(.5, 2.)).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    result = fuse(src, dst, f'{part},attention-blocks')
    assert result['checked'] == ['main']
    row = result['signatures']['main']
    assert row['parts'][part][:2] == (0, 1)
    assert row['parts']['attention-blocks'][:2] == (1, 1)
    assert row['blocked'] == {3101: 1}
    model = compare(src, dst)
    graph, = model.subgraphs
    g = Graph(model, graph, {})
    lengths = [2, 2, 2, 1]
    assert [g.dims(out(op)) for op in graph.operators if g.kind(op) == OP.SOFTMAX] == [
        (1, 2, t, 3101) for t in lengths]
    slices = [g.dims(out(op)) for op in graph.operators if g.kind(op) == OP.SLICE]
    widths = [1024, 1024, 1053]
    assert [d for d in slices if d[-1] == 8] == [(1, 2, t, 8) for t in [2, *widths, 2, 2, 1]]
    assert [d for d in slices if d[-1] != 8] == [(1, 2, t, w) for t in lengths for w in widths]
    assert sum(g.kind(op) == OP.ADD for op in graph.operators) == (2 + center) * len(lengths)
    again = fuse(dst, tmp_path / 'again', f'{part},attention-blocks')
    assert not again['checked'] and dst.read_bytes() == (tmp_path / 'again').read_bytes()
    assert fuse(dst, tmp_path / 'forced', part, max_keys=3101)['checked']


def test_reblock_self_shared_values():
    b = attention(t=12294, s=12294, n=4, q_step=1024, block_size=4096)
    g = Graph(b.model, b.graph, {'params': {}})
    g.reblock(next(g.attention_groups()))
    scores = [g.dims(out(op)) for op in b.graph.operators if g.kind(op) == OP.SOFTMAX]
    assert scores == [(1, 4, t, 12294) for t in [1024] * 12 + [6]]
    values = [op for op in b.graph.operators if g.kind(op) == OP.SLICE and g.dims(out(op))[-1] == 8
              and g.producer(op.inputs[0], OP.SUB)]
    assert len(values) == 12 and all(len(g.users[out(op)]) == 13 for op in values)
    assert [g.dims(out(op))[2] for op in values] == [1024] * 11 + [1030]


@pytest.mark.parametrize('heads,t,step,width,refusal', [
    (32, 4097, 512, 4096, None), (32, 4096, 1024, 1024, 'shorten'), (32769, 3, 1, 1024, 'shorten'),
])
def test_reblock_score_budget(heads, t, step, width, refusal):
    b = attention(t=t, s=8192, n=heads, q_step=step, block_size=width, center=False)
    g = Graph(b.model, b.graph, {'params': {}}, max_keys=1000)
    group = next(g.attention_groups())
    if refusal:
        before = list(b.graph.operators)
        with pytest.raises(NoMatch, match=refusal):
            g.reblock(group)
        assert b.graph.operators == before
        if heads == 32769:
            g.max_keys = 8192
            with pytest.raises(NoMatch, match='1 GiB'):
                g.fuse_attention(group, False)
            assert b.graph.operators == before
    else:
        g.reblock(group)
        scores = [g.dims(out(op)) for op in b.graph.operators if g.kind(op) == OP.SOFTMAX]
        assert [d[2] for d in scores] == [512] * 8 + [1]
        assert max(map(np.prod, scores)) <= 2 ** 28


@pytest.mark.parametrize('force', [False, True])
def test_long_shared_intermediate(tmp_path, force):
    src = attention(s=3000, block_size=512 if force else 2500, fault='public').save(tmp_path / 'src')
    part = 'attention' if force else 'attention-blocks'
    result = fuse(src, tmp_path / 'dst', part, max_keys=3000 if force else 2048)
    assert not result['checked']
    reasons = result['signatures']['main']['parts'][part][2]
    assert 'outside' in next(iter(reasons))
    assert src.read_bytes() == (tmp_path / 'dst').read_bytes()


def test_existing_long_attention(tmp_path, capsys):
    src = attention(t=3, s=2049, block_size=512).save(tmp_path / 'src')
    old, dst = tmp_path / 'old', tmp_path / 'dst'
    fuse(src, old, max_keys=2049)
    assert main(['fuse', str(old), str(dst)]) == 0
    log = capsys.readouterr().out
    assert '2049 keys' in log and 'Already fused odml.scaled_dot_product_attention' in log
    assert 'fuse again on the original' in log and old.read_bytes() == dst.read_bytes()
    assert 'No groups fused. No CPU answers were compared. Keep the original.' in log
    assert main(['fuse', str(old), str(tmp_path / 'higher'), '--max-keys', '2049']) == 0
    assert 'Already fused' not in capsys.readouterr().out


@pytest.mark.parametrize('attrs,dims,expected', [
    ({}, [1, 2, 3072, 8], '3072 keys'),
    ({'k_ts_idx': 2}, [1, 2, 4096, 8], '4096 keys'),
    ({'k_ts_idx': 3}, [1, 2, 8, 8192], '8192 keys'),
    ({'k_ts_idx': 3}, [1, 2, 8, -1], 'unknown length'),
    ({'k_ts_idx': 1}, [1, 2, 8, 8192], 'unknown length'),
])
def test_nested_transposed_attention(tmp_path, capsys, attrs, dims, expected):
    from test_fuse import composite

    b = Tiny()
    q = b.input((1, 2, 3, 8))
    k = b.input([max(d, 1) for d in dims])
    v = b.input((1, 2, 8, max(1, dims[attrs.get('k_ts_idx', 2)])))

    def body(q, k, v):
        b.graph.tensors[k].shapeSignature = dims
        return composite(b, 'odml.sdpa_transposed', attrs, [q, k, v], lambda q, k, v: q)

    b.graph.outputs = [composite(b, 'outer', {}, [q, k, v], body)]
    composite(b, 'unused', {}, [q, k, v], body)
    b.graph.operators.pop()
    src = b.save(tmp_path / 'src')
    assert main(['fuse', str(src), str(tmp_path / 'dst')]) == 0
    log = capsys.readouterr().out
    assert 'subgraph 1' in log and log.count(expected) == 1


@pytest.mark.parametrize('keys', [2048, 2049])
@pytest.mark.parametrize('backend', ['cpu', 'cpu16', 'gpu16', 'gpu32'])
def test_check_warns_about_gpu_accumulation(tmp_path, capsys, monkeypatch, keys, backend):
    src = attention(t=3, n=1, s=keys, split_q=False, split_k=False, center=False).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    fuse(src, dst, max_keys=keys)
    if backend.startswith('gpu'):
        monkeypatch.setattr('faster_tflite.cli.compile_model', lambda *_: None)
    # LiteRT 2.5.0 can not open the fused step in 16-bit floats on an ARM CPU.
    assert main(['check', str(src), str(dst), '--backend', backend, '--min-db', '0']) == (2 if backend == 'cpu16' else 0)
    log = capsys.readouterr().out
    expected = int(backend == 'gpu16' and keys > 2048)
    assert log.count('Already fused') == log.count('compare --backend gpu16 with --backend gpu32') == expected


def test_reblock_different_head_widths(tmp_path):
    b = Tiny()
    q = b.input((2, 3, 1, 5))
    k = b.input((2, 3, 5, 3072))
    v = b.input((2, 3, 3072, 7))
    scores = (2, 3, 1, 3072)
    logits = b.emit(OP.BATCH_MATMUL, [q, k], scores, S.BatchMatMulOptionsT())
    p = b.emit(OP.SOFTMAX, [logits], scores, S.SoftmaxOptionsT(beta=1.))
    b.graph.outputs = [b.emit(OP.BATCH_MATMUL, [p, v], (2, 3, 1, 7), S.BatchMatMulOptionsT())]
    src = b.save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    assert fuse(src, dst, 'attention-blocks')['checked']
    assert len(compare(src, dst).subgraphs[0].operators) == 13


@pytest.mark.parametrize('keys,widths', [(2049, [1024, 1025]), (3071, [1024, 1024, 1023]),
                                         (4096, [1024] * 4)])
@pytest.mark.parametrize('split_q,split_k', [(True, False), (False, False), (False, True)])
def test_shorten_longest_sum(tmp_path, keys, widths, split_q, split_k):
    src = attention(t=5, s=keys, split_q=split_q, split_k=split_k, center=False,
                    block_size=2048).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    row = fuse(src, dst, 'attention-blocks', max_keys=2047)['signatures']['main']
    assert row['parts']['attention-blocks'][:2] == (1, 1)
    model = compare(src, dst)
    graph, = model.subgraphs
    g = Graph(model, graph, {})
    lengths = [2, 2, 1] if split_q else [5]
    assert [g.dims(out(op)) for op in graph.operators if g.kind(op) == OP.SOFTMAX] == [
        (1, 3, t, keys) for t in lengths]
    products = [op for op in graph.operators if g.kind(op) == OP.BATCH_MATMUL]
    assert [g.dims(op.inputs[0])[-1] for op in products] == [8, *widths] * len(lengths)
    assert [g.dims(op.inputs[1])[2] for op in products] == [8, *widths] * len(lengths)
    assert sum(g.kind(op) == OP.ADD for op in graph.operators) == (len(widths) - 1) * len(lengths)


@pytest.mark.parametrize('part', ['attention', 'attention-flash'])
def test_preserve_long_mask(tmp_path, part):
    from test_fuse import attention_graph

    src = attention_graph(keys=3071).save(tmp_path / 'src')
    dst = tmp_path / 'dst'
    assert not fuse(src, dst, part)['checked']
    assert src.read_bytes() == dst.read_bytes()


def test_warning_once_per_layout(tmp_path, monkeypatch, capsys):
    from test_fuse import attention_graph
    from faster_tflite.transforms import join

    src = attention_graph(keys=3071).save(tmp_path / 'src')
    a, b, both = (tmp_path / name for name in ('a', 'b', 'both'))
    fuse(src, a, 'attention', max_keys=3071)
    fuse(src, b, 'attention-flash', max_keys=3071)
    join(both, [f'a={a}', f'b={b}', f'c={a}'])
    monkeypatch.setattr('faster_tflite.cli.compile_model', lambda *_: None)
    monkeypatch.setattr('faster_tflite.cli.gpu_available', lambda: False)
    for command in (['look', str(both)], ['fuse', str(both), str(tmp_path / 'dst')],
                    ['check', str(both), str(both), '--backend', 'gpu16']):
        assert main(command) == 0
        log = capsys.readouterr().out
        for label in ('odml.sdpa_transposed', 'odml.scaled_dot_product_attention'):
            assert log.count('Already fused ' + label) == 1
        assert log.count('compare --backend gpu16 with --backend gpu32') == 1


def test_lower_limit_reblocks_only_above_it(tmp_path):
    src = attention(s=1536, split_k=False).save(tmp_path / 'src')
    for limit in (1535, 1536):
        dst = tmp_path / str(limit)
        result = fuse(src, dst, 'attention,attention-blocks', max_keys=limit)
        assert result['checked'] == ['main']
        model = compare(src, dst)
        assert len(model.subgraphs) == (1 if limit < 1536 else 2)


def test_dynamic_standard_key_axis(tmp_path, monkeypatch, capsys):
    from faster_tflite.model import write_verified

    src = attention(s=7, center=False).save(tmp_path / 'src')
    old = tmp_path / 'old'
    fuse(src, old)
    model = Model(old).model
    graph = model.subgraphs[0]
    op, = graph.operators
    graph.tensors[op.inputs[1]].shapeSignature = [1, -1, 3, 8]
    dynamic = tmp_path / 'dynamic'
    write_verified(dynamic, model)
    monkeypatch.setattr('faster_tflite.cli.compile_model', lambda *_: None)
    monkeypatch.setattr('faster_tflite.cli.gpu_available', lambda: False)
    for command in (['look', str(dynamic)], ['fuse', str(dynamic), str(tmp_path / 'dst')],
                    ['check', str(src), str(dynamic), '--backend', 'gpu16']):
        assert main(command) == 0
        log = capsys.readouterr().out
        assert 'unknown length' in log and '7 keys' not in log


def test_warning_names_every_place(tmp_path, monkeypatch, capsys):
    from faster_tflite.transforms import join

    src = attention(t=3, n=1, s=3071, split_q=False, split_k=False, center=False).save(tmp_path / 'src')
    one, both = tmp_path / 'one', tmp_path / 'both'
    fuse(src, one, max_keys=3071)
    join(both, [f'a={one}', f'b={one}'])
    numbers = [i for i, graph in enumerate(Model(both).model.subgraphs)
               if any(op.builtinOptions2 is not None for op in graph.operators)]
    assert len(numbers) == 2
    monkeypatch.setattr('faster_tflite.cli.compile_model', lambda *_: None)
    monkeypatch.setattr('faster_tflite.cli.gpu_available', lambda: False)
    for command in (['look', str(both)], ['fuse', str(both), str(tmp_path / 'dst')],
                    ['check', str(both), str(both), '--backend', 'gpu16']):
        assert main(command) == 0
        log = capsys.readouterr().out
        assert f"3071 keys at 2 places in subgraphs {', '.join(map(str, numbers))})" in log

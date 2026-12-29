import numpy as np
import pytest
from flatbuffers import flexbuffers

from faster_tflite.cli import main
from faster_tflite.fuse import fuse
from faster_tflite.model import OP, TYPE, Error, Model, code, operation, schema as S, shape
from faster_tflite.runtime import CpuRunner
from faster_tflite.transforms import join
from test_tool import Builder


def node(b, op, args, dims, options=None, label=None, dtype=TYPE.FLOAT32):
    y = b.tensor(label or f"t{len(b.graph.tensors)}", dims, dtype)
    b.op(op, args, y, options)
    return y


def const(b, value, dtype=TYPE.INT32):
    value = np.asarray(value, dtype={TYPE.INT32: "<i4", TYPE.FLOAT32: "<f4"}[dtype])
    return b.tensor(f"c{len(b.graph.tensors)}", value.shape, dtype, value)


def view(b, i, dims):
    return node(b, OP.RESHAPE, [i, const(b, dims)], dims)


def transpose(b, i, axes):
    return node(b, OP.TRANSPOSE, [i, const(b, axes)], tuple(b.graph.tensors[i].shape[a] for a in axes))


def fc(b, i, rows, dtype, seed):
    rng = np.random.default_rng(seed)
    dims = b.graph.tensors[i].shape
    weights = rng.integers(-7, 8, (rows, dims[-1]), dtype=np.int8)
    scales = rng.uniform(.04, .18, rows).astype(np.float32)
    if dtype == TYPE.FLOAT32:
        data = weights.astype(np.float32) * np.float32(.125)
    elif dtype == TYPE.INT4:
        data = (weights[:, ::2] & 15) | ((weights[:, 1::2] & 15) << 4)
    else:
        data = weights
    w = b.tensor(f"weights{seed}", weights.shape, dtype, data)
    if dtype != TYPE.FLOAT32:
        b.graph.tensors[w].quantization = S.QuantizationParametersT(
            scale=scales, zeroPoint=np.zeros(rows, np.int64))
    y = b.tensor(f"fc{seed}", (*dims[:-1], rows))
    version = {TYPE.FLOAT32: 1, TYPE.INT8: 12, TYPE.INT4: 5}[dtype]
    b.graph.operators.append(operation(b.model, OP.FULLY_CONNECTED, [i, w, -1], [y],
                                       S.FullyConnectedOptionsT(keepNumDims=True), version))
    return y


def composite(b, label, attrs, args, calculate):
    root, index = b.graph, len(b.model.subgraphs)
    b.graph = S.SubGraphT(name=label.encode(), tensors=[], inputs=[], outputs=[], operators=[])
    b.model.subgraphs.append(b.graph)
    for i in args:
        t = root.tensors[i]
        b.graph.inputs.append(b.tensor(t.name.decode(), t.shape, t.type))
    y = calculate(*b.graph.inputs)
    b.graph.outputs = [y]
    dims = b.graph.tensors[y].shape
    b.graph = root
    result = b.tensor(f"t{len(root.tensors)}", dims)
    op = operation(b.model, OP.STABLEHLO_COMPOSITE, args, [result])
    op.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
    op.builtinOptions2 = S.StableHLOCompositeOptionsT(
        name=label.encode(), decompositionSubgraphIndex=index,
        compositeAttributes=np.frombuffer(flexbuffers.Dumps(attrs), np.uint8))
    root.operators.append(op)
    return result


def rms(b, x, gamma, epsilon):
    dims = tuple(b.graph.tensors[x].shape)

    def calculate(x, scale):
        sq = node(b, OP.MUL, [x, x], dims, S.MulOptionsT())
        reduced = (*dims[:-1], 1)
        mean = node(b, OP.MEAN, [sq, const(b, [-1])], reduced, S.ReducerOptionsT(keepDims=True))
        add = node(b, OP.ADD, [mean, const(b, epsilon, TYPE.FLOAT32)], reduced, S.AddOptionsT())
        inverse = node(b, OP.RSQRT, [add], reduced)
        norm = node(b, OP.MUL, [x, inverse], dims, S.MulOptionsT())
        return node(b, OP.MUL, [norm, scale], dims, S.MulOptionsT())

    return composite(b, "odml.rms_norm", {"epsilon": epsilon}, [x, gamma], calculate)


def rope(b, x, pos, proportion=1.0, minimum=1.0, maximum=10000.0):
    dims = tuple(b.graph.tensors[x].shape)
    half = dims[-1] // 2

    def calculate(x, pos):
        p = view(b, pos, (1, 1, dims[2], 1))
        freq = minimum * (maximum / minimum) ** (-np.arange(half, dtype=np.float32) / half)
        freq[int(half * proportion):] = 0
        angle = node(b, OP.MUL, [p, const(b, freq, TYPE.FLOAT32)], (1, 1, dims[2], half),
                     S.MulOptionsT())
        sin = node(b, OP.SIN, [angle], (1, 1, dims[2], half))
        cos = node(b, OP.COS, [angle], (1, 1, dims[2], half))
        small = (*dims[:-1], half)
        parts = [node(b, OP.SLICE, [x, const(b, [0, 0, 0, offset]), const(b, small)], small)
                 for offset in (0, half)]
        ac, bs, bc, ass = [node(b, OP.MUL, [part, factor], small, S.MulOptionsT())
                          for part, factor in ((parts[0], cos), (parts[1], sin),
                                               (parts[1], cos), (parts[0], sin))]
        a = node(b, OP.SUB, [ac, bs], small, S.SubOptionsT())
        c = node(b, OP.ADD, [bc, ass], small, S.AddOptionsT())
        return node(b, OP.CONCATENATION, [a, c], dims, S.ConcatenationOptionsT(axis=3))

    return composite(b, "odml.rope", {"min_timescale": minimum, "max_timescale": maximum,
                                      "proportion": proportion}, [x, pos], calculate)


def qkv_graph(kind=TYPE.FLOAT32, refusal=None, kv=2, *, builder=None, value_norm=True, head_major=False,
              heads=4, width=8, epsilon=.001, minimum=1.0, maximum=10000.0, proportion=1.0):
    b = builder or Builder()
    suffix = str(len(b.graph.inputs)) if len(b.graph.inputs) else ""
    x = b.tensor("x" + suffix, (1, 3, 8))
    pos = b.tensor("pos" + suffix, (1, 3))
    b.graph.inputs.extend([x, pos])
    outputs = []
    for i, count in enumerate((heads, kv, kv)):
        projected = fc(b, x, count * width, kind, i)
        y = view(b, projected, (1, 3, count, width))
        if i < 2 or value_norm:
            gamma = np.ones(width, np.float32) if i == 2 and refusal != "v scale" else np.linspace(.6, 1.4, width)
            y = rms(b, y, const(b, gamma, TYPE.FLOAT32), .002 if i == 1 and refusal == "epsilon" else epsilon)
        y = (view(b, y, (1, 1, 3, width)) if i == 1 and kv == 1 else
             transpose(b, y, (0, 2, 1, 3) if i < 2 or head_major else (0, 2, 3, 1)))
        if i < 2:
            y = rope(b, y, pos, .5 if refusal == "proportion" else proportion, minimum, maximum)
        outputs.append(y)
    b.graph.outputs.extend(outputs)
    return b


def glu_graph(kind=TYPE.FLOAT32, activation="gelu", refusal=None):
    b = Builder()
    x = b.tensor("x", (1, 3, 8))
    b.graph.inputs = [x]
    separate = b.tensor("other", (1, 3, 8)) if refusal == "different inputs" else x
    if separate != x:
        b.graph.inputs.append(separate)
    first, up = fc(b, x, 12, kind, 12), fc(b, separate, 12, kind, 13)
    dims = (1, 3, 12)
    if refusal == "bias":
        b.graph.operators[0].inputs[2] = const(b, np.zeros(12), TYPE.FLOAT32)
    if refusal == "fused activation":
        b.graph.operators[0].builtinOptions.fusedActivationFunction = S.ActivationFunctionType.RELU
    if refusal == "weight shape":
        b.graph.tensors[b.graph.operators[0].inputs[1]].shape = [8, 12]
    if refusal == "weight quantization":
        b.graph.tensors[b.graph.operators[0].inputs[1]].quantization.zeroPoint[0] = 1
    if activation == "gelu":
        act = node(b, OP.GELU, [first], dims, S.GeluOptionsT(approximate=refusal != "exact gelu"))
    else:
        sig = node(b, OP.LOGISTIC, [first], dims)
        act = node(b, OP.MUL, [first, sig], dims, S.MulOptionsT())
    y = node(b, OP.MUL, [up, act], dims, S.MulOptionsT(), label="y")
    b.graph.outputs = [y, first] if refusal == "graph output" else [y]
    if refusal == "second user":
        b.graph.outputs.append(node(b, OP.ADD, [first, first], dims, S.AddOptionsT()))
    return b


def attention_graph(*, refusal=None, scaled=False, keys=5):
    b = Builder()
    q = b.tensor("q", (1, 4, 3, 8))
    k = b.tensor("k", (1, 2, keys, 8), TYPE.INT8 if refusal == "quantized key" else TYPE.FLOAT32)
    v = b.tensor("v", (1, 2, 8, keys))
    mask_dims = (1, 2, 6, keys) if refusal == "packed mask" else (1, 1, 3, keys)
    mask = b.tensor("mask", mask_dims, TYPE.BOOL if refusal == "boolean mask" else TYPE.FLOAT32)
    b.graph.inputs = [q, k, v, mask]
    if refusal == "cache update":
        k = composite(b, "odml.cache_update", {}, [k], lambda i: view(b, i, (1, 2, keys, 8)))
    if scaled:
        q = node(b, OP.MUL, [const(b, .25, TYPE.FLOAT32), q], (1, 4, 3, 8), S.MulOptionsT())
    q = view(b, q, (1, 2, 6, 8))
    first = node(b, OP.BATCH_MATMUL, [q, k], (1, 2, 6, keys),
                 S.BatchMatMulOptionsT(adjY=refusal != "adjoint"))
    if refusal != "packed mask":
        mask = node(b, OP.CONCATENATION, [mask, mask], (1, 1, 6, keys), S.ConcatenationOptionsT(axis=2))
    add = node(b, OP.ADD, [mask, first], (1, 2, 6, keys), S.AddOptionsT())
    soft = node(b, OP.SOFTMAX, [add], (1, 2, 6, keys),
                S.SoftmaxOptionsT(beta=.5 if refusal == "beta" else 1.))
    second = node(b, OP.BATCH_MATMUL, [soft, v], (1, 2, 6, 8), S.BatchMatMulOptionsT(adjY=True))
    y = transpose(b, view(b, second, (1, 4, 3, 8)), (0, 2, 1, 3))
    b.graph.outputs = [y, first] if refusal == "graph output" else [y]
    return b


def run(path, case):
    model = Model(path)
    return CpuRunner(model, next(iter(model.signatures.values())), reference=True).call(case)


def rewrite(tmp_path, b, part):
    src = b.save(tmp_path / "source.tflite")
    dst = tmp_path / "fused.tflite"
    row = fuse(src, dst, [part])["signatures"]["main"]
    return src, dst, row["parts"][part][:2]


def compare(src, dst, case):
    a, b = run(src, case), run(dst, case)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].tobytes() == b[key].tobytes()
    return b


@pytest.mark.parametrize("kind", [TYPE.FLOAT32, TYPE.INT8, TYPE.INT4])
@pytest.mark.parametrize("kv", [1, 2, 4])
@pytest.mark.parametrize("part", ["qkv", "qkv-vnorm"])
def test_qkv_weights_order_and_cpu(tmp_path, kind, kv, part):
    fixture = qkv_graph(kind, kv=kv)
    src, dst, counts = rewrite(tmp_path, fixture, part)
    assert counts == (1, 1)
    rng = np.random.default_rng(42)
    case = {"x": rng.integers(-8, 9, size=(1, 3, 8)).astype(np.float32) / 8,
            "pos": np.array([[0, 1, 2]], np.float32)}
    compare(src, dst, case)
    model = Model(dst).model
    graph = model.subgraphs[0]
    assert len(graph.operators) == (4 if part == "qkv" else 3)
    qkv = graph.operators[1]
    assert len(qkv.inputs) == 4 and len(qkv.outputs) == 3
    assert qkv.builtinOptions2.name == b"odml.qkv_norm_rope"
    expected = {
        "num_heads": 4, "num_kv_heads": kv, "head_dim": 8, "max_timescale": 10000.,
        "epsilon": float(np.float32(.001)),
    }
    if part == "qkv-vnorm":
        expected["has_v_norm"] = True
    assert flexbuffers.Loads(bytes(qkv.builtinOptions2.compositeAttributes)) == expected

    if part == "qkv":
        norm, trans = graph.operators[2:]
        assert norm.builtinOptions2.name == b"odml.rms_norm"
        assert norm.inputs[0] == qkv.outputs[-1] and trans.inputs[0] == norm.outputs[0]
        assert code(model.operatorCodes[trans.opcodeIndex]) == OP.TRANSPOSE
        assert tuple(model.buffers[graph.tensors[trans.inputs[1]].buffer].data.view("<i4")) == (0, 1, 3, 2)
        assert shape(graph.tensors[norm.inputs[0]]) == shape(graph.tensors[norm.outputs[0]]) == (1, kv, 3, 8)
        assert shape(graph.tensors[trans.outputs[0]]) == (1, kv, 8, 3)
        scale = model.buffers[graph.tensors[norm.inputs[1]].buffer]
        np.testing.assert_array_equal(scale.data.view("<f4"), np.ones(8, np.float32))
        assert flexbuffers.Loads(bytes(norm.builtinOptions2.compositeAttributes)) == {
            "epsilon": float(np.float32(.001)),
        }
        qkv_body = model.subgraphs[qkv.builtinOptions2.decompositionSubgraphIndex]
        norms = [op for op in qkv_body.operators if op.builtinOptions2 is not None
                 and op.builtinOptions2.name == b"odml.rms_norm"]
        assert len(norms) == 2
        body = model.subgraphs[norm.builtinOptions2.decompositionSubgraphIndex]
        assert shape(body.tensors[body.inputs[0]]) == shape(body.tensors[body.outputs[0]]) == (1, kv, 3, 8)
    # The decomposition and packed kernel must agree on contiguous Q, K, V.
    originals = [fixture.graph.tensors[op.inputs[1]] for op in fixture.graph.operators
                 if op.opcodeIndex == graph.operators[0].opcodeIndex]
    w = graph.tensors[graph.operators[0].inputs[1]]
    assert model.buffers[w.buffer].data.tobytes() == b"".join(
        fixture.model.buffers[t.buffer].data.tobytes() for t in originals)
    if kind != TYPE.FLOAT32:
        np.testing.assert_array_equal(w.quantization.scale, np.concatenate([t.quantization.scale for t in originals]))


def test_value_norm_body_shared_by_shape(tmp_path):
    fixture = qkv_graph(kv=2)
    qkv_graph(kv=2, builder=fixture)
    qkv_graph(kv=1, builder=fixture)
    _, dst, counts = rewrite(tmp_path, fixture, "qkv")
    assert counts == (3, 3)
    bodies = [op.builtinOptions2.decompositionSubgraphIndex for op in Model(dst).model.subgraphs[0].operators
              if op.builtinOptions2 is not None and op.builtinOptions2.name == b"odml.rms_norm"]
    assert len(bodies) == 3
    assert bodies[0] == bodies[1] != bodies[2]


@pytest.mark.parametrize("part", ["qkv", "qkv-vnorm"])
def test_qkv_omits_defaults_and_does_not_add_norm_to_raw_value(tmp_path, capsys, part):
    fixture = qkv_graph(kv=8, heads=16, width=128, epsilon=1e-6, maximum=1e6, value_norm=False)
    src, dst = fixture.save(tmp_path / "source.tflite"), tmp_path / "fused.tflite"
    assert main(["fuse", str(src), str(dst), "--parts", part]) == 0
    assert "0.19.0" in capsys.readouterr().out
    _, qkv, transpose = Model(dst).model.subgraphs[0].operators
    assert qkv.builtinOptions2.name == b"odml.qkv_norm_rope"
    assert flexbuffers.Loads(bytes(qkv.builtinOptions2.compositeAttributes)) == {}
    assert transpose.inputs[0] == qkv.outputs[-1]


def test_qkv_head_major_value_keeps_output(tmp_path):
    fixture = qkv_graph(head_major=True, minimum=2., maximum=40000.)
    src, dst, counts = rewrite(tmp_path, fixture, "qkv")
    assert counts == (1, 1)
    compare(src, dst, {"x": np.arange(24, dtype=np.float32).reshape(1, 3, 8) / 8,
                       "pos": np.array([[0, 1, 2]], np.float32)})
    graph = Model(dst).model.subgraphs[0]
    _, qkv, norm = graph.operators
    assert norm.outputs[0] == graph.outputs[-1]
    attrs = flexbuffers.Loads(bytes(qkv.builtinOptions2.compositeAttributes))
    assert {k: attrs[k] for k in ("min_timescale", "max_timescale")} == {
        "min_timescale": 2., "max_timescale": 40000.}


def test_partial_rope_requires_new_gpu_runtime(tmp_path, capsys):
    fixture = qkv_graph(width=16, proportion=.5, value_norm=False)
    src, dst, counts = rewrite(tmp_path, fixture, "qkv")
    assert counts == (0, 1)
    dst = tmp_path / "partial.tflite"
    assert main(["fuse", str(src), str(dst), "--parts", "qkv-vnorm"]) == 0
    printed = capsys.readouterr().out
    assert "qkv-vnorm matched 1 of 1" in printed
    assert printed.count("LiteRT-LM 0.19.0 or later on the GPU") == 1
    compare(src, dst, {"x": np.arange(24, dtype=np.float32).reshape(1, 3, 8) / 8,
                       "pos": np.array([[0, 1, 2]], np.float32)})
    _, qkv, _ = Model(dst).model.subgraphs[0].operators
    attrs = flexbuffers.Loads(bytes(qkv.builtinOptions2.compositeAttributes))
    assert attrs["proportion"] == .5 and "has_v_norm" not in attrs


@pytest.mark.parametrize("kind", [TYPE.FLOAT32, TYPE.INT8, TYPE.INT4])
@pytest.mark.parametrize("activation", ["gelu", "silu"])
def test_glu_weights_and_cpu(tmp_path, kind, activation):
    src, dst, counts = rewrite(tmp_path, glu_graph(kind, activation), "glu")
    assert counts == (1, 1)
    compare(src, dst, {"x": np.arange(24, dtype=np.float32).reshape(1, 3, 8) / 8})
    graph = Model(dst).model.subgraphs[0]
    assert len(graph.operators) == 2
    attrs = {"gate_size": 12}
    if activation == "gelu":
        attrs["activation"] = "gelu_tanh"
    assert flexbuffers.Loads(bytes(graph.operators[-1].builtinOptions2.compositeAttributes)) == attrs


@pytest.mark.parametrize(("fixture", "parts", "warn"), [
    (qkv_graph, None, True),
    (qkv_graph, "qkv-vnorm", True),
    (glu_graph, None, False),
    (glu_graph, "glu", True),
    (lambda: glu_graph(activation="silu"), "glu", False),
    (lambda: glu_graph(refusal="exact gelu"), "glu", False),
])
def test_fuse_cli_default_and_gpu_warning(tmp_path, capsys, fixture, parts, warn):
    src = fixture().save(tmp_path / "source.tflite")
    dst = tmp_path / "fused.tflite"
    assert main(["fuse", str(src), str(dst), *(["--parts", parts] if parts else [])]) == 0
    output = capsys.readouterr().out
    warnings = [line for line in output.splitlines() if "0.19.0" in line]
    assert warnings == ([
        "This file needs LiteRT-LM 0.19.0 or later on the GPU. Older versions can give wrong answers without an error."
    ] if warn else [])
    if parts is None:
        assert "qkv matched " in output and "attention matched " in output and "glu matched " not in output


@pytest.mark.parametrize("part", ["attention", "attention-flash"])
def test_attention_mask_and_group_order(tmp_path, part):
    src, dst, counts = rewrite(tmp_path, attention_graph(scaled=part.endswith("flash")), part)
    assert counts == (1, 1)
    q = np.zeros((1, 4, 3, 8), np.float32)
    k = np.zeros((1, 2, 5, 8), np.float32)
    v = np.arange(80, dtype=np.float32).reshape(1, 2, 8, 5)
    mask = np.full((1, 1, 3, 5), -1e5, np.float32)
    keys = [0, 3, 1]
    mask[0, 0, range(3), keys] = 0
    answer = next(iter(compare(src, dst, {"q": q, "k": k, "v": v, "mask": mask}).values()))
    expected = v[0].transpose(2, 0, 1)[keys].repeat(2, axis=1)[None]
    np.testing.assert_array_equal(answer, expected)
    graph = Model(dst).model.subgraphs[0]
    op = next(op for op in graph.operators if op.builtinOptions2 is not None)
    assert tuple(graph.tensors[op.inputs[3]].shape) == (1, 1, 3, 5)
    assert flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes)) == (
        {"scale": .25} if part.endswith("flash") else {})


@pytest.mark.parametrize("reason", ["bias", "fused activation", "different inputs", "weight shape",
                                    "weight quantization", "exact gelu", "graph output", "second user"])
def test_glu_refuses(tmp_path, reason):
    _, _, counts = rewrite(tmp_path, glu_graph(TYPE.INT8, refusal=reason), "glu")
    assert counts == (0, 1)


@pytest.mark.parametrize("reason, part", [("epsilon", "qkv"), ("v scale", "qkv-vnorm"), ("proportion", "qkv")])
def test_qkv_refuses(tmp_path, reason, part):
    _, _, counts = rewrite(tmp_path, qkv_graph(refusal=reason), part)
    assert counts == (0, 1)


@pytest.mark.parametrize("reason", ["adjoint", "beta", "packed mask", "quantized key", "boolean mask",
                                    "graph output", "cache update"])
def test_attention_refuses(tmp_path, reason):
    _, _, counts = rewrite(tmp_path, attention_graph(refusal=reason), "attention")
    assert counts == (0, 1)


def test_shared_weights_and_signature_selection(tmp_path):
    original = glu_graph(TYPE.INT4).save(tmp_path / "one.tflite")
    source = tmp_path / "both.tflite"
    join(source, [f"{key}={original}" for key in ("first", "second")])
    selected, both = (tmp_path / f"{i}.tflite" for i in ("selected", "both-fused"))
    result = fuse(source, selected, ["glu"], ["second"])
    assert list(result["signatures"]) == ["second"]
    assert [len(g.operators) for g in Model(selected).model.subgraphs[:2]] == [4, 2]
    fuse(source, both, ["glu"])
    model = Model(both).model
    ids = [g.tensors[g.operators[0].inputs[1]].buffer for g in model.subgraphs[:2]]
    assert ids[0] == ids[1]
    assert sum(len(b.data) for b in model.buffers if b.data is not None) == 2 * 12 * 4 + 12
    with pytest.raises(Error, match="one attention form"):
        fuse(source, tmp_path / "invalid.tflite", ["attention", "attention-flash"])
    with pytest.raises(Error, match="one QKV form"):
        fuse(source, tmp_path / "invalid.tflite", ["qkv", "qkv-vnorm"])


def test_unaligned_int4_weight_rows(tmp_path):
    b = glu_graph(TYPE.INT4)
    b.graph.tensors[b.graph.inputs[0]].shape = [1, 3, 7]
    for op in b.graph.operators[:2]:
        b.graph.tensors[op.inputs[1]].shape = [12, 7]
    _, _, counts = rewrite(tmp_path, b, "glu")
    assert counts == (0, 1)


def vision_attention(*, rank3=False, scale=None, width=8, refusal=None):
    b = Builder()
    length = width if refusal == "order" else 5
    inputs = (1, length, 2, width)
    q, k, v = [b.tensor(name, inputs) for name in ("q", "k", "v")]
    b.graph.inputs = [q, k, v]
    if scale is not None:
        q = node(b, OP.MUL, [q, const(b, scale, TYPE.FLOAT32)], inputs, S.MulOptionsT())
    q, k, v = [transpose(b, i, (0, 2, 1, 3)) for i in (q, k, v)]
    k = transpose(b, k, (0, 1, 3, 2))
    if rank3:
        q, k, v = [view(b, i, tuple(b.graph.tensors[i].shape[1:])) for i in (q, k, v)]
    scores = (1, 2, length, length)
    logits = node(b, OP.BATCH_MATMUL, [q, k], scores[rank3:], S.BatchMatMulOptionsT())
    if rank3:
        logits = view(b, logits, scores)
    prob = node(b, OP.SOFTMAX, [logits], scores,
                S.SoftmaxOptionsT(beta=0.25 if refusal == "beta" else 1.))
    if rank3:
        prob = view(b, prob, scores[1:])
    dims = (1, 2, length, width)
    y = node(b, OP.BATCH_MATMUL, [v, prob] if refusal == "order" else [prob, v],
             dims[rank3:], S.BatchMatMulOptionsT())
    if rank3:
        y = view(b, y, dims)
    b.graph.outputs = [transpose(b, y, (0, 2, 1, 3))]
    return b


@pytest.mark.parametrize("rank3", [False, True])
@pytest.mark.parametrize("scale", [None, .1875])
def test_unmasked_flash_inputs_and_cpu(tmp_path, rank3, scale):
    src, dst, counts = rewrite(tmp_path, vision_attention(rank3=rank3, scale=scale), "attention-flash")
    assert counts == (1, 1)
    model = Model(dst).model
    graph = model.subgraphs[0]
    fused, = graph.operators
    assert fused.builtinOptions2.name == b"odml.scaled_dot_product_attention"
    assert list(fused.inputs) == list(graph.inputs)
    assert [graph.tensors[i].name for i in fused.inputs] == [b"q", b"k", b"v"]
    attrs = flexbuffers.Loads(bytes(fused.builtinOptions2.compositeAttributes))
    assert attrs == {"scale": 1. if scale is None else scale}
    rng = np.random.default_rng(42)
    values = {label: rng.normal(size=(1, 5, 2, 8)).astype(np.float32) for label in ("q", "k", "v")}
    compare(src, dst, values)
    q, k, v = [values[label].transpose(0, 2, 1, 3) for label in ("q", "k", "v")]
    scores = (q * attrs["scale"]) @ k.swapaxes(-1, -2)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = ((p / p.sum(axis=-1, keepdims=True)) @ v).transpose(0, 2, 1, 3)
    np.testing.assert_allclose(next(iter(run(dst, values).values())), expected, atol=1e-6)


@pytest.mark.parametrize("kwargs", [
    {"width": 132}, {"width": 6}, {"refusal": "order"},
    {"refusal": "beta"}, {"scale": np.inf}, {"scale": [-1, 1] * 4},
])
def test_unmasked_flash_refusals(tmp_path, kwargs):
    _, _, (matched, _) = rewrite(tmp_path, vision_attention(**kwargs), "attention-flash")
    assert not matched


@pytest.mark.parametrize("computed", [False, True])
@pytest.mark.parametrize("floor", [-3e4, -45852.8])
def test_flash_mask_range(tmp_path, capsys, computed, floor):
    b = attention_graph()
    mask = b.graph.inputs.pop()
    if computed:
        flag = b.tensor("padding", (1, 1, 3, 5), TYPE.BOOL)
        b.graph.inputs.append(flag)
        number = node(b, OP.CAST, [flag], (1, 1, 3, 5),
                      S.CastOptionsT(inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32))
        penalty = node(b, OP.MUL, [number, const(b, floor / 2, TYPE.FLOAT32)],
                       (1, 1, 3, 5), S.MulOptionsT())
        b.op(OP.MUL, [penalty, const(b, 2., TYPE.FLOAT32)], mask, S.MulOptionsT())
        b.graph.operators = b.graph.operators[-3:] + b.graph.operators[:-3]
    else:
        data = np.zeros((1, 1, 3, 5), "<f4")
        data[:, :, :, 3:] = floor
        b.graph.tensors[mask].buffer = b.graph.tensors[const(b, data, TYPE.FLOAT32)].buffer
    src = b.save(tmp_path / "source.tflite")
    assert main(["fuse", str(src), str(tmp_path / "fused.tflite"), "--parts", "attention-flash"]) == 0
    printed = capsys.readouterr().out
    assert ("matched 1 of 1" in printed) == (floor == -3e4)
    if floor < -3e4:
        assert "-3.0e4 after mask scaling" in printed and "FP16 overflow" in printed


def layernorm_graph(*, folded=False, affine=False, wrong_axis=False, outside=False, shared=False, rank=3):
    b = Builder()
    dims = (*([1] * (rank - 2)), 5, 8)
    x = b.tensor("x", dims)
    b.graph.inputs = [x]
    reduce = -2 if wrong_axis else -1
    axes = [0, reduce] if folded else [reduce]
    index = const(b, axes)
    reduced = tuple(d for i, d in enumerate(dims) if i not in (0, rank + reduce)) if folded else (
        (*dims[:-2], 1, dims[-1]) if wrong_axis else (*dims[:-1], 1))
    row = (*dims[:-1], 1)
    mean = lambda i: node(b, OP.MEAN, [i, index], reduced, S.ReducerOptionsT(keepDims=not folded))
    avg = mean(x)
    if folded:
        square = node(b, OP.SQUARED_DIFFERENCE, [x, view(b, avg, row)], dims)
    else:
        centered = node(b, OP.SUB, [x, avg], dims, S.SubOptionsT())
        square = node(b, OP.SQUARE, [centered], dims)
    var = mean(square)
    for epsilon in ((.001, .01) if shared else (.001,)):
        eps = const(b, epsilon, TYPE.FLOAT32)
        adjusted = var if outside else node(b, OP.ADD, [var, eps], reduced, S.AddOptionsT())
        inv = node(b, OP.RSQRT, [adjusted], reduced)
        if outside:
            inv = node(b, OP.ADD, [inv, eps], reduced, S.AddOptionsT())
        if folded:
            off = node(b, OP.MUL, [avg, inv], reduced, S.MulOptionsT())
            off = node(b, OP.SUB, [const(b, 0., TYPE.FLOAT32), off], reduced, S.SubOptionsT())
            y = node(b, OP.MUL, [x, view(b, inv, row)], dims, S.MulOptionsT())
            y = node(b, OP.ADD, [y, view(b, off, row)], dims, S.AddOptionsT())
        else:
            y = node(b, OP.MUL, [centered, inv], dims, S.MulOptionsT())
        if affine:
            gamma = np.linspace(.25, 2, 8, dtype=np.float32).reshape(1, 1, 8)
            beta = np.linspace(-1, 1, 8, dtype=np.float32)
            y = node(b, OP.MUL, [y, const(b, gamma, TYPE.FLOAT32)], dims, S.MulOptionsT())
            y = node(b, OP.ADD, [const(b, beta, TYPE.FLOAT32), y], dims, S.AddOptionsT())
        b.graph.outputs.append(y)
    return b


@pytest.mark.parametrize(("folded", "affine", "shared"), [(False, False, False), (False, True, False),
                                                          (True, True, False), (True, True, True)])
def test_layernorm_params_and_cpu(tmp_path, folded, affine, shared):
    src, dst, counts = rewrite(tmp_path, layernorm_graph(folded=folded, affine=affine, shared=shared), "layernorm")
    assert counts == ((2, 2) if shared else (1, 1))
    model = Model(dst).model
    graph = model.subgraphs[0]
    assert len(graph.operators) == (2 if shared else 1)
    for op, eps in zip(graph.operators, (.001, .01)):
        assert op.builtinOptions2.name == b"odml.group_norm"
        assert flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes)) == {
            "sub_type": 1, "epsilon": float(np.float32(eps)),
        }
        x, scale, bias = op.inputs
        assert x == graph.inputs[0]
        for param, expected in ((scale, np.linspace(.25, 2, 8) if affine else np.ones(8)),
                                (bias, np.linspace(-1, 1, 8) if affine else np.zeros(8))):
            assert shape(graph.tensors[param]) == (8,)
            np.testing.assert_allclose(model.buffers[graph.tensors[param].buffer].data.view("<f4"), expected)
    compare(src, dst, {"x": np.random.default_rng(4).normal(size=(1, 5, 8)).astype(np.float32)})


@pytest.mark.parametrize("kwargs", [{"wrong_axis": True}, {"outside": True}, {"rank": 5}])
def test_layernorm_refusals(tmp_path, kwargs):
    _, _, counts = rewrite(tmp_path, layernorm_graph(**kwargs), "layernorm")
    assert counts == (0, 1)


def test_fuse_after_cut_removes_unreachable_weights(tmp_path):
    from faster_tflite.cut import cut
    from faster_tflite.model import write_verified

    original = glu_graph(TYPE.INT4).save(tmp_path / "one.tflite")
    source = tmp_path / "both.tflite"
    join(source, [f"{key}={original}" for key in ("first", "main")])
    model = Model(source).model
    model.signatureDefs = model.signatureDefs[1:]
    hand = tmp_path / "hand.tflite"
    write_verified(hand, model)
    short, fused = tmp_path / "short.tflite", tmp_path / "fused.tflite"
    cut(hand, short, 3, 2)
    unpruned = Model(short).model
    old_weights = [unpruned.subgraphs[0].tensors[op.inputs[1]].buffer for op in unpruned.subgraphs[0].operators[:2]]
    fuse(short, fused, "glu")
    result = Model(fused).model
    assert len(result.subgraphs) == 2  # Entry and fused GLU decomposition.
    assert result.signatureDefs[0].subgraphIndex == 0
    assert all(result.buffers[i].data is None for i in old_weights)
    compare(short, fused, {"x": np.arange(16, dtype=np.float32).reshape(1, 2, 8) / 8})


def test_fuse_unnamed_model_uses_look_names_for_cases(tmp_path, capsys):
    fixture = glu_graph()
    x, y = fixture.graph.inputs[0], fixture.graph.outputs[0]
    fixture.graph.tensors[x].name = fixture.graph.tensors[y].name = b""
    src = fixture.save(tmp_path / "source.tflite", named=False)
    dst, case = tmp_path / "fused.tflite", tmp_path / "case.npz"
    values = {f"#{x}": np.arange(24, dtype=np.float32).reshape(1, 3, 8) / 8}
    np.savez(case, **values)

    assert main(["look", str(src)]) == 0
    assert "Try fuse --parts glu" in capsys.readouterr().out
    assert main(["fuse", str(src), str(dst), "--parts", "glu", "--inputs", str(case)]) == 0
    assert "The CPU answers agree on the supplied cases." in capsys.readouterr().out
    assert list(compare(src, dst, values)) == [f"#{y}"]


def test_fuse_discards_staged_output_when_answers_disagree(tmp_path, capsys, monkeypatch):
    from faster_tflite import accept as fusion

    src = glu_graph().save(tmp_path / "source.tflite")
    dst = tmp_path / "fused.tflite"
    monkeypatch.setattr(fusion, "output_metrics", lambda *_: (30, 1, 0, 0, None))

    assert main(["fuse", str(src), str(dst), "--parts", "glu"]) == 2
    assert "Keep the source because fuse changed output 'y' of signature main" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [src]


def masked_scores(b, q, k, v, mask, dims):
    scores = node(b, OP.BATCH_MATMUL, [q, k], dims, S.BatchMatMulOptionsT(adjY=True))
    add = node(b, OP.ADD, [scores, mask], dims, S.AddOptionsT())
    prob = node(b, OP.SOFTMAX, [add], dims, S.SoftmaxOptionsT(beta=1.))
    b.graph.outputs = [node(b, OP.BATCH_MATMUL, [prob, v], b.graph.tensors[q].shape,
                            S.BatchMatMulOptionsT(adjY=True))]


@pytest.mark.parametrize("part", ["attention", "attention-flash"])
def test_attention_head_mask_is_not_a_query_mask(tmp_path, part, capsys):
    b = Builder()
    case = dict(q=np.zeros((1, 2, 2, 8), "f"), k=np.zeros((1, 2, 3, 8), "f"),
                v=np.tile(np.arange(3, dtype="f"), (1, 2, 8, 1)), mask=np.zeros((1, 2, 1, 3), "f"))
    b.graph.inputs = [b.tensor(label, data.shape) for label, data in case.items()]
    masked_scores(b, *b.graph.inputs, (1, 2, 2, 3))
    src, dst = b.save(tmp_path / "in"), tmp_path / "out"
    np.savez(tmp_path / "uniform.npz", **case)
    assert main(["fuse", str(src), str(dst), "--parts", part, "--inputs", str(tmp_path)]) == 0
    case["mask"][:] = [[[[0, -100, -100]], [[-100, -100, 0]]]]
    compare(src, dst, case)
    printed = capsys.readouterr().out
    assert "matched 0 of 1" in printed and "CPU answers agree" in printed and "No groups fused" in printed


def test_flash_shared_scaled_query_and_key(tmp_path):
    b = Builder()
    x, v, m = b.graph.inputs = [b.tensor("x", (1, 2, 3, 8)), b.tensor("v", (1, 2, 8, 3)),
                                b.tensor("mask", (1, 1, 3, 3))]
    q = node(b, OP.MUL, [x, const(b, .25, TYPE.FLOAT32)], (1, 2, 3, 8), S.MulOptionsT())
    masked_scores(b, q, q, v, m, (1, 2, 3, 3))
    src, dst, counts = rewrite(tmp_path, b, "attention-flash")
    assert counts == (1, 1)
    op = next(o for o in Model(dst).model.subgraphs[0].operators if o.builtinOptions2)
    assert flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes)) == {"scale": 1.}
    compare(src, dst, dict(x=np.arange(48, dtype="f").reshape(1, 2, 3, 8) / 10,
                           v=np.tile(np.arange(3, dtype="f"), (1, 2, 8, 1)),
                           mask=np.full((1, 1, 3, 3), -1000, "f")))


def test_flash_unknown_mask_range_is_an_estimate(tmp_path, capsys):
    b = attention_graph()
    mask = b.graph.inputs.pop()
    fraction = b.tensor("fraction", (1, 1, 3, 5))
    b.graph.inputs.append(fraction)
    b.op(OP.MUL, [fraction, const(b, -60000., TYPE.FLOAT32)], mask, S.MulOptionsT())
    b.graph.operators.insert(0, b.graph.operators.pop())
    src = b.save(tmp_path / "in")
    assert main(["fuse", str(src), str(tmp_path / "out"), "--parts", "attention-flash"]) == 0
    assert "may fall below" in capsys.readouterr().out

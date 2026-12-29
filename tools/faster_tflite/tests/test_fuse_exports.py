import numpy as np
import pytest
from flatbuffers import flexbuffers

from faster_tflite.cli import main
from faster_tflite.fuse import fuse
from faster_tflite.model import OP, TYPE, Model, code, operation, schema as S, shape
from faster_tflite.runtime import load_cases
from test_fuse import (attention_graph, compare, const, fc, glu_graph, layernorm_graph,
                       masked_scores, node, qkv_graph, rewrite, vision_attention)
from test_fuse_attention import lora
from test_tool import Builder


def test_flash_expanded_select_mask(tmp_path):
    b = Builder()
    q = b.tensor("q", (1, 2, 3, 8))
    k = b.tensor("k", (1, 2, 5, 8))
    v = b.tensor("v", (1, 2, 8, 5))
    flag = b.tensor("valid", (1, 3, 5), TYPE.BOOL)
    b.graph.inputs = [q, k, v, flag]
    mask = node(b, OP.SELECT_V2, [flag, const(b, 0., TYPE.FLOAT32), const(b, -60000., TYPE.FLOAT32)],
                (1, 3, 5))
    mask = node(b, OP.EXPAND_DIMS, [mask, const(b, 1)], (1, 1, 3, 5))
    masked_scores(b, q, k, v, mask, (1, 2, 3, 5))
    assert rewrite(tmp_path, b, "attention-flash")[2] == (0, 1)


@pytest.mark.parametrize("floor, expected", [(-30000., 1), (-60000., 0), (60000., 0)])
def test_flash_supplied_mask_range(tmp_path, floor, expected):
    b = attention_graph()
    src = b.save(tmp_path / "source")
    values = {"main/" + b.graph.tensors[i].name.decode(): np.zeros(shape(b.graph.tensors[i]), "f")
              for i in b.graph.inputs}
    np.savez(tmp_path / "a.npz", **values)
    values["main/mask"][:, :, 1] = floor
    np.savez(tmp_path / "b.npz", **values)
    result = fuse(src, tmp_path / "dst", "attention-flash", cases=load_cases([tmp_path]))
    assert result["signatures"]["main"]["parts"]["attention-flash"][:2] == (expected, 1)


def test_flash_safe_case_does_not_hide_unsafe_penalty(tmp_path):
    b = attention_graph()
    mask = b.graph.inputs.pop()
    fraction = b.tensor("fraction", (1, 1, 3, 5))
    b.graph.inputs.append(fraction)
    b.op(OP.MUL, [fraction, const(b, -60000., TYPE.FLOAT32)], mask, S.MulOptionsT())
    b.graph.operators.insert(0, b.graph.operators.pop())
    values = attention_values(b)
    values["fraction"].fill(0)
    np.savez(tmp_path / "valid.npz", **values)
    result = fuse(b.save(tmp_path / "src"), tmp_path / "dst", "attention-flash", cases=load_cases([tmp_path]))
    assert result["signatures"]["main"]["parts"]["attention-flash"][:2] == (0, 1)


@pytest.mark.parametrize("named, zeros", [(True, False), (False, True), (True, True)])
def test_layernorm_before_blockwise_int4(tmp_path, named, zeros):
    b = layernorm_graph()
    x, = b.graph.outputs
    for t in b.graph.tensors:
        if shape(t) == (1, 5, 8):
            t.shape = [1, 5, 64]
    w = b.tensor("w", (8, 64), TYPE.INT4, np.arange(256).astype(np.int8))
    scales = b.tensor("scales", (8, 2), TYPE.FLOAT16, np.full((8, 2), .125, np.float16))
    zero = b.tensor("zeros", (8, 2), TYPE.INT8, np.zeros((8, 2), np.int8)) if zeros else -1
    b.graph.tensors[w].quantization = S.QuantizationParametersT(
        quantizedDimension=1, detailsType=S.QuantizationDetails.BlockwiseQuantization,
        details=S.BlockwiseQuantizationT(scales=scales, zeroPoints=zero, blockSize=32))
    b.graph.outputs = [node(b, OP.FULLY_CONNECTED, [x, w, -1], (1, 5, 8),
                            S.FullyConnectedOptionsT(keepNumDims=True))]
    src, dst = b.save(tmp_path / "src", named=named), tmp_path / "dst"
    assert fuse(src, dst, "layernorm")["checked"]
    graph = Model(dst).model.subgraphs[0]
    block = graph.tensors[graph.operators[-1].inputs[1]].quantization.details
    assert graph.tensors[block.scales].name == b"scales"
    if zeros:
        assert graph.tensors[block.zeroPoints].name == b"zeros"
    else:
        assert block.zeroPoints == -1
    compare(src, dst, {"x": np.arange(320, dtype="f").reshape(1, 5, 64)})


def test_lora_stacked_adapters(tmp_path):
    b = lora(True)
    x, = b.graph.inputs
    first, = b.graph.outputs
    b.graph.operators[-1].inputs.reverse()
    low = fc(b, x, 3, TYPE.FLOAT32, 1)
    gated = node(b, OP.MUL, [low, const(b, .5, TYPE.FLOAT32)], (1, 5, 3), S.MulOptionsT())
    b.graph.outputs = [b.add(first, fc(b, gated, 6, TYPE.FLOAT32, 2))]
    src, dst = b.save(tmp_path / "src"), tmp_path / "dst"
    result = fuse(src, dst, merge_lora=True)
    assert result["signatures"]["main"]["parts"]["lora"][:2] == (2, 2)
    assert len(Model(dst).model.subgraphs[0].operators) == 1


def test_unfused_case_comparison(tmp_path, capsys):
    src = vision_attention(rank3=True).save(tmp_path / "src")
    case = tmp_path / "case.npz"
    np.savez(case, **{k: np.ones((1, 5, 2, 8), "f") for k in ("q", "k", "v")})
    assert main(["fuse", str(src), str(tmp_path / "dst"), "--inputs", str(case)]) == 0
    log = capsys.readouterr().out
    assert "No groups fused" in log and "The CPU answers agree on the supplied cases." in log
    assert "No CPU answers were compared" not in log


def store_half(b):
    decodes = []
    for i, t in enumerate(list(b.graph.tensors)):
        if t.type == TYPE.FLOAT32 and t.buffer:
            data = b.model.buffers[t.buffer].data.view("<f4").astype("<f2")
            b.model.buffers[t.buffer].data = None
            raw = b.tensor("stored", shape(t), TYPE.FLOAT16, data)
            t.buffer = 0
            decodes.append(operation(b.model, OP.DEQUANTIZE, [raw], [i], version=3))
    b.graph.operators[:0] = decodes
    return b


@pytest.mark.parametrize("part", ["glu", "qkv", "qkv-vnorm"])
def test_half_projections(tmp_path, part):
    b = store_half(glu_graph() if part == "glu" else qkv_graph())
    src, dst, counts = rewrite(tmp_path, b, part)
    assert counts == (1, 1)
    model = Model(dst).model
    graph = model.subgraphs[0]
    dense, = [op for op in graph.operators if code(model.operatorCodes[op.opcodeIndex]) == OP.FULLY_CONNECTED]
    decode, = [op for op in graph.operators if dense.inputs[1] in op.outputs]
    assert code(model.operatorCodes[decode.opcodeIndex]) == OP.DEQUANTIZE
    w = graph.tensors[decode.inputs[0]]
    assert w.type == TYPE.FLOAT16 and shape(w) == (24 if part == "glu" else 64, 8)
    assert sum(t.type == TYPE.FLOAT16 and len(shape(t)) == 2 for t in graph.tensors) == 1
    inputs = {"x": np.arange(24, dtype="f").reshape(1, 3, 8) / 8}
    if part != "glu":
        inputs["pos"] = np.arange(3, dtype="f")[None]
    compare(src, dst, inputs)


@pytest.mark.parametrize("dense", [True, False])
def test_half_lora(tmp_path, dense):
    src = store_half(lora(dense)).save(tmp_path / "src")
    dst = tmp_path / "dst"
    result = fuse(src, dst, merge_lora=True)
    assert result["signatures"]["main"]["parts"]["lora"][:2] == (1, 1)
    graph = Model(dst).model.subgraphs[0]
    assert sum(t.type == TYPE.FLOAT16 for t in graph.tensors) == 1  # Bias only.


def test_half_layernorm(tmp_path):
    b = store_half(layernorm_graph(folded=True, affine=True))
    src, dst, counts = rewrite(tmp_path, b, "layernorm")
    assert counts == (1, 1)
    op, = [op for op in Model(dst).model.subgraphs[0].operators if op.builtinOptions2]
    attrs = flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes))
    assert attrs["epsilon"] == float(np.float16(.001))
    compare(src, dst, {"x": np.arange(40, dtype="f").reshape(1, 5, 8) / 8})


def test_half_softplus(tmp_path):
    from faster_tflite.stable import stabilize
    from test_fuse import run

    b = Builder()
    x = b.tensor("x", (3,))
    b.graph.inputs = [x]
    exp = node(b, OP.EXP, [x], (3,))
    add = node(b, OP.ADD, [exp, const(b, 1., TYPE.FLOAT32)], (3,), S.AddOptionsT())
    b.graph.outputs = [node(b, OP.LOG, [add], (3,), label="y")]
    store_half(b)
    assert stabilize(b.model, [0]) == 1
    values = np.array([-100., 0., 100.], "f")
    result = run(b.save(tmp_path / "stable"), {"x": values})
    np.testing.assert_allclose(result["y"], np.logaddexp(values, 0.), atol=1e-6)


def attention_values(b):
    rng = np.random.default_rng(42)
    return {b.graph.tensors[i].name.decode(): rng.normal(size=shape(b.graph.tensors[i])).astype("f")
            for i in b.graph.inputs}


@pytest.mark.parametrize("factor_first", [True, False])
def test_flash_score_scale(tmp_path, factor_first):
    b = attention_graph(scaled=True)
    ops = b.graph.operators
    add = next(op for op in ops if code(b.model.operatorCodes[op.opcodeIndex]) == OP.ADD)
    logits = add.inputs[1]
    inputs = [logits, const(b, .3, TYPE.FLOAT32)]
    add.inputs[1] = node(b, OP.MUL, inputs[::-1] if factor_first else inputs,
                         shape(b.graph.tensors[logits]), S.MulOptionsT())
    ops.insert(ops.index(add), ops.pop())
    src, dst, counts = rewrite(tmp_path, store_half(b), "attention-flash")
    assert counts == (1, 1)
    model = Model(dst).model
    op, = [op for op in model.subgraphs[0].operators if op.builtinOptions2]
    attrs = flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes))
    assert attrs["scale"] == .25 * float(np.float16(.3))
    body = model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex]
    kinds = [code(model.operatorCodes[op.opcodeIndex]) for op in body.operators]
    assert kinds[kinds.index(OP.BATCH_MATMUL) + 1] == OP.MUL
    compare(src, dst, attention_values(b))


@pytest.mark.parametrize("part", ["attention", "attention-flash"])
def test_masked_untransposed_value(tmp_path, part):
    b = attention_graph()
    b.graph.tensors[b.graph.inputs[2]].shape = [1, 2, 5, 8]
    product = [op for op in b.graph.operators if code(b.model.operatorCodes[op.opcodeIndex]) == OP.BATCH_MATMUL]
    product[-1].builtinOptions.adjY = False
    src, dst, counts = rewrite(tmp_path, b, part)
    assert counts == (1, 1)
    graph = Model(dst).model.subgraphs[0]
    op, = [op for op in graph.operators if op.builtinOptions2]
    expected = (1, 5, 2, 8) if part == "attention-flash" else (1, 2, 8, 5)
    assert shape(graph.tensors[op.inputs[2]]) == expected
    compare(src, dst, attention_values(b))


@pytest.mark.parametrize("part", ["attention", "attention-flash"])
def test_masked_key_that_is_already_transposed(tmp_path, part):
    b = attention_graph()  # as litert-torch writes q @ k.transpose(-1, -2)
    b.graph.tensors[b.graph.inputs[1]].shape = [1, 2, 8, 5]
    product = next(op for op in b.graph.operators if code(b.model.operatorCodes[op.opcodeIndex]) == OP.BATCH_MATMUL)
    product.builtinOptions.adjY = False
    src, dst, counts = rewrite(tmp_path, b, part)
    assert counts == (1, 1)
    graph = Model(dst).model.subgraphs[0]
    op, = [op for op in graph.operators if op.builtinOptions2]
    assert shape(graph.tensors[op.inputs[1]]) == ((1, 5, 2, 8) if part == "attention-flash" else (1, 2, 5, 8))
    compare(src, dst, attention_values(b))

def test_glu_independent_int8_scales(tmp_path):
    b = glu_graph(TYPE.INT8)
    b.model.operatorCodes[b.graph.operators[0].opcodeIndex].version = 9
    for op, scale in zip(b.graph.operators[:2], (.125, .25)):
        q = b.graph.tensors[op.inputs[1]].quantization
        q.scale = np.array([scale], "f")
        q.zeroPoint = np.zeros(1, np.int64)
    src, dst, counts = rewrite(tmp_path, b, "glu")
    assert counts == (1, 1)
    model = Model(dst).model
    graph = model.subgraphs[0]
    assert model.operatorCodes[graph.operators[0].opcodeIndex].version == 12
    q = graph.tensors[graph.operators[0].inputs[1]].quantization
    np.testing.assert_array_equal(q.scale, np.repeat([.125, .25], 12))
    np.testing.assert_array_equal(q.zeroPoint, np.zeros(24))
    compare(src, dst, {"x": np.arange(24, dtype="f").reshape(1, 3, 8) / 8})


def test_qkv_separate_learned_v_scale(tmp_path):
    b = qkv_graph(refusal="v scale")
    src, dst, counts = rewrite(tmp_path, b, "qkv")
    assert counts == (1, 1)
    compare(src, dst, {"x": np.arange(24, dtype="f").reshape(1, 3, 8) / 8,
                       "pos": np.arange(3, dtype="f")[None]})
    assert fuse(src, tmp_path / "vnorm", "qkv-vnorm")["signatures"]["main"]["parts"]["qkv-vnorm"][:2] == (0, 1)


@pytest.mark.parametrize("cases", [False, True])
@pytest.mark.parametrize("mode", ["cast", "minimum", "affine"])
def test_flash_sees_the_penalty_of_a_computed_mask(tmp_path, mode, cases):
    b = attention_graph()
    mask, dims = b.graph.inputs.pop(), (1, 1, 3, 5)
    raw = b.tensor("raw", dims, TYPE.INT32 if mode == "cast" else TYPE.FLOAT32)
    b.graph.inputs.append(raw)
    before = len(b.graph.operators)
    if mode == "cast":
        b.op(OP.CAST, [raw], mask, S.CastOptionsT(inDataType=TYPE.INT32, outDataType=TYPE.FLOAT32))
    elif mode == "minimum":
        b.op(OP.MINIMUM, [raw, const(b, np.triu(np.full(dims, -60000.), 1), TYPE.FLOAT32)], mask)
    else:
        w = const(b, 60000., TYPE.FLOAT32)
        b.op(OP.SUB, [node(b, OP.MUL, [raw, w], dims, S.MulOptionsT()), w], mask, S.SubOptionsT())
    b.graph.operators[:] = b.graph.operators[before:] + b.graph.operators[:before]
    values = attention_values(b)
    values["raw"] = np.full(dims, -60000, "i") if mode == "cast" else np.full(dims, float(mode == "affine"), "f")
    np.savez(tmp_path / "case.npz", **values)
    found = fuse(b.save(tmp_path / "src"), tmp_path / "dst", "attention-flash",
                 cases=load_cases([tmp_path / "case.npz"]) if cases else ())
    matched = found["signatures"]["main"]["parts"]["attention-flash"][0]
    assert matched == int(mode == "cast" and not cases)  # without inputs, nothing in the file tells the penalty

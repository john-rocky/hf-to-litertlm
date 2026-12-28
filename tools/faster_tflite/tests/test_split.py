import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.model import Model, append_buffer, op_name, shape
from faster_tflite.runtime import CpuRunner, NUMPY_TYPES
from test_tool import Builder, cli, fc


def matmul(lhs, rhs, *, adj_x=False, adj_y=False, dtype=S.TensorType.FLOAT32, shared=False, weights=None):
    fixture = Builder()
    batch = np.broadcast_shapes(lhs[:-2], rhs[:-2])
    a = fixture.tensor("a", lhs, dtype, np.ones(lhs, np.float32) if weights == "left" else None)
    b = a if shared else fixture.tensor("b", rhs, dtype, np.ones(rhs, np.float32) if weights == "right" else None)
    y = fixture.tensor("y", (*batch, lhs[-1 if adj_x else -2], rhs[-2 if adj_y else -1]), dtype)
    fixture.graph.inputs = list(dict.fromkeys(i for i, side in ((a, "left"), (b, "right")) if weights != side))
    fixture.graph.outputs = [y]
    fixture.op(S.BuiltinOperator.BATCH_MATMUL, [a, b], y, S.BatchMatMulOptionsT(adjX=adj_x, adjY=adj_y))
    return fixture


def same_cpu_answers(before, after, *, resolvers=(False, True)):
    assert before.signatures == after.signatures
    signature = before.signatures["main"]
    graph = before.model.subgraphs[0]
    rng = np.random.default_rng(42)
    values = {}
    for key, index in signature.inputs.items():
        tensor = graph.tensors[index]
        values[key] = rng.standard_normal(shape(tensor), dtype=np.float32).astype(NUMPY_TYPES[tensor.type], copy=False)
    for reference in resolvers:
        expected = CpuRunner(before, signature, reference=reference).call(values)
        actual = CpuRunner(after, signature, reference=reference).call(values)
        assert actual.keys() == expected.keys()
        for key in expected:
            assert actual[key].shape == expected[key].shape
            assert actual[key].dtype == expected[key].dtype
            # Another output width can take another kernel, so the last bits may differ on some CPUs.
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("columns", [37, 38, 39, 40])
@pytest.mark.parametrize("rank", [3, 4])
def test_split_columns(tmp_path, capsys, columns, rank):
    lhs, rhs = ((2, 3, 15), (2, 15, columns)) if rank == 3 else ((2, 1, 3, 15), (1, 3, 15, columns))
    src = matmul(lhs, rhs).save(tmp_path / "before")
    dst = tmp_path / "after"
    assert cli("look", src) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "wrong answers on Apple GPUs" in line]
    assert len(lines) == 1
    assert f"BATCH_MATMUL ×1 ({list(lhs)} × {list(rhs)}" in lines[0]
    assert f"{[*np.broadcast_shapes(lhs[:-2], rhs[:-2]), 3, columns]})" in lines[0]
    assert "Use split." in lines[0]
    assert cli("split", src, dst) == 0
    assert "Split 1 BATCH_MATMUL" in capsys.readouterr().out
    before, after = Model(src), Model(dst)
    graph = after.model.subgraphs[0]
    assert [op_name(after.model, op) for op in graph.operators] == [
        "SLICE", "SLICE", "BATCH_MATMUL", "BATCH_MATMUL", "CONCATENATION",
    ]
    assert [shape(graph.tensors[op.outputs[0]])[-1] for op in graph.operators[:4]] == [20, columns - 20] * 2
    assert graph.operators[-1].builtinOptions.axis == -1
    same_cpu_answers(before, after)
    assert cli("look", dst) == 0
    assert "wrong answers on Apple GPUs" not in capsys.readouterr().out
    assert cli("split", dst, tmp_path / "again") == 2
    assert len(capsys.readouterr().err.splitlines()) == 1
    assert not (tmp_path / "again").exists()


@pytest.mark.parametrize("lhs,rhs,adj_x,adj_y,shared", [
    ((2, 40, 15), (2, 40, 15), False, True, True),
    ((2, 15, 40), (2, 15, 40), True, False, True),
    ((2, 1, 15, 3), (3, 39, 15), True, True, False),
    ((2, 3, 15), (40, 15), False, True, False),
    ((3, 15), (2, 15, 40), False, False, False),
])
def test_split_transposes_and_broadcasting(tmp_path, lhs, rhs, adj_x, adj_y, shared):
    src = matmul(lhs, rhs, adj_x=adj_x, adj_y=adj_y, shared=shared).save(tmp_path / "before")
    dst = tmp_path / "after"
    assert cli("split", src, dst) == 0
    before, after = Model(src), Model(dst)
    graph = after.model.subgraphs[0]
    ops = graph.operators[-5:]
    assert shape(graph.tensors[ops[0].inputs[0]]) == ((1, *rhs) if len(rhs) == 2 else rhs)
    assert [shape(graph.tensors[op.outputs[0]])[-2 if adj_y else -1] for op in ops[:2]] == [
        20, rhs[-2 if adj_y else -1] - 20,
    ]
    for node in ops[2:4]:
        assert node.inputs[0] == graph.inputs[0]
        assert node.builtinOptions.adjX == adj_x
        assert node.builtinOptions.adjY == adj_y
    same_cpu_answers(before, after)


@pytest.mark.parametrize("columns,batch,weights,dynamic", [
    (36, 2, None, False), (41, 2, None, False), (40, 1, None, False),
    (40, 2, "right", False), (40, 2, "left", False), (40, 2, None, True),
    (40, 2, "dequantized", False),
])
def test_split_refuses_unaffected_matmuls(tmp_path, capsys, columns, batch, weights, dynamic):
    fixture = matmul((batch, 3, 15), (batch, 15, columns), weights=weights)
    if dynamic:
        fixture.graph.tensors[0].shapeSignature = [-1, 3, 15]
    if weights == "dequantized":
        rhs = fixture.graph.inputs.pop()
        packed = fixture.tensor("weights", (batch, 15, columns), S.TensorType.FLOAT16,
                                np.ones((batch, 15, columns), dtype=np.float16))
        fixture.op(S.BuiltinOperator.DEQUANTIZE, [packed], rhs, S.DequantizeOptionsT())
        fixture.graph.operators.reverse()
    src = fixture.save(tmp_path / "before")
    assert cli("look", src) == 0
    assert "wrong answers on Apple GPUs" not in capsys.readouterr().out
    dst = tmp_path / "after"
    assert cli("split", src, dst) == 2
    assert len(capsys.readouterr().err.splitlines()) == 1
    assert not dst.exists()


def test_split_float16(tmp_path):
    dtype = S.TensorType.FLOAT16
    src = matmul((2, 3, 15), (2, 15, 40), dtype=dtype).save(tmp_path / "before")
    dst = tmp_path / "after"
    assert cli("split", src, dst) == 0
    after = Model(dst)
    graph = after.model.subgraphs[0]
    assert [op_name(after.model, op) for op in graph.operators] == [
        "SLICE", "SLICE", "BATCH_MATMUL", "BATCH_MATMUL", "CONCATENATION",
    ]
    assert all(graph.tensors[op.outputs[0]].type == dtype for op in graph.operators)
    # The built-in BATCH_MATMUL kernel rejects float16 even before the rewrite.
    same_cpu_answers(Model(src), after, resolvers=(False,))


def test_split_preserves_other_ops_and_metadata(tmp_path, capsys):
    fixture = matmul((2, 3, 15), (2, 15, 40))
    graph = fixture.graph
    b = S.BuiltinOperator
    dense = fixture.tensor("dense", (2, 3, 40))
    dense_weights = fixture.tensor("dense_weights", (40, 15), data=np.ones((40, 15), dtype=np.float32))
    fixture.op(b.FULLY_CONNECTED, [0, dense_weights, -1], dense, S.FullyConnectedOptionsT(keepNumDims=True))
    constant = fixture.tensor("constant", (2, 3, 40))
    rhs = fixture.tensor("constant_rhs", (15, 40), data=np.ones((15, 40), dtype=np.float32))
    fixture.op(b.BATCH_MATMUL, [0, rhs], constant, S.BatchMatMulOptionsT())
    other = fixture.tensor("other", (2, 3, 40))
    fixture.op(b.BATCH_MATMUL, [0, 1], other, S.BatchMatMulOptionsT())
    graph.outputs.extend([dense, constant, other])
    buffer = append_buffer(fixture.model, np.frombuffer(b"split test metadata", dtype=np.uint8))
    fixture.model.metadata = [S.MetadataT(name=b"test", buffer=buffer)]
    src = fixture.save(tmp_path / "before")
    dst = tmp_path / "after"
    assert cli("look", src) == 0
    assert "Batched runtime BATCH_MATMUL ×2" in capsys.readouterr().out
    assert cli("split", src, dst) == 0
    before, after = Model(src), Model(dst)
    assert after.model.metadata[0].name == b"test"
    assert after.model.buffers[after.model.metadata[0].buffer].data.tobytes() == b"split test metadata"
    old_graph, new_graph = before.model.subgraphs[0], after.model.subgraphs[0]
    assert [t.name for t in new_graph.tensors[:len(old_graph.tensors)]] == [t.name for t in old_graph.tensors]
    for old, new in zip(old_graph.operators[1:3], new_graph.operators[5:7], strict=True):
        assert old.opcodeIndex == new.opcodeIndex
        np.testing.assert_array_equal(old.inputs, new.inputs)
        np.testing.assert_array_equal(old.outputs, new.outputs)
    same_cpu_answers(before, after)
    assert cli("split", fc(tmp_path / "dense"), tmp_path / "out") == 2
    assert not (tmp_path / "out").exists()


def test_cut_says_when_the_new_length_needs_split(tmp_path, capsys, monkeypatch):
    import test_cut

    monkeypatch.setattr(test_cut, "LENGTH", 64)
    src = test_cut.attention(tmp_path / "full.tflite")
    assert cli("cut", src, tmp_path / "short.tflite", "64=40") == 0
    assert "wrong answers on Apple GPUs. Use split." in capsys.readouterr().out
    assert cli("cut", src, tmp_path / "other.tflite", "64=32") == 0
    assert "Apple GPUs" not in capsys.readouterr().out

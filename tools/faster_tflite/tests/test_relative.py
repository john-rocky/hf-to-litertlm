"""Small relative attention scores with one distinct value for each distance."""

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.cli import main
from faster_tflite.model import Model, shape
from test_cut import answer, small_graph

B, FLOAT = S.BuiltinOperator, S.TensorType.FLOAT32


def scores(tmp_path, *, padded=False, offset=7, reverse=False, dense=False, shared=False, bad=None):
    f, x, const, add, files = small_graph(tmp_path, (1, 8, 1))

    def reshape(v, dims):
        return add(B.RESHAPE, [v, const("shape", dims)], dims, S.ReshapeOptionsT(newShape=list(dims)))

    def crop(v, start, dims):
        return add(B.SLICE, [v, const("start", start), const("size", dims)], dims, S.SliceOptionsT())

    width = 15 if padded else 16
    columns = np.arange(width, dtype=np.float32) + 1
    if dense:
        data = np.stack((columns, -columns), axis=1).astype("<f2").ravel()
        raw = f.tensor("raw", data.shape, S.TensorType.FLOAT16, data)
        rows = add(B.DEQUANTIZE, [raw], data.shape, S.DequantizeOptionsT())
        rows = reshape(rows, (width, 2))
        rows = add(B.FULLY_CONNECTED, [rows, const("weight", [[1, -1]], FLOAT), -1], (width, 1),
                   S.FullyConnectedOptionsT())
        rows = reshape(rows, (1, width, 1))
        table = add(B.TRANSPOSE, [rows, const("perm", [0, 2, 1])], (1, 1, width), S.TransposeOptionsT())
        columns *= 2
    elif bad == "runtime":
        table = add(B.TRANSPOSE, [x, const("perm", [0, 2, 1])], (1, 1, 8), S.TransposeOptionsT())
        table = add(B.CONCATENATION, [table, table], (1, 1, 16), S.ConcatenationOptionsT(axis=2))
    else:
        table = const("table", columns.reshape(1, 1, width), FLOAT)
    product = lambda: add(B.BATCH_MATMUL, [x, table], (1, 8, width), S.BatchMatMulOptionsT())
    v = product()
    if reverse:
        v = add(B.STRIDED_SLICE, [v, const("begin", [0]*3), const("end", [0]*3), const("step", [1, 1, -1])],
                (1, 8, width), S.StridedSliceOptionsT(beginMask=7, endMask=7))
        v = add(B.TRANSPOSE, [v, const("swap", [1, 0, 2])], (8, 1, width), S.TransposeOptionsT())
    if padded:
        pads = [[0, 0], [0, 0], [1, 0] if bad == "padding" else [0, 1]]
        v = add(B.PAD, [v, const("pads", pads)], (1, 8, 16), S.PadOptionsT())
    flat = reshape(v, (1, 128))
    start = 0 if padded else offset
    kept = crop(flat, [0, start], (1, 120))
    if bad == "pattern":
        v = crop(reshape(kept, (1, 15, 8)), [0, 0, 0], (1, 8, 8))
    elif reverse:
        perm = const("order", [0, 2, 1])
        v = add(B.TRANSPOSE, [reshape(kept, (1, 8, 15)), perm], (1, 15, 8), S.TransposeOptionsT())
        v = crop(v, [0, 0, 0], (1, 8, 8))
        v = add(B.TRANSPOSE, [v, perm], (1, 8, 8), S.TransposeOptionsT())
    else:
        v = crop(reshape(kept, (1, 8, 15)), [0, 0, offset - start], (1, 8, 8))
    outputs = [v, product()] if shared else [v]
    return *files(*outputs), columns


@pytest.mark.parametrize("options", [dict(padded=True), {}, dict(offset=8), dict(reverse=True),
                                      dict(dense=True, shared=True), dict(dense=True, reverse=True), dict(shared=True)])
def test_distance_columns(tmp_path, options):
    src, dst, columns = scores(tmp_path, **options)
    assert main(["cut", str(src), str(dst), "8=4"]) == 0
    x = np.arange(1, 9, dtype=np.float32).reshape(1, 8, 1)
    model = Model(dst).model
    graph = model.subgraphs[0]
    product = next(op for op in graph.operators if model.operatorCodes[op.opcodeIndex].builtinCode == B.BATCH_MATMUL)
    assert shape(graph.tensors[product.inputs[1]]) == (1, 1, 7 if options.get("padded") else 8)
    actual, *other = answer(dst, x[:, :4].copy())
    i, j = np.indices((4, 4))
    center = options.get("offset", 7)
    if options.get("reverse"):
        center, delta = 15 - center, i - j
    else:
        delta = j - i
    expected = x[:, :4] * columns[center + delta]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, answer(src, x)[0][:, :4, :4])
    assert not np.array_equal(x[:, :4] * columns[3 + delta], expected)
    if options.get("shared"):
        np.testing.assert_array_equal(other[0], x[:, :4] * columns)


@pytest.mark.parametrize("bad", ["padding", "pattern", "runtime"])
def test_refuse_other_folds(tmp_path, bad):
    src, dst, _ = scores(tmp_path, padded=bad == "padding", bad=bad)
    assert main(["cut", str(src), str(dst), "8=4"]) == 2
    assert not dst.exists()


def test_masks_follow_the_joins(tmp_path, capsys):
    f, x, const, add, files = small_graph(tmp_path, (1, 32))
    other = f.tensor("other", (1, 12))
    f.graph.inputs.append(other)
    y = x
    for n in (16, 8):
        mask = f.tensor(f"mask{n}", (n,))
        f.graph.inputs.append(mask)
        view = add(B.RESHAPE, [mask, const("dims", [1, n])], (1, n), S.ReshapeOptionsT(newShape=[1, n]))
        y = add(B.STRIDED_SLICE, [y, const("start", [0, 0]), const("end", [1, 2*n]), const("step", [1, 2])],
                (1, n), S.StridedSliceOptionsT())
        y = add(B.ADD, [y, view], (1, n), S.AddOptionsT())
    src, dst = files(y, other)
    args = "32=16 16=8 8=4"
    inferred = tmp_path / "inferred.tflite"
    assert main(["cut", str(src), str(inferred), "32=16"]) == 0
    assert "Also shortening 16=8 (mask16:0), 8=4 (mask8:0)" in capsys.readouterr().out
    assert main(["look", str(src)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any("cut can shorten 32 (x:1, mask16:0, mask8:0)" in line and line.endswith("32=16") for line in lines)
    assert main(["cut", str(src), str(dst), *args.split()]) == 0
    assert inferred.read_bytes() == dst.read_bytes()
    model = Model(dst)
    assert [shape(model.model.subgraphs[0].tensors[i]) for i in model.signatures["main"].inputs.values()] == [
        (1, 16), (1, 12), (8,), (4,)]


def test_same_size_does_not_link_an_unrelated_input(tmp_path, capsys):
    f, x, const, add, files = small_graph(tmp_path, (16,))
    mask, other = f.tensor("mask", (8,)), f.tensor("other", (8,))
    f.graph.inputs.extend([mask, other])
    half = add(B.STRIDED_SLICE, [x, const("begin", [0]), const("end", [16]), const("step", [2])],
               (8,), S.StridedSliceOptionsT())
    src, dst = files(add(B.ADD, [half, mask], (8,), S.AddOptionsT()), other)
    assert main(["look", str(src)]) == 0
    hint, = (line for line in capsys.readouterr().out.splitlines() if "cut can shorten 16" in line)
    assert "(x:0, mask:0)" in hint and hint.endswith("16=8")
    assert main(["cut", str(src), str(dst), "16=8"]) == 0
    assert "Also shortening 8=4 (mask:0)" in capsys.readouterr().out
    explicit = tmp_path / "explicit.tflite"
    assert main(["cut", str(src), str(explicit), "16=8", "8=4", "--axis", "mask:0"]) == 0
    assert explicit.read_bytes() == dst.read_bytes()
    model = Model(dst)
    assert shape(model.model.subgraphs[0].tensors[model.signatures["main"].inputs["other"]]) == (8,)


def test_mask_scales_and_live_entries(tmp_path):
    from faster_tflite.probe import random_cases

    f, x, const, add, files = small_graph(tmp_path, (16, 3))
    mask = f.tensor("mask", (8,))
    words = f.tensor("words", (12,))
    f.graph.inputs.extend([mask, words])
    one = const("one", 1, FLOAT)
    scaled = add(B.MUL, [const("scale", .001, FLOAT), mask], (8,), S.MulOptionsT())
    gate = add(B.ADD, [scaled, one], (8,), S.AddOptionsT())
    view = add(B.RESHAPE, [words, const("dims", [1, 12])], (1, 12), S.ReshapeOptionsT(newShape=[1, 12]))
    inverse = add(B.SUB, [one, view], (1, 12), S.SubOptionsT())
    bias = add(B.MUL, [inverse, const("penalty", -1e4, FLOAT)], (1, 12), S.MulOptionsT())
    model = Model(files(x, gate, bias)[0])
    case, = random_cases(model, model.signatures["main"], {x: {0}, mask: {0}}, (5,), additive=True,
                         capacities={16: 8, 8: 4}, linked={8})
    np.testing.assert_allclose(case.values["mask"], [0]*3 + [-1000]*5)
    assert set(case.values["words"]) == {0, 1}


def test_refuse_queries_that_hold_another_axis(tmp_path, capsys):
    f, x, const, add, files = small_graph(tmp_path, (2, 8, 1))

    def reshape(v, dims):
        return add(B.RESHAPE, [v, const("shape", dims)], dims, S.ReshapeOptionsT(newShape=list(dims)))

    def crop(v, start, dims):
        return add(B.SLICE, [v, const("start", start), const("size", dims)], dims, S.SliceOptionsT())

    # Both sequences share one row of 16 queries: with 4 entries each, the second one starts at row 4, not 8.
    table = const("table", np.arange(32, dtype=np.float32).reshape(1, 1, 32), FLOAT)
    v = add(B.BATCH_MATMUL, [reshape(x, (1, 16, 1)), table], (1, 16, 32), S.BatchMatMulOptionsT())
    kept = crop(reshape(v, (1, 512)), [0, 15], (1, 496))
    src, dst = files(crop(reshape(kept, (1, 16, 31)), [0, 0, 0], (1, 16, 16)))
    assert main(["cut", str(src), str(dst), "8=4"]) == 2
    assert "removes some between them" in capsys.readouterr().err
    assert not dst.exists()

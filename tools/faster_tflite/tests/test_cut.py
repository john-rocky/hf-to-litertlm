from copy import deepcopy

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.cli import main
from faster_tflite.cut import Uneven, regroup
from faster_tflite.model import Model, shape, write_verified

from test_tool import Builder

B, INT = S.BuiltinOperator, S.TensorType.INT32
LENGTH, HEADS, WIDTH = 16, 2, 4


def attention(path, *, folded=False, constant_axis=False, pooled=None, mixed=False):
    """Self-attention over 16 places with a position table, a mask and trained weights, like a text encoder."""
    rng, f = np.random.default_rng(0), Builder()
    wide = HEADS * WIDTH
    dims = lambda label, values: f.tensor(label, (len(values),), INT, np.array(values, "<i4"))
    weight = lambda label, size: f.tensor(label, size, data=rng.normal(size=size).astype("<f4"))

    def add(builtin, inputs, size, options=None, label=None):
        out = f.tensor(label or f"t{len(f.graph.tensors)}", size)
        f.op(builtin, inputs, out, options)
        return out

    reshape = lambda x, size: add(B.RESHAPE, [x, dims(f"to{len(f.graph.tensors)}", size)], size, S.ReshapeOptionsT(newShape=list(size)))
    turn = lambda x, order, size: add(B.TRANSPOSE, [x, dims(f"by{len(f.graph.tensors)}", order)], size, S.TransposeOptionsT())
    dense = lambda x, size, label: add(B.FULLY_CONNECTED, [x, weight(label, (size[-1], wide)), -1], size, S.FullyConnectedOptionsT(keepNumDims=True))

    x, mask = f.tensor("x", (1, LENGTH, wide)), f.tensor("mask", (1, 1, 1, LENGTH))
    h = add(B.ADD, [x, weight("positions", (1, LENGTH, wide))], (1, LENGTH, wide), S.AddOptionsT())
    if constant_axis:  # a table of ones gives one vector its length
        one = f.tensor("ones", (LENGTH,), data=np.ones(LENGTH, "<f4"))
        tall = add(B.MUL, [reshape(one, (1, LENGTH, 1)), weight("speaker", (1, 1, 3))], (1, LENGTH, 3), S.MulOptionsT())
        joined = add(B.CONCATENATION, [h, tall], (1, LENGTH, wide + 3), S.ConcatenationOptionsT(axis=-1))
        h = add(B.FULLY_CONNECTED, [joined, weight("mix", (wide, wide + 3)), -1], (1, LENGTH, wide), S.FullyConnectedOptionsT(keepNumDims=True))
    split = lambda v: turn(reshape(v, (1, LENGTH, HEADS, WIDTH)), (0, 2, 1, 3), (1, HEADS, LENGTH, WIDTH))
    q, k, v = (split(dense(h, (1, LENGTH, wide), label)) for label in "qkv")
    if folded:  # heads and length in one axis and back
        q = reshape(reshape(q, (1, 1, HEADS * LENGTH, WIDTH)), (1, HEADS, LENGTH, WIDTH))
    score = add(B.BATCH_MATMUL, [q, k], (1, HEADS, LENGTH, LENGTH), S.BatchMatMulOptionsT(adjY=True))
    share = add(B.SOFTMAX, [add(B.ADD, [score, mask], (1, HEADS, LENGTH, LENGTH), S.AddOptionsT())], (1, HEADS, LENGTH, LENGTH), S.SoftmaxOptionsT(beta=1))
    y = add(B.BATCH_MATMUL, [share, v], (1, HEADS, LENGTH, WIDTH), S.BatchMatMulOptionsT())
    y = reshape(turn(y, (0, 2, 1, 3), (1, LENGTH, HEADS, WIDTH)), (1, LENGTH, wide))
    if mixed:
        y = turn(y, (0, 2, 1), (1, wide, LENGTH))
        y = add(B.FULLY_CONNECTED, [y, weight("places", (3, LENGTH)), -1], (1, wide, 3), S.FullyConnectedOptionsT(keepNumDims=True))
    if pooled:
        y = add(pooled, [y, dims("axis", (1,))], (1, wide), S.ReducerOptionsT())
    f.graph.inputs, f.graph.outputs = [x, mask], [y]
    return f.save(path)


def case(path, valid):
    wide = HEADS * WIDTH
    x = np.zeros((1, LENGTH, wide), np.float32)
    x[:, :valid] = np.random.default_rng(valid).normal(size=(1, valid, wide))
    np.savez(path, x=x, mask=np.where(np.arange(LENGTH) < valid, 0, -1e4).astype(np.float32).reshape(1, 1, 1, -1), valid=valid)
    return str(path)


@pytest.mark.parametrize("options", [{}, {"folded": True}, {"constant_axis": True}])
def test_cut_keeps_the_answers(tmp_path, capsys, options):
    source, cases = attention(tmp_path / "full.tflite", **options), [case(tmp_path / f"{n}.npz", n) for n in (3, 5, 6)]
    short, both = tmp_path / "short.tflite", tmp_path / "both.tflite"
    assert main(["cut", str(source), str(short), "16=6", "--inputs", *cases, "--min-db", "100"]) == 0
    printed = capsys.readouterr().out
    assert "kept the first 6 of 16 entries of positions" in printed and printed.count("PASS") == 3
    result = Model(short)
    assert [shape(result.model.subgraphs[0].tensors[i]) for i in result.signatures["main"].inputs.values()] == [(1, 6, 8), (1, 1, 1, 6)]
    # both lengths in one file share every trained weight
    assert main(["join", str(both), f"16={source}", f"6={short}"]) == 0
    model = Model(both).model
    names = [{t.name: t.buffer for t in g.tensors if t.name in (b"q", b"k", b"v")} for g in model.subgraphs]
    assert len(names[0]) == 3 and names[0] == names[1]


def test_cut_needs_the_table_from_its_start(tmp_path):
    """A wrong table must show in the comparison: the check can fail."""
    source, cases = attention(tmp_path / "full.tflite"), case(tmp_path / "a.npz", 5)
    short, wrong = tmp_path / "short.tflite", tmp_path / "wrong.tflite"
    assert main(["cut", str(source), str(short), "16=6"]) == 0
    model = Model(short)
    table = next(t for t in model.model.subgraphs[0].tensors if b"first_6" in t.name)
    data = np.frombuffer(bytes(model.model.buffers[table.buffer].data), "<f4").copy()
    model.model.buffers[table.buffer].data = np.roll(data, 8).view(np.uint8)
    from faster_tflite.cut import compare_cut
    from faster_tflite.model import write_verified
    write_verified(wrong, model.model)
    assert all(row[2][0] > 100 for row in compare_cut(source, short, [cases]))
    assert all(row[2][0] < 30 for row in compare_cut(source, wrong, [cases]))


def test_cut_refuses_trained_weights_along_the_length(tmp_path, capsys):
    source, target = attention(tmp_path / "full.tflite", mixed=True), tmp_path / "short.tflite"
    assert main(["cut", str(source), str(target), "16=6"]) == 2
    assert "trained weights along the length" in capsys.readouterr().err and not target.exists()


def test_cut_reports_a_mean_over_the_padding(tmp_path, capsys):
    source, cases = attention(tmp_path / "full.tflite", pooled=B.MEAN), case(tmp_path / "a.npz", 5)
    assert main(["cut", str(source), str(tmp_path / "short.tflite"), "16=6", "--inputs", cases]) == 1
    printed = capsys.readouterr().out
    assert "takes a mean along the length" in printed and "FAIL" in printed


def test_cut_arguments(tmp_path, capsys):
    source, target = attention(tmp_path / "full.tflite"), tmp_path / "short.tflite"
    for length, *more in (["16"], ["16=16"], ["16=0"], ["7=3"], ["16=6", "--signature", "other"], ["16=6", "--axis", "x:2"], ["16=6", "--axis", "z:1"]):
        assert main(["cut", str(source), str(target), length, *more]) == 2 and not target.exists()
    assert main(["cut", str(source), str(target), "16=6", "--inputs", case(tmp_path / "long.npz", 9)]) == 2
    assert "real entries" in capsys.readouterr().err


@pytest.mark.parametrize(("before", "after", "now", "expected"), [
    ((1, 2048, 512), (1, 2048, 8, 64), (1, 1024, 512), (1, 1024, 8, 64)),
    ((1, 8, 2048, 64), (8, 2048, 64), (1, 8, 512, 64), (8, 512, 64)),
    ((1, 3, 512, 256), (1, 1, 1536, 256), (1, 3, 128, 256), (1, 1, 384, 256)),
    ((1, 4, 128, 256), (1, 2, 256, 256), (1, 4, 32, 256), (1, 2, 64, 256)),
    ((2048,), (8, 256), (1024,), (4, 256)),
    ((6, 4), (4, 6), (3, 4), None),
])
def test_regroup(before, after, now, expected):
    found = regroup(before, after, now)
    assert (found and found[0]) == expected


def test_regroup_names_the_entries_left_over():
    with pytest.raises(Uneven) as caught:
        regroup((1, 512, 256), (1, 2, 256, 256), (1, 128, 256))
    assert (caught.value.left, caught.value.group) == (128, 256)


def small_graph(tmp_path, dims=(8,), dtype=S.TensorType.FLOAT32):
    f = Builder()
    x = f.tensor("x", dims, dtype)
    f.graph.inputs = [x]

    def const(label, values, dtype=INT):
        data = np.asarray(values, "<i4" if dtype == INT else "<f4")
        return f.tensor(label, data.shape, dtype, data)

    def add(kind, inputs, dims, options=None, dtype=S.TensorType.FLOAT32, label=None):
        out = f.tensor(label or f"t{len(f.graph.tensors)}", dims, dtype)
        f.op(kind, inputs, out, options)
        return out

    def files(*outputs):
        f.graph.outputs = outputs
        return f.save(tmp_path / "full.tflite"), tmp_path / "short.tflite"

    return f, x, const, add, files


def try_cut(src, dst, length="8=4", *options):
    """Write the short form even where random inputs differ: these tests compare the answers themselves."""
    code, unchecked = main(["cut", str(src), str(dst), length, *options]), dst.with_suffix(".unchecked.tflite")
    if code == 1 and unchecked.exists():
        unchecked.rename(dst)
        return 0
    return code


def answer(path, values):
    from faster_tflite.runtime import CpuRunner

    model = Model(path)
    signature = model.signatures["main"]
    outputs = CpuRunner(model, signature).call({"x": np.asarray(values)})
    return [outputs[label] for label in signature.outputs]


def test_the_full_table_does_not_stay_in_the_file(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, (8, 8))
    table = const("table", np.arange(64).reshape(8, 8), S.TensorType.FLOAT32)
    src, dst = files(add(B.ADD, [x, table], (8, 8), S.AddOptionsT()))
    assert try_cut(src, dst, "8=4", "--axis", "x:0", "x:1") == 0
    model = Model(dst).model
    graph = model.subgraphs[0]
    read = {i for op in graph.operators for i in op.inputs}
    stored = {i for i, t in enumerate(graph.tensors) if model.buffers[t.buffer].data is not None}
    assert stored == read - set(graph.inputs)


def test_cut_square_mask_both_axes_and_transposed_table(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (8, 8))
    # Two equal axes can mean two positions, or positions and features.
    mask = const("causal", np.triu(np.full((8, 8), -100, np.float32), 1), S.TensorType.FLOAT32)
    table = const("transposed", np.arange(64, dtype=np.float32).reshape(8, 8), S.TensorType.FLOAT32)
    table = add(B.TRANSPOSE, [table, const("order", [1, 0])], (8, 8), S.TransposeOptionsT())
    # Use the constant and computed tables at separate sites.
    y = add(B.ADD, [x, mask], (8, 8), S.AddOptionsT())
    z = add(B.ADD, [x, table], (8, 8), S.AddOptionsT())
    src, dst = files(y, z)
    assert try_cut(src, dst) == 2
    assert "--axis" in capsys.readouterr().err
    data = np.arange(64, dtype=np.float32).reshape(8, 8)
    expected = answer(src, data)
    assert try_cut(src, dst, "8=4", "--axis", "x:0") == 0
    for full, short in zip(expected, answer(dst, data[:4]), strict=True):
        np.testing.assert_array_equal(full[:4], short)
    # The second graph has an actual two-axis causal mask.
    src, dst = files(y)
    dst = dst.with_name("square.tflite")
    assert try_cut(src, dst, "8=4", "--axis", "x:0", "--axis", "x:1") == 0
    np.testing.assert_array_equal(expected[0][:4, :4], answer(dst, data[:4, :4])[0])


@pytest.mark.parametrize("positions", [[7, 6, 5, 4, 3, 2, 1, 0], [3, 4, 5, 6, 7, 8, 9, 10]])
def test_cut_gather_positions_keeps_lookup_table(tmp_path, positions):
    _, x, const, add, files = small_graph(tmp_path)
    table = const("relative positions", np.arange(-8, 9), S.TensorType.FLOAT32)
    indices = const("indices", positions)
    read = add(B.GATHER, [table, indices], (8,), S.GatherOptionsT(axis=0))
    y = add(B.ADD, [x, read], (8,), S.AddOptionsT())
    src, dst = files(y, read)
    data = np.arange(8, dtype=np.float32)
    a, b = answer(src, data)
    # The computed table also has a full-length output reader.
    assert try_cut(src, dst) == 0
    short_a, short_b = answer(dst, data[:4])
    np.testing.assert_array_equal(a[:4], short_a)
    np.testing.assert_array_equal(b, short_b)


@pytest.mark.parametrize("fixed_tail", [False, True])
def test_cut_slice_coordinates(tmp_path, capsys, fixed_tail):
    _, x, const, add, files = small_graph(tmp_path)
    y = add(B.SLICE, [x, const("begin", [6 if fixed_tail else 1]), const("size", [2 if fixed_tail else 6])],
            (2 if fixed_tail else 6,), S.SliceOptionsT())
    src, dst = files(y)
    data = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0], data[6:] if fixed_tail else data[1:-1])
    if fixed_tail:
        assert try_cut(src, dst) == 2 and not dst.exists()
        assert "fixed slice beyond the new length" in capsys.readouterr().err
    else:
        assert try_cut(src, dst) == 0
        assert "treats a fixed slice as a crop" in capsys.readouterr().out
        np.testing.assert_array_equal(answer(dst, data[:4])[0], data[1:3])


def test_cut_keeps_the_table_for_another_reader(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, (1, 8))
    table = const("table", np.arange(8), S.TensorType.FLOAT32)
    branch = add(B.RESHAPE, [table, const("shape", [1, 8])], (1, 8), S.ReshapeOptionsT())
    y = add(B.ADD, [x, branch], (1, 8), S.AddOptionsT())
    z = add(B.STRIDED_SLICE, [table, const("begin", [-2]), const("end", [0]), const("step", [1])],
            (2,), S.StridedSliceOptionsT(endMask=1))
    src, dst = files(y, z)
    full = answer(src, np.zeros((1, 8), np.float32))
    assert try_cut(src, dst) == 0
    short = answer(dst, np.zeros((1, 4), np.float32))
    np.testing.assert_array_equal(short[0], full[0][:, :4])
    np.testing.assert_array_equal(short[1], full[1])


def test_cut_refuses_a_precomputed_softmax_table(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    table = const("positions", np.arange(8), S.TensorType.FLOAT32)
    probabilities = add(B.SOFTMAX, [table], (8,), S.SoftmaxOptionsT(beta=1))
    y = add(B.ADD, [x, probabilities], (8,), S.AddOptionsT())
    src, dst = files(y)
    assert np.isclose(answer(src, np.zeros(8, np.float32))[0].sum(), 1)
    assert try_cut(src, dst) == 2 and not dst.exists()
    assert "cannot trace" in capsys.readouterr().err


def test_cut_keeps_sum_scale_and_exposes_lost_values(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    total = add(B.SUM, [x, const("axis", [0])], (), S.ReducerOptionsT())
    y = add(B.MUL, [total, const("reciprocal", 1 / 8, S.TensorType.FLOAT32)], (), S.MulOptionsT())
    src, dst = files(y)
    assert try_cut(src, dst) == 0
    assert "keeps the fixed scale" in capsys.readouterr().out
    data = np.arange(1, 9, dtype=np.float32)
    assert answer(src, data)[0] == 4.5
    assert answer(dst, data[:4])[0] == 1.25


@pytest.mark.parametrize("kind", [B.CONV_2D, B.AVERAGE_POOL_2D, B.MAX_POOL_2D])
def test_cut_strided_same_changes_left_padding(tmp_path, capsys, kind):
    _, x, const, add, files = small_graph(tmp_path, (1, 8, 1, 1))
    if kind == B.CONV_2D:
        w = const("kernel", np.ones((1, 3, 1, 1)), S.TensorType.FLOAT32)
        y = add(kind, [x, w, const("bias", [0], S.TensorType.FLOAT32)], (1, 4, 1, 1),
                S.Conv2DOptionsT(padding=S.Padding.SAME, strideH=2, strideW=1, dilationHFactor=1, dilationWFactor=1))
    else:
        y = add(kind, [x], (1, 4, 1, 1),
                S.Pool2DOptionsT(padding=S.Padding.SAME, strideH=2, strideW=1, filterHeight=3, filterWidth=1))
    src, dst = files(y)
    assert try_cut(src, dst, "8=5") == 0
    assert "changes where its windows start" in capsys.readouterr().out
    data = np.arange(1, 9, dtype=np.float32).reshape(1, 8, 1, 1)
    assert not np.array_equal(answer(src, data)[0][:, :3], answer(dst, data[:, :5])[0])


@pytest.mark.parametrize("padding", [S.Padding.SAME, S.Padding.VALID])
def test_cut_transpose_conv_output_size(tmp_path, capsys, padding):
    _, x, const, add, files = small_graph(tmp_path, (1, 8, 1, 1))
    size = 16 if padding == S.Padding.SAME else 19
    w = const("kernel", np.ones((1, 5, 1, 1)), S.TensorType.FLOAT32)
    y = add(B.TRANSPOSE_CONV, [const("output shape", [1, size, 1, 1]), w, x], (1, size, 1, 1),
            S.TransposeConvOptionsT(padding=padding, strideH=2, strideW=1))
    src, dst = files(y)
    data = np.arange(1, 9, dtype=np.float32).reshape(1, 8, 1, 1)
    case = tmp_path / "transposed.npz"
    np.savez(case, x=data, valid=4)
    assert try_cut(src, dst, "8=4", "--inputs", str(case)) == 1
    printed = capsys.readouterr().out
    assert "can change the values at the new edge" in printed and "FAIL" in printed
    short = answer(dst.with_suffix(".failed.tflite"), data[:, :4])[0]
    assert short.shape == (1, size - 8, 1, 1)
    assert not np.array_equal(answer(src, data)[0][:, :size - 8], short)


def test_cut_compares_a_longer_output_up_to_its_real_entries(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (1, 8, 1, 1))
    y = add(B.TRANSPOSE_CONV, [const("output shape", [1, 16, 1, 1]), const("kernel", np.ones((1, 5, 1, 1)), S.TensorType.FLOAT32), x],
            (1, 16, 1, 1), S.TransposeConvOptionsT(padding=S.Padding.SAME, strideH=2, strideW=1))
    src, dst = files(y)
    data = np.arange(1, 9, dtype=np.float32).reshape(1, 8, 1, 1)
    case = tmp_path / "transposed.npz"
    np.savez(case, x=data, valid=2)
    assert try_cut(src, dst, "8=4", "--inputs", str(case)) == 0
    assert "PASS" in capsys.readouterr().out
    full, short = answer(src, data)[0], answer(dst, data[:, :4])[0]
    np.testing.assert_array_equal(full[:, :4], short[:, :4])
    assert not np.array_equal(full[:, :8], short)


def test_cut_pad_to_multiple_warns(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (7,))
    y = add(B.PAD, [x, const("to eight", [[0, 1]])], (8,), S.PadOptionsT())
    src, dst = files(y)
    assert try_cut(src, dst, "7=4") == 0
    assert "keeps the original padding counts" in capsys.readouterr().out
    data = np.arange(1, 8, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0], [1, 2, 3, 4, 5, 6, 7, 0])
    np.testing.assert_array_equal(answer(dst, data[:4])[0], [1, 2, 3, 4, 0])


@pytest.mark.parametrize("kind", [B.REVERSE_V2, B.CUMSUM])
def test_cut_reverse_order(tmp_path, capsys, kind):
    _, x, const, add, files = small_graph(tmp_path)
    options = S.CumsumOptionsT(reverse=True) if kind == B.CUMSUM else S.ReverseV2OptionsT()
    y = add(kind, [x, const("axis", 0 if kind == B.CUMSUM else [0])], (8,), options)
    src, dst = files(y)
    data = np.arange(1, 9, dtype=np.float32)
    assert try_cut(src, dst) == 2 and not dst.exists()
    assert "reads from the end of the shortened axis" in capsys.readouterr().err
    assert answer(src, data)[0][0] == (36 if kind == B.CUMSUM else 8)


def test_cut_one_hot_leaves_equal_depth_alone(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, dtype=INT)
    y = add(B.ONE_HOT, [x, const("depth", 8), const("on", 1, S.TensorType.FLOAT32),
                        const("off", 0, S.TensorType.FLOAT32)], (8, 8), S.OneHotOptionsT(axis=0))
    src, dst = files(y)
    data = np.array([7, 3, 2, 0, 7, 1, 0, 7], np.int32)
    assert try_cut(src, dst) == 0
    np.testing.assert_array_equal(answer(src, data)[0][:, :4], answer(dst, data[:4])[0])


def test_cut_refuses_to_crop_a_table_on_a_folded_inner_axis(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (2, 8))
    folded = add(B.RESHAPE, [x, const("flat", [16])], (16,), S.ReshapeOptionsT())
    table = const("positions", np.arange(16), S.TensorType.FLOAT32)
    combined = add(B.ADD, [folded, table], (16,), S.AddOptionsT())
    y = add(B.RESHAPE, [combined, const("restore", [2, 8])], (2, 8), S.ReshapeOptionsT())
    src, dst = files(y)
    np.testing.assert_array_equal(answer(src, np.zeros((2, 8), np.float32))[0][:, :4], [[0, 1, 2, 3], [8, 9, 10, 11]])
    assert try_cut(src, dst) == 2 and not dst.exists()
    assert "would cut the wrong entries of a folded table" in capsys.readouterr().err


def test_cut_case_valid_is_checked_against_the_shortened_axis(tmp_path, capsys):
    _, x, _, _, files = small_graph(tmp_path, (8, 12))
    src, dst = files(x)
    path = tmp_path / "case.npz"
    np.savez(path, x=np.zeros((8, 12), dtype=np.float32), valid=5)
    assert try_cut(src, dst, "8=4", "--inputs", str(path)) == 2
    assert "has 5 real entries" in capsys.readouterr().err


def test_cut_leaves_an_independent_broadcast_at_its_original_size(tmp_path):
    f, x, const, add, files = small_graph(tmp_path)
    y = add(B.BROADCAST_TO, [const("one", 1, S.TensorType.FLOAT32), const("size", [8])],
            (8,), S.BroadcastToOptionsT())
    f.model.operatorCodes[-1].version = 2
    src, dst = files(x, y)
    assert try_cut(src, dst) == 0
    data = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(answer(dst, data[:4])[1], answer(src, data)[1])


def test_cut_refuses_strided_slice_counting_back_from_the_end(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    y = add(B.STRIDED_SLICE, [x, const("begin", [-2]), const("end", [0]), const("step", [1])],
            (2,), S.StridedSliceOptionsT(endMask=1))
    src, dst = files(y)
    np.testing.assert_array_equal(answer(src, np.arange(8, dtype=np.float32))[0], [6, 7])
    assert try_cut(src, dst) == 2 and not dst.exists()
    assert "starts at the end of the shortened axis" in capsys.readouterr().err


def test_cut_forward_cumsum_keeps_the_prefix(tmp_path):
    _, x, const, add, files = small_graph(tmp_path)
    y = add(B.CUMSUM, [x, const("axis", 0)], (8,), S.CumsumOptionsT())
    src, dst = files(y)
    assert try_cut(src, dst) == 0
    data = np.arange(1, 9, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0][:4], answer(dst, data[:4])[0])


@pytest.mark.parametrize("shared,attrs,fine", [
    (True, {}, False), (False, {"shape": [8]}, False), (False, {"n": {"length": 16}}, False),
    (False, {"epsilon": 1e-6, "max_timescale": 8.0, "flag": True, "sub_type": 1, "mode": "same"}, True), (False, {"heads": [3, 4]}, True),
])
def test_cut_composite_shape_attributes_and_shared_decompositions(tmp_path, capsys, shared, attrs, fine):
    from flatbuffers import flexbuffers

    f, x, const, add, files = small_graph(tmp_path)
    body = Builder()
    body.model = f.model
    a, b = [body.tensor(tag, (8,)) for tag in ("input", "negated")]
    body.op(B.NEG, [a], b)
    body.graph.inputs, body.graph.outputs = [a], [b]
    f.model.subgraphs.append(body.graph)

    def composite(i):
        y = add(B.STABLEHLO_COMPOSITE, [i], (8,))
        op = f.graph.operators[-1]
        op.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
        attributes = list(flexbuffers.Dumps(attrs))
        op.builtinOptions2 = S.StableHLOCompositeOptionsT(
            name=b"example.neg", decompositionSubgraphIndex=1, compositeAttributes=attributes
        )
        return y

    outputs = [composite(x)]
    if shared:
        outputs.append(composite(const("other input", np.arange(8), S.TensorType.FLOAT32)))
    src, dst = files(*outputs)
    data = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0], -data)
    if fine:
        assert try_cut(src, dst) == 0
        np.testing.assert_array_equal(answer(dst, data[:4])[0], -data[:4])
        return
    assert try_cut(src, dst) == 2 and not dst.exists()
    message = "shares its decomposition" if shared else "composite attributes that may hold a fixed shape"
    assert message in capsys.readouterr().err


def test_cut_refuses_while_with_length_in_its_body(tmp_path, capsys):
    from faster_tflite.model import append_buffer, operation

    f, x, const, _, files = small_graph(tmp_path)
    boolean = S.TensorType.BOOL
    start = f.tensor("start", (), boolean, np.array(True))
    y, done = f.tensor("y", (8,)), f.tensor("done", (), boolean)
    axis = f.graph.tensors[const("axis", [0])].buffer
    stop = append_buffer(f.model, np.array(False))
    cond, body = Builder(), Builder()
    for sub in (cond, body):
        sub.model = f.model
        sub.graph.inputs = [sub.tensor("x", (8,)), sub.tensor("flag", (), boolean)]
        f.model.subgraphs.append(sub.graph)
    cond.graph.outputs = [cond.graph.inputs[1]]
    rev = body.tensor("reverse", (8,))
    body_axis, body_stop = body.tensor("axis", (1,), INT), body.tensor("stop", (), boolean)
    body.graph.tensors[body_axis].buffer, body.graph.tensors[body_stop].buffer = axis, stop
    body.op(B.REVERSE_V2, [body.graph.inputs[0], body_axis], rev, S.ReverseV2OptionsT())
    body.graph.outputs = [rev, body_stop]
    f.graph.operators.append(operation(f.model, B.WHILE, [x, start], [y, done],
                                       S.WhileOptionsT(condSubgraphIndex=1, bodySubgraphIndex=2)))
    src, dst = files(y)
    data = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0], data[::-1])
    assert try_cut(src, dst) == 2 and not dst.exists()
    assert "loop whose body this command cannot shorten" in capsys.readouterr().err


def test_cut_warns_when_padding_replaces_a_lookahead_value(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    shifted = add(B.STRIDED_SLICE, [x, const("begin", [1]), const("end", [0]), const("step", [1])],
                  (7,), S.StridedSliceOptionsT(endMask=1))
    y = add(B.PAD, [shifted, const("right pad", [[0, 1]])], (8,), S.PadOptionsT())
    src, dst = files(y)
    values = np.arange(1, 9, dtype=np.float32)
    case = tmp_path / "embedded-pad.npz"
    np.savez(case, x=values, valid=4)
    assert try_cut(src, dst, "8=4", "--inputs", str(case)) == 1
    printed = capsys.readouterr().out
    assert "keeps the original padding counts" in printed and "FAIL" in printed
    np.testing.assert_array_equal(answer(src, values)[0][:4], [2, 3, 4, 5])
    np.testing.assert_array_equal(answer(dst.with_suffix(".failed.tflite"), values[:4])[0], [2, 3, 4, 0])


def test_cut_warns_when_gather_nd_uses_a_shortened_axis(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    index = add(B.ARG_MAX, [x, const("axis", 0)], (), S.ArgMaxOptionsT(outputType=INT), dtype=INT)
    coords = add(B.RESHAPE, [index, const("coordinate shape", [1, 1])], (1, 1), S.ReshapeOptionsT(), dtype=INT)
    y = add(B.GATHER_ND, [x, coords], (1,), S.GatherNdOptionsT())
    src, dst = files(y)
    assert try_cut(src, dst) == 0
    assert "uses indices into a shortened axis" in capsys.readouterr().out
    data = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0], [7])
    np.testing.assert_array_equal(answer(dst, data[:4])[0], [3])


@pytest.mark.parametrize("kind", [B.TILE, B.CONCATENATION])
def test_cut_warns_when_shortening_moves_later_pieces(tmp_path, capsys, kind):
    _, x, const, add, files = small_graph(tmp_path)
    if kind == B.TILE:
        y = add(kind, [x, const("repeats", [2])], (16,), S.TileOptionsT())
    else:
        y = add(kind, [x, x], (16,), S.ConcatenationOptionsT(axis=0))
    src, dst = files(y)
    assert try_cut(src, dst) == 0
    assert "can move" in capsys.readouterr().out
    data = np.arange(8, dtype=np.float32)
    assert answer(src, data)[0][4] == 4
    assert answer(dst, data[:4])[0][4] == 0


def test_cut_refuses_to_move_the_start_of_a_split(tmp_path, capsys):
    from faster_tflite.model import operation

    f, x, const, _, files = small_graph(tmp_path)
    outputs = [f.tensor(f"piece {i}", (4,)) for i in range(2)]
    f.graph.operators.append(operation(f.model, B.SPLIT, [const("axis", 0), x], outputs,
                                       S.SplitOptionsT(numSplits=2)))
    src, dst = files(*outputs)
    np.testing.assert_array_equal(answer(src, np.arange(8, dtype=np.float32))[1], [4, 5, 6, 7])
    assert try_cut(src, dst) == 2 and not dst.exists()
    assert "would move the start of later pieces" in capsys.readouterr().err


def test_cut_refuses_to_move_a_dynamic_update(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    y = add(B.DYNAMIC_UPDATE_SLICE, [x, const("update", [90, 91], S.TensorType.FLOAT32),
                                   const("start", [6])], (8,), S.DynamicUpdateSliceOptionsT())
    src, dst = files(y)
    data = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0], [0, 1, 2, 3, 4, 5, 90, 91])
    assert try_cut(src, dst) == 2 and not dst.exists()
    assert "DYNAMIC_UPDATE_SLICE" in capsys.readouterr().err


def test_cut_refuses_a_rounded_resize_ratio(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (1, 8, 1, 1))
    y = add(B.RESIZE_NEAREST_NEIGHBOR, [x, const("target", [3, 1])], (1, 3, 1, 1),
            S.ResizeNearestNeighborOptionsT(halfPixelCenters=True))
    src, dst = files(y)
    data = np.arange(8, dtype=np.float32).reshape(1, 8, 1, 1)
    assert answer(src, data)[0][0, 0, 0, 0] == 1
    assert try_cut(src, dst, "8=5") == 2 and not dst.exists()
    assert "would change the positions it samples" in capsys.readouterr().err


def test_cut_reaches_a_table_that_the_caller_hands_to_a_composite(tmp_path):
    from flatbuffers import flexbuffers

    f, x, const, add, files = small_graph(tmp_path)
    body = Builder()
    body.model = f.model
    a, b, c = [body.tensor(tag, (8,)) for tag in ("value", "positions", "sum")]
    body.op(B.ADD, [a, b], c, S.AddOptionsT())
    body.graph.inputs, body.graph.outputs = [a, b], [c]
    f.model.subgraphs.append(body.graph)
    positions = const("positions", 10 * np.arange(8), S.TensorType.FLOAT32)
    y = add(B.STABLEHLO_COMPOSITE, [x, positions], (8,))
    op = f.graph.operators[-1]
    op.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
    op.builtinOptions2 = S.StableHLOCompositeOptionsT(name=b"example.shift", decompositionSubgraphIndex=1,
                                                       compositeAttributes=list(flexbuffers.Dumps({})))
    last = add(B.SLICE, [positions, const("begin", [7]), const("size", [1])], (1,), S.SliceOptionsT())
    src, dst = files(y, last)  # another reader still sees the whole table
    data = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(answer(src, data)[0], 11 * data)
    assert try_cut(src, dst) == 0
    short, tail = answer(dst, data[:4])
    np.testing.assert_array_equal(short, 11 * data[:4])
    np.testing.assert_array_equal(tail, [70])


@pytest.mark.parametrize("flip", [False, True])
def test_cut_product_of_a_folded_axis_joins_a_folded_table(tmp_path, flip):
    # three heads folded into the rows of a product, then joined with a table that was folded the same way
    _, x, const, add, files = small_graph(tmp_path, (3, 8, 2))
    one = add(B.SLICE, [x, const("begin", [0, 0, 0]), const("size", [1, 8, 2])], (1, 8, 2), S.SliceOptionsT())
    keys = add(B.RESHAPE, [one, const("keys", [8, 2])], (8, 2), S.ReshapeOptionsT(newShape=[8, 2]))
    rows = add(B.RESHAPE, [x, const("rows", [24, 2])], (24, 2), S.ReshapeOptionsT(newShape=[24, 2]))
    if flip:
        rows = add(B.TRANSPOSE, [rows, const("turn", [1, 0])], (2, 24), S.TransposeOptionsT())
    score = add(B.BATCH_MATMUL, [rows, keys], (24, 8), S.BatchMatMulOptionsT(adjX=flip, adjY=True))
    mask = add(B.BATCH_MATMUL, [x, one], (3, 8, 8), S.BatchMatMulOptionsT(adjY=True))
    mask = add(B.RESHAPE, [mask, const("fold", [24, 8])], (24, 8), S.ReshapeOptionsT(newShape=[24, 8]))
    y = add(B.ADD, [score, mask], (24, 8), S.AddOptionsT())
    y = add(B.SOFTMAX, [add(B.MUL, [y, const("mild", 0.01, S.TensorType.FLOAT32)], (24, 8), S.MulOptionsT())], (24, 8), S.SoftmaxOptionsT(beta=1.0))
    y = add(B.RESHAPE, [y, const("unfold", [3, 8, 8])], (3, 8, 8), S.ReshapeOptionsT(newShape=[3, 8, 8]))
    src, dst = files(y)
    data = np.random.default_rng(3).normal(size=(3, 8, 2)).astype(np.float32)
    assert try_cut(src, dst) == 0
    short, full = answer(dst, data[:, :4])[0], answer(src, data)[0][:, :4, :4]
    np.testing.assert_allclose(short, full / full.sum(-1, keepdims=True), rtol=1e-5)


def test_cut_drops_graphs_that_no_signature_reaches(tmp_path):
    source, short = attention(tmp_path / "full.tflite"), tmp_path / "short.tflite"
    full = Model(source)
    full.model.subgraphs.insert(0, deepcopy(full.model.subgraphs[0]))  # a graph of another length, no longer declared
    full.model.signatureDefs[0].subgraphIndex = 1
    crowded = tmp_path / "crowded.tflite"
    write_verified(crowded, full.model, full.archive())
    assert main(["cut", str(crowded), str(short), "16=6"]) == 0
    result = Model(short)
    assert len(result.model.subgraphs) == 1 and result.signatures["main"].graph == 0
    assert shape(result.model.subgraphs[0].tensors[result.signatures["main"].inputs["x"]]) == (1, 6, 8)


def test_cut_position_lookup_keeps_vocabulary(tmp_path):
    f = Builder()
    x = f.tensor("x", (8, 3))
    start = f.tensor("start", (1,), INT)
    offsets = f.tensor("offsets", (8,), INT, np.arange(8, dtype="<i4"))
    ids = f.tensor("ids", (8,), INT)
    table = f.tensor("table", (16, 3), data=np.arange(48, dtype="<f4"))
    pos = f.tensor("pos", (8, 3))
    y = f.tensor("y", (8, 3))
    f.op(B.ADD, [start, offsets], ids, S.AddOptionsT())
    f.op(B.EMBEDDING_LOOKUP, [ids, table], pos)
    f.op(B.ADD, [x, pos], y, S.AddOptionsT())
    f.graph.inputs, f.graph.outputs = [x, start], [y]
    src, dst = f.save(tmp_path / "full.tflite"), tmp_path / "short.tflite"
    probe = tmp_path / "case.npz"
    np.savez(probe, x=np.ones((8, 3), np.float32), start=np.array([8], np.int32), valid=3)
    assert main(["cut", str(src), str(dst), "8=3", "--inputs", str(probe)]) == 0
    g = Model(dst).model.subgraphs[0]
    assert shape(g.tensors[table]) == (16, 3)
    assert shape(g.tensors[g.operators[1].inputs[0]]) == (3,)


def test_add_forms_simultaneous_shared(tmp_path):
    from faster_tflite.cut import add_forms
    from faster_tflite.model import Error
    from faster_tflite.runtime import CpuRunner
    f = Builder()
    x = f.tensor("x", (8, 4, 2))
    bias = f.tensor("bias", (2,), data=np.array([0.5, 1.5], np.float32))
    y = f.tensor("y", (8, 4, 2))
    f.op(B.ADD, [x, bias], y, S.AddOptionsT())
    f.graph.inputs, f.graph.outputs = [x], [y]
    src = Model(f.save(tmp_path / "full.tflite"))
    add_forms(src, {"both": ("main", {8: 4, 4: 1}), "rows": ("main", {8: 3})})
    result = write_verified(tmp_path / "joined.tflite", src.model)
    assert len({g.tensors[bias].buffer for g in result.model.subgraphs}) == 1
    for key, dims in [("main", (8, 4, 2)), ("both", (4, 1, 2)), ("rows", (3, 4, 2))]:
        values = np.ones(dims, np.float32)
        runner = CpuRunner(result, result.signatures[key])
        assert shape(result.model.subgraphs[runner.signature.graph].tensors[x]) == dims
        np.testing.assert_array_equal(runner.call({"x": values})["y"], values + [0.5, 1.5])
    with pytest.raises(Error, match="unique"):
        add_forms(src, {"rows": ("main", {8: 2})})
    with pytest.raises(Error, match="between"):
        add_forms(src, {"larger": ("main", {8: 9})})
def test_cut_constant_update_inside_prefix(tmp_path):
    _, x, const, add, files = small_graph(tmp_path)
    y = add(B.DYNAMIC_UPDATE_SLICE, [x, const('values', [4,5], S.TensorType.FLOAT32),
                                   const('start',[2])], (8,), S.DynamicUpdateSliceOptionsT())
    src, dst = files(y)
    assert try_cut(src,dst) == 0
    np.testing.assert_array_equal(answer(dst,np.arange(4,dtype=np.float32))[0], [0,1,4,5])


def test_cut_dynamic_start_and_update(tmp_path):
    from faster_tflite.cut import variants
    from faster_tflite.runtime import CpuRunner
    f, x, const, add, files = small_graph(tmp_path)
    start = f.tensor("start", (1,), INT)
    patch = f.tensor("patch", (4,))
    f.graph.inputs = [x, start, patch]
    y = add(B.DYNAMIC_UPDATE_SLICE, [x, patch, start], (8,), S.DynamicUpdateSliceOptionsT())
    src, dst = files(y)
    notes = variants(src,dst,{"small":("main",[(4,2),(8,4)]),"full":("main",[])}, verify=False)
    assert any("start coordinates" in msg for msg in notes['small'])
    m=Model(dst)
    for k,n in [('small',4),('full',8)]:
        r = CpuRunner(m,m.signatures[k])
        result, = r.call(dict(x=np.zeros(n,np.float32),patch=np.ones(n//2,np.float32),
                              start=np.array([1],np.int32))).values()
        expected = np.zeros(n)
        expected[1:1+n//2] = 1
        np.testing.assert_array_equal(result, expected)


def test_cut_too_large_update(tmp_path):
    _, x, const, add, files = small_graph(tmp_path)
    y = add(B.DYNAMIC_UPDATE_SLICE, [x, const("patch", np.ones(5), S.TensorType.FLOAT32),
                                    const("start", [0])], (8,), S.DynamicUpdateSliceOptionsT())
    src, dst = files(y)
    assert try_cut(src,dst) == 2 and not dst.exists()


def test_cut_folded_ids_and_last_position(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, (2,8), INT)
    ids = add(B.RESHAPE,[x,const("flat",[16])],(16,),S.ReshapeOptionsT(),INT)
    table = const("emb",np.arange(12).reshape(6,2),S.TensorType.FLOAT32)
    lookup = add(B.EMBEDDING_LOOKUP,[ids,table],(16,2))
    seq = add(B.RESHAPE,[lookup,const("restore",[2,8,2])],(2,8,2),S.ReshapeOptionsT())
    y = add(B.SLICE,[seq,const("begin",[0,7,0]),const("size",[2,1,2])],(2,1,2),S.SliceOptionsT())
    src,dst=files(y)
    from faster_tflite.cut import cut
    notes = cut(src,dst,8,4)["notes"]
    assert any("new last entry" in n for n in notes)
    data = np.arange(8,dtype=np.int32).reshape(2,4)%6
    np.testing.assert_array_equal(answer(dst,data)[0], [[[6,7]],[[2,3]]])


def test_cut_repeated_folded_rows_and_columns(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, (2,8,8))
    folded = add(B.RESHAPE,[x,const("flat",[16,8])],(16,8),S.ReshapeOptionsT())
    mask = const("mask",np.tile(np.arange(64).reshape(8,8),(2,1)),S.TensorType.FLOAT32)
    combined = add(B.ADD,[folded,mask],(16,8),S.AddOptionsT())
    y = add(B.RESHAPE,[combined,const("restore",[2,8,8])],(2,8,8),S.ReshapeOptionsT())
    src,dst=files(y)
    from faster_tflite.cut import cut
    cut(src,dst,8,4,axes={'x':[1,2]})
    a = np.arange(128,dtype=np.float32).reshape(2,8,8)
    np.testing.assert_array_equal(answer(dst,a[:,:4,:4])[0],answer(src,a)[0][:,:4,:4])


def test_split_sequence(tmp_path):
    from faster_tflite.cut import split_sequence
    from faster_tflite.runtime import CpuRunner
    _, x, const, add, files = small_graph(tmp_path)
    h = add(B.NEG,[x],(8,))
    z = add(B.SQUARE,[h],(8,))
    y = add(B.ADD,[h,z],(8,),S.AddOptionsT())
    src,dst=files(y)
    with pytest.raises(ValueError,match='live intermediate'):
        split_sequence(src,dst,z,0,4)
    split_sequence(src,dst,h,0,4)
    m=Model(dst)
    a=np.arange(8,dtype=np.float32)
    features=CpuRunner(m,m.signatures['front']).call({'x':a})['features']
    result,=CpuRunner(m,m.signatures['back']).call({'features':features[2:6]}).values()
    np.testing.assert_array_equal(result,answer(src,a)[0][2:6])

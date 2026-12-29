"""The comparison that `cut` makes by itself, without cases from the user."""

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.cli import main
from faster_tflite.model import Model
from faster_tflite.probe import HIDDEN, index_ranges, random_cases

from test_cut import LENGTH, attention, small_graph
from test_tool import Builder

B, T = S.BuiltinOperator, S.TensorType


def names(folder):
    return sorted(path.name for path in folder.iterdir())


def test_an_additive_mask_is_found_by_trying_both_kinds(tmp_path, capsys):
    source = attention(tmp_path / "full.tflite")
    assert main(["cut", str(source), str(tmp_path / "short.tflite"), f"{LENGTH}=6"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("PASS") == 2 and "FAIL" not in printed and "agree on random inputs" in printed
    assert "6 real entries" in printed and "4 real entries" in printed
    assert names(tmp_path) == ["full.tflite", "short.tflite"]


def test_a_form_that_random_inputs_do_not_settle_keeps_that_in_its_name(tmp_path, capsys):
    source = attention(tmp_path / "full.tflite", pooled=B.MEAN)
    target = tmp_path / "short.tflite"
    assert main(["cut", str(source), str(target), f"{LENGTH}=6"]) == 1
    printed = capsys.readouterr().out
    assert "FAIL" in printed and "Wrote short.unchecked.tflite" in printed and "--inputs" in printed
    assert names(tmp_path) == ["full.tflite", "short.unchecked.tflite"]
    assert main(["cut", str(source), str(target), f"{LENGTH}=6"]) == 2  # nothing is overwritten
    assert "short.unchecked.tflite already exists" in capsys.readouterr().err


def test_a_form_that_fails_on_real_cases_keeps_that_in_its_name(tmp_path, capsys):
    source, case = attention(tmp_path / "full.tflite", pooled=B.MEAN), tmp_path / "case.npz"
    mask = np.where(np.arange(LENGTH) < 5, 0, -1e4).astype(np.float32).reshape(1, 1, 1, -1)
    np.savez(case, x=np.ones((1, LENGTH, 8), np.float32), mask=mask, valid=5)
    assert main(["cut", str(source), str(tmp_path / "short.tflite"), f"{LENGTH}=6", "--inputs", str(case)]) == 1
    assert "Keep the full length" in capsys.readouterr().out
    assert names(tmp_path) == ["case.npz", "full.tflite", "short.failed.tflite"]


def test_a_comparison_that_cannot_run_leaves_no_file(tmp_path, capsys):
    source, case = attention(tmp_path / "full.tflite"), tmp_path / "case.npz"
    np.savez(case, x=np.ones((1, LENGTH, 8), np.float32), mask=np.zeros((1, 1, 1, LENGTH), np.float32), valid=9)
    assert main(["cut", str(source), str(tmp_path / "short.tflite"), f"{LENGTH}=6", "--inputs", str(case)]) == 2
    assert "9 real entries" in capsys.readouterr().err
    assert names(tmp_path) == ["case.npz", "full.tflite"]


def test_answers_that_never_change_settle_nothing(tmp_path, capsys):
    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(B.ZEROS_LIKE, [x], (8,)))
    assert main(["cut", str(src), str(dst), "8=4"]) == 1
    assert "did not show that its answers are right" in capsys.readouterr().out and not dst.exists()


@pytest.mark.parametrize("kind", [T.INT32, T.FLOAT32])
def test_token_numbers_stay_inside_the_table_they_index(tmp_path, kind):
    fixture = Builder()
    x = fixture.tensor("tokens", (1, 8), kind)
    whole = fixture.tensor("whole", (1, 8), T.INT32)
    fixture.graph.inputs = [x]
    fixture.op(B.CAST, [x], whole, S.CastOptionsT(inDataType=kind, outDataType=T.INT32))
    table = fixture.tensor("table", (5, 3), data=np.arange(15, dtype=np.float32).reshape(5, 3))
    y = fixture.tensor("y", (1, 8, 3))
    fixture.op(B.GATHER, [table, whole], y, S.GatherOptionsT(axis=0))
    fixture.graph.outputs = [y]
    source = Model(fixture.save(tmp_path / "full.tflite"))
    assert index_ranges(source.model, source.model.subgraphs[0]) == ({x: 5}, set())
    signature = source.signatures["main"]
    full, part = (case.values["tokens"] for case in random_cases(source, signature, {x: {1}}, (8, 6)))
    assert set(full.flat) <= {1, 2, 3, 4} and len(set(full.flat)) > 1
    assert (part[0, :6] >= 1).all() and not part[0, 6:].any()
    assert main(["cut", str(source.path), str(tmp_path / "short.tflite"), "8=4"]) == 0


def test_a_clamped_token_number_is_still_bounded_by_its_table(tmp_path):
    fixture = Builder()
    x, zero = fixture.tensor("tokens", (1, 8), T.INT32), fixture.tensor("zero", (), T.INT32, np.zeros((), np.int32))
    clamped = fixture.tensor("clamped", (1, 8), T.INT32)
    fixture.graph.inputs = [x]
    fixture.op(B.MAXIMUM, [x, zero], clamped, S.MaximumMinimumOptionsT())
    table = fixture.tensor("table", (5, 3), data=np.arange(15, dtype=np.float32).reshape(5, 3))
    y = fixture.tensor("y", (1, 8, 3))
    fixture.op(B.GATHER, [table, clamped], y, S.GatherOptionsT(axis=0))
    fixture.graph.outputs = [y]
    source = Model(fixture.save(tmp_path / "full.tflite"))
    assert index_ranges(source.model, source.model.subgraphs[0]) == ({x: 5}, set())
    assert main(["cut", str(source.path), str(tmp_path / "short.tflite"), "8=4"]) == 0


def test_an_index_that_counts_back_from_the_end_is_bounded_by_its_table(tmp_path):
    fixture = Builder()
    x = fixture.tensor("tokens", (1, 8), T.INT32)
    zero, size = (fixture.tensor(str(v), (), T.INT32, np.array(v, np.int32)) for v in (0, 5))
    below = fixture.tensor("below", (1, 8), T.BOOL)
    above, whole = (fixture.tensor(label, (1, 8), T.INT32) for label in ("above", "whole"))
    table = fixture.tensor("table", (5, 3), data=np.arange(15, dtype=np.float32).reshape(5, 3))
    y = fixture.tensor("y", (1, 8, 3))
    fixture.graph.inputs, fixture.graph.outputs = [x], [y]
    fixture.op(B.LESS, [x, zero], below)
    fixture.op(B.ADD, [x, size], above, S.AddOptionsT())
    fixture.op(B.SELECT_V2, [below, above, x], whole)
    fixture.op(B.GATHER, [table, whole], y, S.GatherOptionsT(axis=0))
    source = Model(fixture.save(tmp_path / "full.tflite"))
    assert index_ranges(source.model, source.model.subgraphs[0]) == ({x: 5}, set())
    assert main(["cut", str(source.path), str(tmp_path / "short.tflite"), "8=4"]) == 0


@pytest.mark.parametrize("rows, width", [(2, 8), (1, 8), (4, 1)])
def test_a_small_table_beside_the_tokens_does_not_leave_the_check_open(tmp_path, rows, width):
    fixture = Builder()  # like token_type_ids in BERT, a single speaker or a language
    ids, kind = fixture.tensor("tokens", (1, 8), T.INT32), fixture.tensor("token_type_ids", (1, width), T.INT32)
    words = fixture.tensor("words", (50, 3), data=np.arange(1, 151, dtype=np.float32).reshape(50, 3))
    kinds = fixture.tensor("kinds", (rows, 3), data=np.arange(1, 3 * rows + 1, dtype=np.float32).reshape(rows, 3) * 100)
    a, b, y = fixture.tensor("a", (1, 8, 3)), fixture.tensor("b", (1, width, 3)), fixture.tensor("y", (1, 8, 3))
    fixture.graph.inputs, fixture.graph.outputs = [ids, kind], [y]
    fixture.op(B.GATHER, [words, ids], a, S.GatherOptionsT(axis=0))
    fixture.op(B.GATHER, [kinds, kind], b, S.GatherOptionsT(axis=0))
    fixture.op(B.ADD, [a, b], y, S.AddOptionsT())
    source = fixture.save(tmp_path / "full.tflite")
    assert main(["cut", str(source), str(tmp_path / "short.tflite"), "8=4"]) == 0
    assert main(["cpu16", str(source), str(tmp_path / "half.tflite")]) == 0

def test_random_numbers_do_not_hide_padding_or_a_second_axis(tmp_path, capsys):
    for case in ("one row beside two", "two rows", "a wrapped index of two rows"):
        folder = tmp_path / case.replace(" ", "-")
        folder.mkdir()
        dims, nd = (8,), case.startswith("one")
        fixture, x, const, add, files = small_graph(folder, (8, 2) if nd else dims, T.INT32)
        index = x
        if case.startswith("a wrapped"):
            below = add(B.LESS, [x, const("zero", 0)], dims, dtype=T.BOOL)
            above = add(B.ADD, [x, const("rows", 2)], dims, S.AddOptionsT(), T.INT32)
            index = add(B.SELECT_V2, [below, above, x], dims, dtype=T.INT32)
        table = const("table", [[0, 1e5]] if nd else [0, 1e5], T.FLOAT32)
        read = add(B.GATHER_ND if nd else B.GATHER, [table, index], dims, S.GatherNdOptionsT() if nd else S.GatherOptionsT())
        fixture.graph.inputs.append(z := fixture.tensor("z", ()))
        least = add(B.REDUCE_MIN, [read, const("axis", [0])], (), S.ReducerOptionsT())  # sees the padding too
        src, dst = files(add(B.ADD, [z, least], (), S.AddOptionsT()))
        code, printed = main(["cut", str(src), str(dst), "8=4"]), capsys.readouterr().out
        # With three real entries both forms see a zero of the padding, with four only the long one does.
        assert code == 1 and not dst.exists() if nd else code == 0 and "USE IT UP TO 3 REAL" in printed
        assert main(["cpu16", str(src), str(folder / "half.tflite")]) != 0  # 100,000 does not fit 16 bits


def test_a_branch_from_another_input_stays_unbounded(tmp_path):
    fixture, x, const, add, files = small_graph(tmp_path, (8,), T.INT32)
    chosen = const("chosen", [-1, 0] * 4)
    below = add(B.LESS, [chosen, const("zero", 0)], (8,), dtype=T.BOOL)
    index = add(B.SELECT_V2, [below, x, chosen], (8,), dtype=T.INT32)
    src, _ = files(add(B.GATHER, [const("table", [42], T.FLOAT32), index], (8,), S.GatherOptionsT()))
    source = Model(src)
    assert x in index_ranges(source.model, source.model.subgraphs[0])[1]

@pytest.mark.parametrize("name, value", [("n_valid", 6), ("valid_frames", 6), ("input_lengths", 6), ("speaker", 0)])
def test_the_number_of_real_entries_goes_to_the_input_named_for_it(tmp_path, name, value):
    fixture = Builder()
    x, n = fixture.tensor("x", (1, 8)), fixture.tensor(name, (1,), T.INT32)
    y, m = fixture.tensor("y", (1, 8)), fixture.tensor("m", (1,), T.INT32)
    fixture.graph.inputs, fixture.graph.outputs = [x, n], [y, m]
    fixture.op(B.NEG, [x], y)
    fixture.op(B.NEG, [n], m)
    source = Model(fixture.save(tmp_path / "full.tflite"))
    assert random_cases(source, source.signatures["main"], {x: {1}}, (6,))[0].values[name].tolist() == [value]


def test_only_an_input_beside_the_data_is_taken_for_a_mask(tmp_path):
    source = Model(attention(tmp_path / "full.tflite"))
    signature = source.signatures["main"]
    x, mask = signature.inputs["x"], signature.inputs["mask"]
    moved = {x: {1}, mask: {3}}
    times = random_cases(source, signature, moved, (4,))[0].values
    plus = random_cases(source, signature, moved, (4,), additive=True)[0].values
    assert times["mask"].flat[:6].tolist() == [1, 1, 1, 1, 0, 0] and plus["mask"].flat[:6].tolist() == [0, 0, 0, 0, HIDDEN, HIDDEN]
    assert np.array_equal(times["x"], plus["x"]) and times["x"][0, :4].std() > 0 and not times["x"][0, 4:].any()
    _, wave, _, add, files = small_graph(tmp_path)  # a waveform is data although it holds nothing but the length
    sound = Model(files(add(B.NEG, [wave], (8,)))[0])
    values = random_cases(sound, sound.signatures["main"], {wave: {0}}, (8,))[0].values
    assert values["x"].std() > 0


def test_check_and_time_run_without_cases(tmp_path, capsys):
    source, half = attention(tmp_path / "full.tflite"), tmp_path / "half.tflite"
    report = tmp_path / "time.json"
    assert main(["half", str(source), str(half)]) == 0
    assert main(["check", str(source), str(half), "--min-db", "40"]) == 0
    assert "Random inputs." in capsys.readouterr().out
    assert main(["time", str(source), str(half), "--rounds", "2", "--output", str(report)]) == 0
    assert '"random inputs"' in report.read_text()
    assert report.stat().st_mode == half.stat().st_mode


def test_a_written_file_can_be_read_like_any_other(tmp_path):
    source, half, plain = attention(tmp_path / "full.tflite"), tmp_path / "half.tflite", tmp_path / "plain"
    plain.touch()
    assert main(["half", str(source), str(half)]) == 0
    assert half.stat().st_mode == plain.stat().st_mode


@pytest.mark.parametrize("ahead", [1, 2])
def test_a_model_that_looks_past_the_end_gets_its_limit(tmp_path, capsys, ahead):
    _, x, const, add, files = small_graph(tmp_path, (64,))
    later = add(B.STRIDED_SLICE, [x, const("begin", [ahead]), const("end", [0]), const("step", [1])],
                (64 - ahead,), S.StridedSliceOptionsT(endMask=1))
    shifted = add(B.PAD, [later, const("right", [[0, ahead]])], (64,), S.PadOptionsT())
    # The full form reads the padding there, which is one after EXP and not the zero of PAD.
    src, dst = files(add(B.SUB, [add(B.EXP, [shifted], (64,)), x], (64,), S.SubOptionsT()))
    assert main(["cut", str(src), str(dst), "64=32"]) == 0
    printed = capsys.readouterr().out
    assert dst.exists() and "agree on random inputs" in printed
    assert "USE IT UP TO" not in printed
    table = add(B.ADD, [x, const("ones", np.ones(64), S.TensorType.FLOAT32)], (64,), S.AddOptionsT())
    later = add(B.STRIDED_SLICE, [table, const("begin2", [ahead]), const("end2", [0]), const("step2", [1])],
                (64 - ahead,), S.StridedSliceOptionsT(endMask=1))
    src, _ = files(add(B.PAD, [later, const("right2", [[0, ahead]])], (64,), S.PadOptionsT()))
    dst = tmp_path / "limited.tflite"
    assert main(["cut", str(src), str(dst), "64=32"]) == 0
    printed = capsys.readouterr().out
    assert f"USE IT UP TO {32 - ahead} REAL ENTRIES" in printed and "FAIL" in printed and dst.exists()


def rejects_wrong_cut(src, dst, tmp_path, inputs, *axes):
    from faster_tflite.cut import compare_cut

    args = ["cut", str(src), str(dst), "8=4", *axes]
    status = main(args)
    made = dst if dst.exists() else dst.with_suffix(".unchecked.tflite")
    case = tmp_path / "ordinary.npz"
    np.savez(case, **inputs)
    assert any(row[2][0] < 60 for row in compare_cut(src, made, [case]))
    assert status == 1 and not dst.exists() and made.exists()


def test_one_moving_output_cannot_hide_another_untested_output(tmp_path):
    f, x, const, add, files = small_graph(tmp_path)
    one = const("threshold", 1, T.FLOAT32)
    excess = add(B.SUB, [x, one], (8,), S.SubOptionsT(fusedActivationFunction=S.ActivationFunctionType.RELU))
    mean = add(B.MEAN, [excess, const("axis", [0])], (), S.ReducerOptionsT(), label="mean")
    src, dst = files(x, mean)
    rejects_wrong_cut(src, dst, tmp_path, {"x": np.array([2, 3, 2, 3, 0, 0, 0, 0], np.float32)})


def test_a_literal_output_does_not_make_a_working_cut_inconclusive(tmp_path):
    _, x, const, add, files = small_graph(tmp_path)
    y = add(B.NEG, [x], (8,), label="y")
    src, dst = files(y, const("version", [3]))
    assert main(["cut", str(src), str(dst), "8=4"]) == 0


@pytest.mark.parametrize("route", ["add", "slice", "concat", "composite", "positions", "segments"])
def test_discrete_inputs_cannot_stay_at_zero(tmp_path, route):
    f, x, const, add, files = small_graph(tmp_path)
    label = {"positions": "position_ids", "segments": "segment_ids"}.get(route, "tokens")
    ids = f.tensor(label, (8,), T.INT32)
    f.graph.inputs.append(ids)
    width = 8
    if route == "add":
        ids = add(B.ADD, [ids, const("offset", 1)], (8,), S.AddOptionsT(), T.INT32)
    if route == "slice":
        ids = add(B.SLICE, [ids, const("first", [0]), const("size", [-1])], (8,), S.SliceOptionsT(), T.INT32)
    if route == "concat":
        width = 16
        ids = add(B.CONCATENATION, [ids, ids], (width,), S.ConcatenationOptionsT(axis=0), T.INT32)
    table = const("table", [0, 0, 2, 3, 4], T.FLOAT32)
    if route == "composite":
        from flatbuffers import flexbuffers

        body = Builder()
        body.model = f.model
        inner, inner_table, output = body.tensor("idx", (8,), T.INT32), body.tensor("table", (5,)), body.tensor("read", (8,))
        body.op(B.GATHER, [inner_table, inner], output, S.GatherOptionsT(axis=0))
        body.graph.inputs, body.graph.outputs = [inner, inner_table], [output]
        f.model.subgraphs.append(body.graph)
        read = add(B.STABLEHLO_COMPOSITE, [ids, table], (8,))
        op = f.graph.operators[-1]
        op.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
        op.builtinOptions2 = S.StableHLOCompositeOptionsT(name=b"example.read", decompositionSubgraphIndex=1,
                                                        compositeAttributes=list(flexbuffers.Dumps({})))
    elif route in ("positions", "segments"):
        read = add(B.CAST, [ids], (8,), S.CastOptionsT(inDataType=T.INT32, outDataType=T.FLOAT32))
    else:
        read = add(B.GATHER, [table, ids], (width,), S.GatherOptionsT(axis=0))
    mean = add(B.MEAN, [read, const("axis", [0])], (), S.ReducerOptionsT(), label="mean")
    src, dst = files(x, mean)
    rejects_wrong_cut(src, dst, tmp_path, {"x": np.ones(8, np.float32),
                                         label: np.array([1, 2, 2, 3, 0, 0, 0, 0], np.int32)})


def test_a_guessed_mask_can_hide_every_value_of_an_output(tmp_path):
    f, x, const, add, files = small_graph(tmp_path)
    mask = f.tensor("mask", (8,))
    f.graph.inputs.append(mask)
    gate = add(B.GREATER, [mask, const("threshold", 1, T.FLOAT32)], (8,), dtype=T.BOOL)
    masked = add(B.SELECT_V2, [gate, x, const("zero", 0, T.FLOAT32)], (8,), S.SelectV2OptionsT())
    mean = add(B.MEAN, [masked, const("axis", [0])], (), S.ReducerOptionsT(), label="mean")
    src, dst = files(x, mean)
    rejects_wrong_cut(src, dst, tmp_path, {"x": np.ones(8, np.float32),
                                         "mask": np.array([2, 2, 2, 2, 0, 0, 0, 0], np.float32)})


def test_matching_random_answers_cannot_settle_a_length_sensitive_reduction(tmp_path):
    _, x, const, add, files = small_graph(tmp_path)
    excess = add(B.SUB, [x, const("threshold", 1, T.FLOAT32)], (8,),
                 S.SubOptionsT(fusedActivationFunction=S.ActivationFunctionType.RELU))
    mean = add(B.MEAN, [excess, const("axis", [0])], (), S.ReducerOptionsT())
    y = add(B.ADD, [x, mean], (8,), S.AddOptionsT(), label="y")
    src, dst = files(y)
    rejects_wrong_cut(src, dst, tmp_path, {"x": np.array([2, 3, 2, 3, 0, 0, 0, 0], np.float32)})


def test_random_check_uses_each_left_signatures_own_inputs(tmp_path):
    from faster_tflite.transforms import join

    def tokens(path, width):
        f = Builder()
        ids = f.tensor("ids", (8,), T.INT32)
        table = f.tensor("table", (width,), data=np.arange(width, dtype=np.float32))
        output = f.tensor("read", (8,))
        f.op(B.GATHER, [table, ids], output, S.GatherOptionsT(axis=0))
        f.graph.inputs, f.graph.outputs = [ids], [output]
        return f.save(path)

    a, b = tokens(tmp_path / "a.tflite", 3), tokens(tmp_path / "b.tflite", 10)
    base, candidate = tmp_path / "base.tflite", tmp_path / "candidate.tflite"
    join(base, [f"small={a}", f"large={b}"])
    join(candidate, [f"large={b}"])
    assert main(["check", str(base), str(candidate)]) == 0


def test_square_additive_attention_uses_the_key_axis(tmp_path):
    from faster_tflite.model import write_verified

    f = Model(attention(tmp_path / "original.tflite"))
    signature = f.signatures["main"]
    f.model.subgraphs[0].tensors[signature.inputs["mask"]].shape = [1, 1, LENGTH, LENGTH]
    src, dst = tmp_path / "full.tflite", tmp_path / "short.tflite"
    write_verified(src, f.model)
    assert main(["cut", str(src), str(dst), "16=6", "--axis", "x:1", "mask:2", "mask:3"]) == 0


def test_a_model_input_named_valid_is_not_case_metadata(tmp_path):
    f, _, _, add, files = small_graph(tmp_path)
    valid = f.tensor("valid", (8,))
    f.graph.inputs = [valid]
    src, dst = files(add(B.NEG, [valid], (8,)))
    assert main(["cut", str(src), str(dst), "8=4"]) == 0
    case = tmp_path / "case.npz"
    np.savez(case, valid=np.arange(8, dtype=np.float32))
    assert main(["cut", str(src), str(tmp_path / "explicit.tflite"), "8=4", "--inputs", str(case)]) == 0


def test_real_cases_can_retry_a_cut_that_was_unchecked(tmp_path):
    _, x, const, add, files = small_graph(tmp_path)
    src, dst = files(add(B.MEAN, [x, const("axis", [0])], (), S.ReducerOptionsT()))
    command = ["cut", str(src), str(dst), "8=4"]
    assert main(command) == 1
    unchecked = dst.with_suffix(".unchecked.tflite")
    original = unchecked.read_bytes()
    case = tmp_path / "case.npz"
    np.savez(case, x=np.zeros(8, np.float32))
    assert main([*command, "--inputs", str(case)]) == 0
    assert dst.exists() and unchecked.read_bytes() == original

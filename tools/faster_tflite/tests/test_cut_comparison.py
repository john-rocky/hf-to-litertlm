"""Graphs for which a careless comparison of the two forms would pass a wrong answer."""

import errno
import json

import numpy as np
from ai_edge_litert import schema_py_generated as S

from faster_tflite import model
from faster_tflite.cli import main
from faster_tflite.cut import compare_cut
from faster_tflite.model import Model
from faster_tflite.probe import random_cases

from test_cut import small_graph

B, T = S.BuiltinOperator, S.TensorType


def test_a_named_mask_does_not_turn_other_inputs_into_masks(tmp_path):
    builder, wave, _, add, files = small_graph(tmp_path)
    features = builder.tensor("features", (8, 2))
    mask = builder.tensor("attention_mask", (8,))
    builder.graph.inputs.extend([features, mask])
    gated = add(B.MUL, [wave, mask], (8,), S.MulOptionsT(), label="gated")
    src, _ = files(gated, features)
    source = Model(src)
    signature = source.signatures["main"]
    values = random_cases(source, signature, {wave: {0}, features: {0}, mask: {0}}, (4,))[0].values
    assert np.unique(values["x"][:4]).size > 1
    assert values["attention_mask"].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]


def test_an_index_named_mask_uses_the_table_bound(tmp_path):
    builder, x, const, add, files = small_graph(tmp_path)
    ids = builder.tensor("token_mask", (8,), T.INT32)
    builder.graph.inputs.append(ids)
    read = add(B.GATHER, [const("table", [2], T.FLOAT32), ids], (8,), S.GatherOptionsT(axis=0))
    source = Model(files(add(B.ADD, [read, x], (8,), S.AddOptionsT()))[0])
    values = random_cases(source, source.signatures["main"], {x: {0}, ids: {0}}, (4,))[0].values
    assert not values["token_mask"].any()  # the table has one row


def test_a_valid_input_and_metadata_follow_the_selected_names(tmp_path):
    builder, x, _, add, files = small_graph(tmp_path)
    valid = builder.tensor("valid", (8,))
    builder.graph.inputs.append(valid)
    src, dst = files(add(B.ADD, [x, valid], (8,), S.AddOptionsT()))
    command = ["cut", str(src), str(dst), "8=4"]
    case = tmp_path / "mixed.npz"
    data = np.arange(8, dtype=np.float32)
    np.savez(case, x=data, valid=data, **{"main/valid": data})
    assert main([*command, "--inputs", str(case)]) == 0
    qualified = tmp_path / "qualified.npz"
    np.savez(qualified, valid=2, **{"main/x": data, "main/valid": data})
    assert compare_cut(src, dst, [qualified])[0][2][0] == float("inf")


def test_changes_only_in_padding_do_not_show_that_an_output_was_exercised(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    zeros = add(B.EQUAL, [x, const("zero", 0, T.FLOAT32)], (8,), dtype=T.BOOL, label="zeros")
    src, dst = files(x, zeros)
    assert main(["cut", str(src), str(dst), "8=4"]) == 1
    assert "did not show" in capsys.readouterr().out


def test_gather_nd_probe_cannot_certify_a_smaller_table(tmp_path, capsys):
    builder, x, _, add, files = small_graph(tmp_path)
    ids = builder.tensor("indices", (4, 1), T.INT32)
    builder.graph.inputs.append(ids)
    read = add(B.GATHER_ND, [x, ids], (4,), S.GatherNdOptionsT(), label="read")
    src, dst = files(read)
    command = ["cut", str(src), str(dst), "8=4"]
    assert main(command) == 1
    assert not dst.exists() and dst.with_suffix(".unchecked.tflite").exists()


def test_timing_keeps_a_round_when_the_next_sync_fails(tmp_path, monkeypatch):
    _, x, _, add, files = small_graph(tmp_path)
    src, _ = files(add(B.NEG, [x], (8,)))
    dst = tmp_path / "time.json"
    real_sync = model.os.fsync
    calls = 0

    def fail_after_first_round(fd):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_sync(fd)

    monkeypatch.setattr(model.os, "fsync", fail_after_first_round)
    assert main(["time", str(src), "--rounds", "2", "--output", str(dst)]) == 2
    assert json.loads(dst.read_text())["rounds"] == 1


def test_random_check_exercises_nonzero_gather_nd_indices(tmp_path, capsys):
    def lookup(folder, table):
        folder.mkdir()
        _, ids, const, add, files = small_graph(folder, (8, 1), T.INT32)
        result = add(B.GATHER_ND, [const("table", table, T.FLOAT32), ids], (8,), S.GatherNdOptionsT())
        return files(result)[0]

    base = lookup(tmp_path / "base", [3, 5, 7, 9])
    fast = lookup(tmp_path / "fast", [3, 0, 0, 0])
    assert main(["check", str(base), str(fast)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_random_check_keeps_a_dynamic_slice_start_in_bounds(tmp_path, capsys):
    builder, x, const, add, files = small_graph(tmp_path, (2, 3))
    start = builder.tensor("start", (2,), T.INT32)
    builder.graph.inputs.append(start)
    size = const("size", [2, 3])
    src, _ = files(add(B.SLICE, [x, start, size], (2, 3), S.SliceOptionsT()))
    assert main(["check", str(src), str(src)]) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_a_partial_mask_match_does_not_hide_a_full_match(tmp_path, capsys):
    builder, x, const, add, files = small_graph(tmp_path)
    mask = builder.tensor("mask", (8,))
    builder.graph.inputs.append(mask)
    summed = add(B.SUM, [mask, const("axis", [0])], (), S.ReducerOptionsT())
    positive = add(B.GREATER, [summed, const("zero", 0, T.FLOAT32)], (), dtype=T.BOOL)
    scale = add(B.CAST, [positive], (), S.CastOptionsT(inDataType=T.BOOL, outDataType=T.FLOAT32))
    table = add(B.ADD, [x, const("ones", np.ones(8), T.FLOAT32)], (8,), S.AddOptionsT())
    later = add(B.STRIDED_SLICE, [table, const("begin", [1]), const("end", [0]), const("step", [1])],
                (7,), S.StridedSliceOptionsT(endMask=1))
    shifted = add(B.PAD, [later, const("right", [[0, 1]])], (8,), S.PadOptionsT())
    gated = add(B.MUL, [shifted, scale], (8,), S.MulOptionsT())
    y = add(B.ADD, [x, gated], (8,), S.AddOptionsT())
    src, dst = files(y)
    assert main(["cut", str(src), str(dst), "8=4"]) == 0
    printed = capsys.readouterr().out
    assert "USE IT UP TO" not in printed


def test_random_indices_fit_before_a_cast(tmp_path):
    builder, ids, const, add, files = small_graph(tmp_path, (32,), T.INT8)
    integer = add(B.CAST, [ids], (32,), S.CastOptionsT(inDataType=T.INT8, outDataType=T.INT32), T.INT32)
    read = add(B.GATHER, [const("table", np.arange(256), T.FLOAT32), integer], (32,), S.GatherOptionsT(axis=0))
    src, _ = files(read)
    assert main(["check", str(src), str(src)]) == 0

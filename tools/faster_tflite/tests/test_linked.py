"""One sequence with an input and an output at half the rate."""

import shlex
import subprocess

import numpy as np
import pytest

from faster_tflite import Buckets
from faster_tflite.accept import rate_entries
from faster_tflite.cut import fitting
from faster_tflite.model import Model, OP, TYPE, schema as S, shape, write_verified
from test_auto import run
from test_auto_checks import quick_forms
from test_cut import small_graph
from test_tool import Builder, cli


def half_rate(tmp_path, *, edge=False, other=False):
    f, x, const, add, files = small_graph(tmp_path, (16,))
    mask = f.tensor("mask", (8,))
    f.graph.inputs.append(mask)
    half = add(OP.STRIDED_SLICE, [x, const("start", [0]), const("end", [16]), const("step", [2])],
               (8,), S.StridedSliceOptionsT())
    y = add(OP.ADD, [half, mask], (8,), S.AddOptionsT())
    if edge:
        # A bias makes the missing right neighbour visible even in padding.
        biased = add(OP.ADD, [y, const("one", 1, TYPE.FLOAT32)], (8,), S.AddOptionsT())
        later = add(OP.STRIDED_SLICE, [biased, const("begin", [1]), const("end", [0]), const("stride", [1])],
                    (7,), S.StridedSliceOptionsT(endMask=1))
        shifted = add(OP.PAD, [later, const("right", [[0, 1]])], (8,), S.PadOptionsT())
        y = add(OP.ADD, [y, shifted], (8,), S.AddOptionsT())
    if other:
        aux = f.tensor("aux", (8,))
        f.graph.inputs.append(aux)
        return files(y, aux)
    return files(y)


def inputs(model, name):
    sig = model.signatures[name]
    graph = model.model.subgraphs[sig.graph]
    return {k: shape(graph.tensors[i]) for k, i in sig.inputs.items()}


@pytest.mark.parametrize("named", [False, True])
def test_each_form_has_its_own_partner(tmp_path, named, capsys):
    src, dst = half_rate(tmp_path, other=True)
    args = ["16=8,4"]
    if named:
        spec = tmp_path / "forms.json"
        spec.write_text('{"eight": {"16": 8}, "four": ["main", {"16": 4}]}')
        args = ["--forms", spec]
    assert cli("cut", src, dst, *args, "--signature", "main", "--axis", "x:0") == 0
    log = capsys.readouterr().out
    assert log.count("Also shortening") == 2
    model = Model(dst)
    for n, label in [(8, "eight"), (4, "four")]:
        assert inputs(model, label if named else str(n)) == {"x": (n,), "mask": (n//2,), "aux": (8,)}
        assert f"8={n//2} (mask:0)" in log
    if not named:
        assert Buckets(dst).pick(5) == "8"


def test_explicit_pairs_are_binding(tmp_path):
    src, dst = half_rate(tmp_path)
    assert cli("cut", src, dst, "16=8", "8=3") == 2
    assert not dst.exists()


def case_file(tmp_path, valid):
    case = tmp_path / "frames.npz"
    n = valid or 8
    np.savez(case, x=(np.arange(16) < n).astype("f"), mask=(np.arange(8)*2 < n).astype("f"),
             **({"valid": valid} if valid else {}))
    return case


@pytest.mark.parametrize("valid, status", [(6, 0), (7, 1), (None, 1)])
def test_last_half_rate_entry(tmp_path, capsys, valid, status):
    src, dst = half_rate(tmp_path, edge=True)
    assert cli("cut", src, dst, "16=8", "--inputs", case_file(tmp_path, valid)) == status
    assert dst.exists() == (status == 0)
    if not status:
        assert "USE IT UP TO 6 REAL ENTRIES" in capsys.readouterr().out


def test_auto_recomputes_partners_and_names_limits(tmp_path, quick_forms):
    src, _ = half_rate(tmp_path, edge=True)
    data, rows = run(src, "--shortest", 4, "--threads", 4, "--inputs", case_file(tmp_path, 6))
    assert rows["cut 16=8"]["limit"] == 6
    assert "8=4" not in rows["cut 16=8"]["command"]
    assert "--axis" not in rows["cut 16=8"]["command"]
    assert "cut 16=4" in rows
    model = Model(tmp_path / "out" / data["file"])
    assert inputs(model, "6") == {"x": (8,), "mask": (4,)}
    assert Buckets(model.path).pick(5) == "6"


def test_auto_random_search(tmp_path, quick_forms):
    src, _ = half_rate(tmp_path)
    data, rows = run(src, "--shortest", 4)
    model = Model(tmp_path / "out" / data["file"])
    assert set(model.signatures) == {"16", "8", "4"}
    for n in (4, 8):
        assert rows[f"cut 16={n}"]["result"] == "faster"
        assert inputs(model, str(n)) == {"x": (n,), "mask": (n//2,)}


@pytest.mark.parametrize("length, advice", [(15, "12 or 16 would fit"), (7, "4 or 8 would fit")])
def test_nearest_whole_groups_with_partner(tmp_path, capsys, length, advice):
    f, x, const, add, files = small_graph(tmp_path, (32,))
    mask = f.tensor("mask", (8, 1))
    f.graph.inputs.append(mask)
    grouped = add(OP.RESHAPE, [x, const("shape", [8, 4])], (8, 4), S.ReshapeOptionsT(newShape=[8, 4]))
    src, dst = files(add(OP.ADD, [grouped, mask], (8, 4), S.AddOptionsT()))
    assert cli("cut", src, dst, f"32={length}") == 2
    message = capsys.readouterr().err
    assert advice in message and "8=" not in message
    assert not dst.exists()


def test_hint_only_needs_the_primary_axes(tmp_path, capsys):
    f, x, const, add, files = small_graph(tmp_path, (16, 16))
    data = f.tensor("data", (16, 1))
    mask = f.tensor("mask", (8, 1))
    f.graph.inputs.extend([data, mask])
    y = add(OP.ADD, [x, data], (16, 16), S.AddOptionsT())
    half = add(OP.STRIDED_SLICE, [y, const("start", [0, 0]), const("end", [16, 16]), const("step", [2, 1])],
               (8, 16), S.StridedSliceOptionsT())
    src, dst = files(add(OP.ADD, [half, mask], (8, 16), S.AddOptionsT()))
    assert cli("look", src) == 0
    line, = (line for line in capsys.readouterr().out.splitlines() if "cut can shorten 16" in line)
    assert "(x:0, x:1, data:0, mask:0)" in line
    assert line.endswith("16=8 --axis x:0 x:1 data:0")
    assert cli("cut", src, dst, "16=8", "--axis", "x:0", "x:1", "data:0") == 0
    assert inputs(Model(dst), "main") == {"x": (8, 8), "data": (8, 1), "mask": (4, 1)}


def test_supplied_pairs_with_real_cases(tmp_path):
    src, dst = half_rate(tmp_path, edge=True)
    assert cli("cut", src, dst, "16=8", "8=4", "--inputs", case_file(tmp_path, 6)) == 0


def test_linked_forms_filter_cases_by_the_primary_length(tmp_path, capsys):
    src, dst = half_rate(tmp_path)
    assert cli("cut", src, dst, "16=8,4", "--inputs", case_file(tmp_path, 6)) == 0
    log = capsys.readouterr().out
    assert log.count("frames.npz") == 1
    assert "No supplied inputs fit 4" in log
    assert Buckets(dst).pick(5) == "8"


def test_only_requested_signature_gets_linked_forms(tmp_path):
    src, dst = half_rate(tmp_path)
    both = tmp_path / "both.tflite"
    assert cli("join", both, f"one={src}", f"two={src}") == 0
    assert cli("cut", both, dst, "16=8,4", "--signature", "two") == 0
    model = Model(dst)
    assert set(model.signatures) == {"one", "two", "two-16-8", "two-16-4"}
    for name, n in [("one", 16), ("two", 16), ("two-16-8", 8), ("two-16-4", 4)]:
        assert inputs(model, name) == {"x": (n,), "mask": (n//2,)}


def test_auto_stops_when_a_linked_form_costs_more(tmp_path, quick_forms, monkeypatch):
    from faster_tflite import auto

    src, _ = half_rate(tmp_path)
    monkeypatch.setattr(auto, "time_pair", lambda row, *a, **kw: row.update(before=10, after=12))
    data, rows = run(src, "--shortest", 4)
    assert rows["cut 16=8"]["result"] == "too little gain"
    assert "cut 16=4" not in rows and not data["file"]


@pytest.mark.parametrize("valid, bounds", [(800, (396, 396)), (700, (345, 347)), (100, (45, 47)), (6, (0, 0))])
def test_real_entries_at_a_rate_with_an_offset(valid, bounds):
    # The masks of a speech encoder: (frames - 8) / 2 entries.
    assert rate_entries(valid, 1600, 800, 796, 396) == bounds


def test_bounds_hold_for_every_offset():
    for step in (2, 3, 4, 8):
        for offset in range(-9, 10):
            entries = [max(0, (n + offset) // step) for n in range(65)]
            for full, short in [(64, 32), (64, 60), (33, 16), (17, 8)]:
                old, new = entries[full], entries[short]
                if not 0 < new < old or new * full == old * short:
                    continue
                for n in range(short + 1):
                    fewest, most = rate_entries(n, full, short, old, new)
                    assert fewest <= entries[n] <= most


def test_real_entries_of_whole_groups():
    assert [rate_entries(n, 1600, 800, 400, 200)[0] for n in (0, 1, 4, 5, 800)] == [0, 1, 1, 2, 200]


def look_ahead(tmp_path, frames, *, skip=0, lead=0, ahead=1, gate=False):
    """The mask has `lead` entries, then one for each second frame from `skip` on. Every answer reads `ahead` entries on."""
    f, x, const, add, files = small_graph(tmp_path, (frames,))
    count = lead + len(range(skip, frames, 2))
    mask = f.tensor("mask", (count,))
    f.graph.inputs.append(mask)

    def pads(value, before, after, size):
        return add(OP.PAD, [value, const("pads", [[before, after]])], (size,), S.PadOptionsT())

    def every(value, start, end, step, size, **masks):
        return add(OP.STRIDED_SLICE, [value, const("start", [start]), const("end", [end]), const("step", [step])],
                   (size,), S.StridedSliceOptionsT(**masks))

    half = every(x, skip, frames, 2, count - lead)
    if lead:
        half = pads(half, lead, 0, count)
    biased = add(OP.ADD, [half, const("one", 1, TYPE.FLOAT32)], (count,), S.AddOptionsT())
    later = pads(every(biased, ahead, 0, 1, count - ahead, endMask=1), 0, ahead, count)
    scale = mask
    if gate:  # (1 - mask) * -100 + 100 is 100 on the real entries and 0 on the padding
        hidden = add(OP.SUB, [const("one", 1, TYPE.FLOAT32), mask], (count,), S.SubOptionsT())
        penalty = add(OP.MUL, [hidden, const("penalty", -100, TYPE.FLOAT32)], (count,), S.MulOptionsT())
        scale = add(OP.ADD, [penalty, const("shift", 100, TYPE.FLOAT32)], (count,), S.AddOptionsT())
    total = add(OP.ADD, [half, later], (count,), S.AddOptionsT())
    src, dst = files(add(OP.MUL, [total, scale], (count,), S.MulOptionsT()))

    def values(valid, size=frames):
        entries = lead + len(range(skip, size, 2))
        live = lead + len(range(skip, valid, 2))
        return {"x": (np.arange(size) < valid) * np.arange(1, size+1, dtype="f"),
                "mask": (np.arange(entries) < live).astype("f")}, live

    return src, dst, values


@pytest.mark.parametrize("options, frames, valid", [
    (dict(skip=2), 16, 7),
    (dict(skip=2), 16, 6),
    (dict(lead=4), 32, None),
    (dict(lead=1, ahead=2), 32, 11),
    (dict(gate=True), 16, None),
])
def test_every_real_entry_is_right_up_to_the_limit(tmp_path, capsys, options, frames, valid):
    from faster_tflite.runtime import CpuRunner

    src, dst, values = look_ahead(tmp_path, frames, **options)
    args = []
    if valid:
        np.savez(tmp_path / "case.npz", **values(valid)[0], valid=valid)
        args = ["--inputs", tmp_path / "case.npz"]
    short = frames // 2
    assert cli("cut", src, dst, f"{frames}={short}", *args) == 0
    limit = int(capsys.readouterr().out.split("USE IT UP TO ")[1].split()[0])
    assert 0 < limit < short

    def answers(path, given):
        model = Model(path)
        return next(iter(CpuRunner(model, model.signatures["main"]).call(given).values()))

    wrong = []
    for n in range(1, short + 1):
        given, live = values(n)
        if not np.allclose(answers(src, given)[:live], answers(dst, values(n, short)[0])[:live]):
            wrong.append(n)
    assert wrong and limit < min(wrong)


def test_replay_of_a_numeric_signature(tmp_path, quick_forms):
    src, _ = half_rate(tmp_path)
    both = tmp_path / "both.tflite"
    assert cli("join", both, f"16={src}", f"two={src}") == 0
    data, _ = run(both, "--shortest", 8)
    assert data["file"]
    for line in data["commands"]:
        args = shlex.split(line)
        if args[:3] == ["uv", "run", "faster.py"]:
            assert cli(*args[3:]) == 0
        else:
            subprocess.run(args, check=True)
    out = tmp_path / "out"
    assert (out / "replay" / data["file"]).read_bytes() == (out / data["file"]).read_bytes()


def test_advice_at_another_rate(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (32,))
    twice = add(OP.TILE, [x, const("times", [2])], (64,), S.TileOptionsT())
    src, dst = files(add(OP.RESHAPE, [twice, const("shape", [8, 8])], (8, 8), S.ReshapeOptionsT(newShape=[8, 8])))
    assert cli("cut", src, dst, "32=15") == 2
    assert "12 or 16 would fit" in capsys.readouterr().err
    assert fitting(Model(src), 32, 15, signature=None, axes=None) == 12


def test_no_advice_for_a_graph_that_another_one_calls(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (32,))
    src, dst = files(add(OP.RESHAPE, [x, const("shape", [8, 4])], (8, 4), S.ReshapeOptionsT(newShape=[8, 4])))
    caller = Builder()
    caller.model = Model(src).model
    ready = caller.tensor("ready", (), TYPE.BOOL, np.array(True))
    data, out = caller.tensor("x", (32,)), caller.tensor("y", (8, 4))
    caller.graph.inputs, caller.graph.outputs = [data], [out]
    caller.op(OP.IF, [ready, data], out, S.IfOptionsT(thenSubgraphIndex=0, elseSubgraphIndex=0))
    caller.model.subgraphs.append(caller.graph)
    write_verified(tmp_path / "called.tflite", caller.model)
    assert cli("cut", tmp_path / "called.tflite", dst, "32=13") == 2
    assert "would fit" not in capsys.readouterr().err


def test_says_which_inputs_have_the_length(tmp_path, capsys):
    f, x, const, add, files = small_graph(tmp_path, (16,))
    other, mask = f.tensor("other", (16,)), f.tensor("mask", (8,))
    f.graph.inputs.extend([other, mask])
    half = add(OP.STRIDED_SLICE, [x, const("start", [0]), const("end", [16]), const("step", [2])],
               (8,), S.StridedSliceOptionsT())
    src, dst = files(add(OP.ADD, [half, mask], (8,), S.AddOptionsT()), other)
    assert cli("cut", src, dst, "16=8") == 0
    log = capsys.readouterr().out
    assert log.count("Shortening x:0, other:0 because each axis has 16 entries.") == 1
    assert log.count("Also shortening 8=4 (mask:0)") == 1


def test_auto_halves_to_whole_groups(tmp_path, quick_forms):
    _, x, const, add, files = small_graph(tmp_path, (48,))
    y = add(OP.RESHAPE, [x, const("shape", [12, 4])], (12, 4), S.ReshapeOptionsT(newShape=[12, 4]))
    src, _ = files(add(OP.ADD, [y, const("one", 1, TYPE.FLOAT32)], (12, 4), S.AddOptionsT()))
    data, rows = run(src, "--shortest", 4)
    assert [step for step in rows if step.startswith("cut")] == ["cut 48=24", "cut 48=12", "cut 48=4"]
    assert "4" in Model(tmp_path / "out" / data["file"]).signatures


@pytest.mark.parametrize("edge, status", [(False, 0), (True, 1)])
def test_check_fills_each_rate_up_to_its_own_length(tmp_path, capsys, edge, status):
    src, dst = half_rate(tmp_path, edge=edge)
    cli("cut", src, dst, "16=8")
    dst = next(p for p in tmp_path.iterdir() if p.name.startswith(dst.name))
    case = tmp_path / "short.npz"
    np.savez(case, x=np.arange(1, 9, dtype="f"), mask=np.ones(4, "f"))
    capsys.readouterr()
    # The full form gets 8 frames and 4 steps of zeros. With `edge`, the last real step sees them.
    assert cli("check", src, dst, "--zero-pad", "--inputs", case) == status

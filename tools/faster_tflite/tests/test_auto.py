"""Small real rewrites with controlled clocks and backend outcomes."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite import Buckets, auto
from faster_tflite.model import Error, Model
from test_cut import small_graph
from test_tool import Builder, batch_matmul, cli, fc
from test_split import matmul


def run(src, *options, code=0):
    out = src.parent / "out"
    assert cli("auto", src, "--out", out, *options) == code
    data = json.loads((out / "report.json").read_text())
    saved = {str(p) for p in (out / "cases").glob("*.npz")}
    assert all(path in json.dumps(data["steps"]) for path in saved)
    assert set(p.name for p in out.iterdir()) == {"report.md", "report.json"} | ({"cases"} if saved else set()) | (
        {data["file"]} if data["file"] else set())
    return data, {r["step"]: r for r in data["steps"]}


@pytest.fixture
def controlled(monkeypatch):
    """Run the actual comparisons. Feed a fixed median to each timing turn."""
    def invoke(function, *args):
        if function == auto.measure:
            return dict(median_ms=100, samples_ms=[100] * args[3])
        return function(*args)

    monkeypatch.setattr(auto, "isolated", invoke)
    return invoke


@pytest.mark.parametrize(("step", "db", "after", "size", "result"), [
    ("half", 60, 98, 1000, "faster"),
    ("half", 60, 98.01, 901, "too little gain"),
    ("half", 60, 102, 900, "smaller"),
    ("half", 60, 102.01, 900, "too little gain"),
    ("half", 59.9, 10, 10, "answers differ"),
    ("int8", 100, 1, 100, "preview"),
    ("cut", 60, 85, 1000, "faster"),
    ("cut", 60, 85.01, 10, "too little gain"),
])
def test_boundaries(step, db, after, size, result):
    assert auto.decide(step, db, 60, 100, after, 1000, size) == result


def test_turns_and_int8(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "a model.tflite")
    medians = iter([103, 97, 98, 100, 100, 2, 2, 100, 15, 9.5, 10, 14])
    paths = []

    def turn(function, *args):
        if function == auto.compare:
            assert args[0] == src
            return controlled(function, *args)
        paths.append(args[0].stem)
        ms = next(medians)
        return dict(samples_ms=[ms] * args[3], median_ms=ms)

    monkeypatch.setattr(auto, "isolated", turn)
    data, rows = run(src, "--rounds", 3)
    assert paths == ["a model", "half", "half", "a model", "half", "int8", "int8", "half",
                     "a model", "half", "half", "a model"]
    assert rows["half"]["result"] == "faster"
    assert rows["int8"]["result"] == "preview"
    assert rows["int8"]["outputs"] and len(rows["int8"]["turns"]) == 4
    assert rows["fc"]["result"] == "inapplicable"
    assert (rows["final check"]["before"], rows["final check"]["after"]) == (14, 10)
    assert all(len(t["samples_ms"]) == 3 for t in rows["final check"]["turns"])
    out = tmp_path / "out"
    text = (out / "report.md").read_text()
    assert "faster.py int8" in text and text.endswith("Real inputs have not been tried.\n")
    assert not any("faster.py int8" in command for command in data["commands"])
    assert cli("auto", src, "--out", out) == 2
    assert text == (out / "report.md").read_text()


def test_time_and_answers(tmp_path, controlled, monkeypatch):
    src = matmul((2, 3), (3, 4), weights="right").save(tmp_path / "model.tflite")

    def check(function, *args):
        result = controlled(function, *args)
        if function == auto.compare and args[1].stem == "half":
            result["db"] = 59
        return result

    monkeypatch.setattr(auto, "isolated", check)
    data, rows = run(src)
    assert rows["fc"]["result"] == "too little gain"
    assert rows["half"]["result"] == "answers differ"
    assert "turns" not in rows["half"]
    assert data["file"] is None and "final check" not in rows
    assert "original is already the best" in data["status"]


@pytest.mark.parametrize("device", ["cpu16", "gpu16"])
@pytest.mark.parametrize("scores, expected", [
    ((34, 49), "faster"), ((35, 48.99), "answers differ"), ((33.99, 50), "answers differ"),
])
def test_half_against_best(tmp_path, monkeypatch, device, scores, expected):
    src = fc(tmp_path / "weights.tflite")
    monkeypatch.setattr(auto, "SPEED", ("fc", "half"))

    def rewrite(step, old, new, cases):
        new.write_bytes(old.read_bytes())
        return step

    def backend(function, path, *args):
        if function == auto.measure:
            return dict(samples_ms=[], median_ms={"weights": 100, "fc": 80, "half": 50}[path.stem])
        candidate, forms, target = args
        if target == "cpu":
            assert candidate.stem == "fc"
            pair = (90, 90)
        else:
            assert target == device
            pair = {"weights": (34, 40), "fc": (34.5, 50), "half": scores}[candidate.stem]
        return dict(db=min(pair), exercised=True, outputs=[dict(db=db) for db in pair])

    monkeypatch.setattr(auto, "rewrite", rewrite)
    monkeypatch.setattr(auto, "isolated", backend)
    data, rows = run(src, "--backend", device, "--min-db", 34)
    assert rows["half"]["result"] == expected
    assert ("turns" in rows["half"]) == (expected == "faster")
    assert "1 dB" in rows["half"]["change"] and device in rows["half"]["change"]
    assert rows["final check"]["result"] == "verified"


@pytest.mark.parametrize("device", ["cpu", "gpu32"])
def test_half_still_needs_60_db(tmp_path, monkeypatch, device):
    src = fc(tmp_path / "weights.tflite")
    monkeypatch.setattr(auto, "SPEED", ("half",))

    def backend(function, original, candidate, forms, target):
        assert function == auto.compare
        assert target == ("cpu16" if candidate.stem == "cpu16" and device == "cpu" else device)
        return dict(db=60 if candidate == src else 59, exercised=True, outputs=[])

    monkeypatch.setattr(auto, "isolated", backend)
    data, rows = run(src, "--backend", device, "--min-db", 30)
    assert rows["half"]["result"] == "answers differ" and data["file"] is None


def test_shorter_forms_after_half(tmp_path, controlled, monkeypatch):
    src = fc(tmp_path / "weights.tflite", length=16)
    monkeypatch.setattr(auto, "SPEED", ("half",))

    def backend(function, *args):
        if function == auto.measure:
            return dict(samples_ms=[], median_ms={"weights": 100, "half": 80}.get(args[0].stem, 50))
        original, candidate, forms, target = args
        if target == "cpu":
            assert original.stem == "half" and candidate.stem != "half"
            return controlled(function, *args)
        assert original == src
        return dict(db=35, exercised=True, outputs=[dict(db=35) for form in forms for _ in form.cases])

    monkeypatch.setattr(auto, "isolated", backend)
    data, rows = run(src, "--backend", "cpu16")
    assert rows["half"]["result"] == rows["cut 16=8"]["result"] == "faster"
    assert rows["final check"]["cpu_db"] == "inf" and data["file"]


@pytest.mark.parametrize("repaired", [True, False])
def test_repair_first(tmp_path, monkeypatch, controlled, repaired):
    src = matmul((2, 3, 4), (2, 4, 38)).save(tmp_path / "bad.tflite")
    case = tmp_path / "case.npz"
    np.savez(case, a=np.ones((2, 3, 4), np.float32), b=np.ones((2, 4, 38), np.float32))

    def backend(function, *args):
        if function == auto.measure:
            assert repaired
            return controlled(function, *args)
        original, path, forms, device = args
        assert original == src
        if device == "gpu32":
            raise Error("backend crashed")
        db = 90 if device == "cpu" else 10 if path == src else 70 if repaired else 20
        return dict(db=db, exercised=True, outputs=[])

    monkeypatch.setattr(auto, "isolated", backend)
    data, rows = run(src, "--backend", "gpu16", "--inputs", case, code=0 if repaired else 1)
    assert rows["split"]["result"] == ("agrees" if repaired else "closer") and "turns" not in rows["split"]
    if repaired:
        assert "mean" not in rows and "lift" in rows
        assert data["file"] and "without split" not in rows
    else:
        assert list(rows) == ["original", "fit16", "split", "mean", "norm", "gpu32", "cpu"]
        assert "agrees on cpu" in data["status"]
        assert not data["file"]


def test_lengths_and_replay(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "file with spaces.tflite", length=16)
    for valid in (2, 4, 12):
        x = np.zeros((16, 4), np.float32)
        x[:valid] = valid
        np.savez(tmp_path / f"{valid}.npz", x=x, valid=valid)
    pairs = []

    def timing(row, old, new, forms, backend, rounds, *, original):
        pairs.append((old.name, new.name))
        row.update(before=100, after={"cut 16=8": 86, "cut 16=4": 85, "cut 16=2": 84}.get(row["step"], 100))

    monkeypatch.setattr(auto, "time_pair", timing)
    data, rows = run(src, "--inputs", tmp_path, "--shortest", 1)
    assert rows["cut 16=8"]["result"] == "too little gain"
    assert rows["cut 16=4"]["result"] == rows["cut 16=2"]["result"] == "faster"
    assert "random" in rows["cut 16=1"]["change"]
    assert "--inputs" not in rows["cut 16=1"]["command"]
    assert "random" not in rows["cut 16=2"]["change"]
    assert shlex.split(rows["cut 16=2"]["command"])[-2:] == ["--inputs", str(tmp_path / "2.npz")]
    assert [o["case"] for o in rows["cut 16=4"]["outputs"]] == [str(tmp_path / f"{n}.npz") for n in (2, 4)]
    assert rows["cut 16=1"]["result"] == "too little gain"
    assert pairs[-4][0] == src.name and pairs[-3][0] == pairs[-4][1]
    assert pairs[-1] == (src.name, "joined.tflite")
    assert len(rows["final check"]["outputs"]) == 6
    out = tmp_path / "out"
    assert list(Model(out / data["file"]).signatures) == ["16", "4", "2"]
    cut = rows["cut 16=4"]["command"]
    assert cut.startswith("uv run faster.py cut '") and "file with spaces.tflite'" in cut
    assert " 16=4 --signature=main " in cut
    # Replay with the installed dependencies, without asking uv to download them.
    for command in data["commands"]:
        args = shlex.split(command)
        if args[0] not in ("mkdir", "cp"):
            assert args[:3] == ["uv", "run", "faster.py"]
            args[:3] = [sys.executable, str(Path(__file__).resolve().parents[1] / "faster.py")]
        subprocess.run(args, check=True)
    assert (out / "replay" / data["file"]).read_bytes() == (out / data["file"]).read_bytes()


def test_reference_files_shared_across_checks(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "long.tflite", length=16)
    np.savez(tmp_path / "case.npz", x=np.ones((16, 4), np.float32), valid=6)
    calls = []
    runner = auto.CpuRunner

    def count(source, sig, *, reference=False):
        if reference:
            calls.append(sig.key)
        return runner(source, sig, reference=reference)

    def faster(row, old, new, forms, *args, **kwargs):
        # 8 uses the full case. 4 has two fresh probes. The join uses all three again.
        n = 1 if row["step"] == "cut 16=8" else 3
        assert len(list(forms[0].work.glob("reference-*"))) == n
        row.update(before=100, after=50)

    monkeypatch.setattr(auto, "CpuRunner", count)
    monkeypatch.setattr(auto, "time_pair", faster)
    monkeypatch.setattr(auto, "SPEED", ())
    _, rows = run(src, "--inputs", tmp_path, "--shortest", 4)
    assert len(rows["final check"]["outputs"]) == 4 and calls == ["main", "main"]


def test_reference_key_uses_signature_and_values(tmp_path):
    one = fc(tmp_path / "one.tflite")
    two = fc(tmp_path / "two.tflite", scale=2)
    path = tmp_path / "joined.tflite"
    auto.join(path, [f"a={one}", f"b={two}"])
    model = Model(path)
    forms = auto.full_forms(model, [], tmp_path)
    for form in forms:
        form.cases = [("same probe name", values, None) for _, values, _ in form.cases]
    assert auto.compare(path, path, forms, "cpu")["db"] >= 60
    files = list(tmp_path.glob("reference-*"))
    assert len(files) == 4
    assert auto.isolated(auto.compare, path, path, forms, "cpu")["db"] >= 60
    assert len(list(tmp_path.glob("reference-*"))) == 4


def test_real_subprocess_crash_loses_one_step(tmp_path, monkeypatch):
    src = batch_matmul(tmp_path / "model.tflite")
    real = auto.isolated

    def crash(function, *args):
        if function == auto.compare and args[1].stem == "lift":
            return real(os._exit, 17)
        return real(function, *args)

    monkeypatch.setattr(auto, "isolated", crash)
    data, rows = run(src, "--rounds", 2)
    assert "17" in rows["lift"]["result"]
    assert data["file"] is None and "final check" not in rows


def test_last_comparison_fails(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "model.tflite", length=16)
    def bad_join(function, *args):
        result = controlled(function, *args)
        if function == auto.measure:
            result["median_ms"] = 100 if args[0] == src else 1
        elif args[1].stem == "joined":
            result["db"] = 59
        return result
    monkeypatch.setattr(auto, "isolated", bad_join)
    # Only keep cuts so that each comparison has the same long baseline.
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src, code=1)
    assert not data["file"] and rows["final check"]["result"] == "answers differ"


@pytest.mark.parametrize("interrupt", [False, True])
def test_stop_after_best(tmp_path, monkeypatch, controlled, interrupt):
    src = batch_matmul(tmp_path / "model.tflite")
    clock = [0]
    monkeypatch.setattr(auto, "monotonic", lambda: clock[0])

    def turn(function, *args):
        if function == auto.measure:
            clock[0] = 61
            return dict(samples_ms=[], median_ms=100 if args[0] == src else 50)
        return controlled(function, *args)

    rewrite = auto.rewrite
    def change(step, *args):
        if step == "fc":
            raise KeyboardInterrupt
        return rewrite(step, *args)

    monkeypatch.setattr(auto, "isolated", turn)
    monkeypatch.setattr(auto, "rewrite", change)
    data, rows = run(src, "--minutes", 2 if interrupt else 1, code=130 if interrupt else 0)
    assert rows["lift"]["result"] == "faster" and "fc" in data["status"]
    assert data["file"] == "model.new.tflite"
    assert (tmp_path / "out" / data["file"]).read_bytes() != src.read_bytes()
    assert ("fc" in rows) == interrupt


def test_padding_diagnosis(tmp_path, controlled, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tools with spaces/faster.py"])
    f = Builder()
    x = f.tensor("x", (8,))
    axis = f.tensor("axis", (1,), S.TensorType.INT32, np.array([0], dtype="<i4"))
    y = f.tensor("y", ())
    f.graph.inputs, f.graph.outputs = [x], [y]
    f.op(S.BuiltinOperator.MEAN, [x, axis], y, S.ReducerOptionsT())
    src = f.save(tmp_path / "mean.tflite")
    data, rows = run(src, "--shortest", 2)
    assert rows["cut 8=4"]["result"] == "answers differ"
    assert "padding" in data["notes"][0] and "cut 8=2" not in rows
    head = (tmp_path / "out" / "report.md").read_text().split("| Step |")[0]
    printed = capsys.readouterr().out
    assert printed.splitlines()[-1] == data["status"]
    command = rows["cut 8=4"]["command"]
    assert command.startswith("uv run 'tools with spaces/faster.py' cut ")
    assert os.path.dirname(shlex.split(command)[5]) == str(tmp_path / "out")
    for text in (head, printed):
        assert "padding" in text and "may be right" in text and "original model" in text
        assert command in text


def test_interrupt_during_lengths(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "long.tflite", length=16)

    def time(row, *args, **kwargs):
        if row["step"] == "cut 16=4":
            raise KeyboardInterrupt
        row.update(before=100, after=70 if row["step"] == "cut 16=8" else 110)

    monkeypatch.setattr(auto, "time_pair", time)
    data, rows = run(src, "--shortest", 4, code=130)
    assert rows["cut 16=4"]["result"] == "interrupted"
    assert list(Model(tmp_path / "out" / data["file"]).signatures) == ["16", "8"]
    assert data["file"].endswith(".new.tflite")


def test_final_timing_failure(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "model.tflite")

    def fail(row, *args, **kwargs):
        if row["step"] == "final check":
            raise Error("Backend exited")
        row.update(before=100, after=90)

    monkeypatch.setattr(auto, "time_pair", fail)
    data, rows = run(src, code=1)
    assert rows["final check"]["result"] == "Backend exited"
    assert not data["file"]


def test_zero_minutes_skips_measurement(tmp_path, monkeypatch):
    src = fc(tmp_path / "model.tflite")
    monkeypatch.setattr(auto, "isolated", lambda *args: pytest.fail("budget expired"))
    data, rows = run(src, "--minutes", 0)
    assert not rows and "original" in data["status"] and "final check" in data["status"]
    assert data["file"] is None and "No change was kept" in data["status"]
    assert "original is already the best" not in data["status"]


def lookahead(tmp_path):
    """Read the next entry, with a bias even on the padding. The last output of a cut is wrong."""
    _, x, const, add, files = small_graph(tmp_path, (16,))
    table = add(S.BuiltinOperator.ADD, [x, const("ones", np.ones(16), S.TensorType.FLOAT32)],
                (16,), S.AddOptionsT())
    later = add(S.BuiltinOperator.STRIDED_SLICE, [table, const("start", [1]), const("end", [0]),
                const("step", [1])], (15,), S.StridedSliceOptionsT(endMask=1))
    return files(add(S.BuiltinOperator.PAD, [later, const("right", [[0, 1]])], (16,), S.PadOptionsT()))[0]


def test_lookahead_limits_the_name_comparisons_and_timing(tmp_path, monkeypatch, controlled, capsys):
    src = lookahead(tmp_path)
    monkeypatch.setattr(auto, "SPEED", ())
    calls = []

    def turn(function, *args):
        forms, backend = args[2:4] if function == auto.compare else args[1:3]
        for form in forms:
            if form.new:
                assert [n for _, _, n in form.cases] == [7, 5]
                assert all(not values["x"][n:].any() for _, values, n in form.cases)
                calls.append((function, backend))
        if function == auto.compare:
            return controlled(function, *args)
        ms = [100 if args[0] == src else 25 if form.new else 99 for form in forms]
        return dict(samples_ms=[], median_ms=sum(ms), forms=[dict(median_ms=m) for m in ms])

    monkeypatch.setattr(auto, "isolated", turn)
    data, rows = run(src)
    row = rows["cut 16=8"]
    assert row["limit"] == 7 and row["result"] == "faster"
    assert row["probes"][0]["db"] < 60 and row["db"] == "inf"
    assert calls == [(auto.compare, "cpu"), *[(auto.measure, "cpu")] * 4] * 2
    buckets = Buckets(tmp_path / "out" / data["file"])
    assert buckets.pick(7) == "7" and buckets.pick(8) == "16"
    terminal = capsys.readouterr().out
    assert "up to 7" in terminal
    assert "needs --inputs" in terminal and "×" not in terminal
    assert "| form | original ms | new ms |" in terminal
    assert "| 7 (random) | 100 | 25 |" in terminal


def test_drop_limit_below_half(tmp_path, controlled, monkeypatch):
    src = fc(tmp_path / "small.tflite", length=16)
    probe = auto.compare_on_random_inputs

    def partial(*args, **kwargs):
        rows, _ = probe(*args, **kwargs)
        return rows, 3

    monkeypatch.setattr(auto, "compare_on_random_inputs", partial)
    data, rows = run(src)
    assert rows["cut 16=8"]["result"] == "below half"
    assert "turns" not in rows["cut 16=8"]
    assert all(" join " not in command for command in data["commands"])


@pytest.mark.parametrize("reason", ["all zero", "non-finite reference"])
def test_inconclusive_random_cut(tmp_path, controlled, monkeypatch, reason):
    _, x, const, add, files = small_graph(tmp_path, (16,))
    if reason == "all zero":
        output = add(S.BuiltinOperator.SUB, [x, x], (16,), S.SubOptionsT())
    else:
        # Full random inputs are nonzero. A zero in the padding makes the sum NaN.
        ratio = add(S.BuiltinOperator.DIV, [x, x], (16,), S.DivOptionsT())
        output = add(S.BuiltinOperator.SUM, [ratio, const("axis", [0])], (), S.ReducerOptionsT())
    src, _ = files(output)
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src)
    row = rows["cut 16=8"]
    assert row["result"] == "inconclusive" and reason in row["reason"]
    assert "turns" not in row and "answers differ" not in row["result"]
    assert "-inf" not in (tmp_path / "out" / "report.md").read_text()


def test_floor_and_gpu_lengths():
    assert list(auto.lengths(256, 128, None, "cpu")) == [128, 64, 32, 16]
    assert list(auto.lengths(257, 128, None, "cpu")) == [128, 64, 32]
    assert list(auto.lengths(16, 8, None, "cpu")) == [8]
    assert list(auto.lengths(256, 128, 63, "cpu")) == [128, 64]
    for n in range(37, 41):
        for backend in ("gpu16", "gpu32"):
            assert list(auto.lengths(n * 2, n, 12, backend)) == [n // 2]
        assert list(auto.lengths(n * 2, n, 12, "cpu16")) == [n, n // 2]


def test_table_and_default_floor(tmp_path, controlled, capsys):
    src = fc(tmp_path / "short.tflite", length=16)
    data, rows = run(src)
    assert "cut 16=8" in rows and "cut 16=4" not in rows
    terminal = capsys.readouterr().out
    assert "Nothing to do for: lift, fc, layernorm" in terminal
    assert "| fc |" not in terminal and "inapplicable" not in terminal
    assert terminal.endswith(data["status"] + "\n")
    table = auto._table([dict(step="lift", change="test", result="faster", before=12.345, after=.012345)])
    assert "| 12.3 | 0.0123 |" in table


def test_shortest_must_be_positive(tmp_path):
    with pytest.raises(SystemExit) as error:
        cli("auto", "test.tflite", "--out", tmp_path, "--shortest", 0)
    assert error.value.code == 2


def test_nonfinite_mask_does_not_hide_real_disagreement(tmp_path, controlled, monkeypatch):
    # A multiplicative mask works. Treating it as additive takes sqrt(-9995) in the padding.
    builder, x, const, add, files = small_graph(tmp_path, (16,))
    mask = builder.tensor("mask", (16,))
    builder.graph.inputs.append(mask)
    offset = add(S.BuiltinOperator.ADD, [mask, const("offset", 5, S.TensorType.FLOAT32)], (16,), S.AddOptionsT())
    gate = add(S.BuiltinOperator.SQRT, [offset], (16,))
    gated = add(S.BuiltinOperator.MUL, [x, gate], (16,), S.MulOptionsT())
    output = add(S.BuiltinOperator.MEAN, [gated, const("axis", [0])], (), S.ReducerOptionsT())
    src, _ = files(output)
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src)
    row = rows["cut 16=8"]
    assert row["result"] == "answers differ" and np.isfinite(row["db"])
    assert any("additive mask (non-finite reference)" in note for note in data["notes"])
    assert "turns" not in row


def test_nonfinite_original_stops_before_tuning(tmp_path, controlled):
    _, x, _, add, files = small_graph(tmp_path, (16,))
    src, _ = files(add(S.BuiltinOperator.SQRT, [x], (16,)))
    data, rows = run(src, code=1)
    assert list(rows) == ["original"] and not data["file"]
    assert rows["original"]["result"] == "inconclusive"
    assert "non-finite" in data["status"]


@pytest.mark.parametrize("required", [("mean", "norm"), ("split", "norm"), ("norm",), ("split", "mean", "norm")])
def test_prune_repairs(tmp_path, monkeypatch, controlled, required):
    src = matmul((2, 3, 4), (2, 4, 38)).save(tmp_path / "bad.tflite")
    case = tmp_path / "case.npz"
    np.savez(case, a=np.ones((2, 3, 4), np.float32), b=np.ones((2, 4, 38), np.float32))
    monkeypatch.setattr(auto, "SPEED", ())

    paths = {src: ()}

    def rewrite(step, old, new, cases):
        paths[new] = paths[old] + (step,)
        new.write_bytes(" ".join(paths[new]).encode())
        return step

    def backend(function, *args):
        if function == auto.measure:
            return controlled(function, *args)
        steps, device = paths[args[1]], args[3]
        scores = [90 if device == "cpu" else 45 if step in steps else 0 for step in required]
        return dict(db=min(scores), exercised=True, outputs=[dict(db=db) for db in scores])

    monkeypatch.setattr(auto, "rewrite", rewrite)
    monkeypatch.setattr(auto, "isolated", backend)
    monkeypatch.setattr(auto.Run, "lengths", lambda self: None)
    data, rows = run(src, "--backend", "gpu16", "--inputs", case)
    assert data["min_db"] == 30 and "repaired" in data["status"]
    for step in ("split", "mean"):
        assert rows[step]["result"] == ("closer" if step in required else "not needed")
    assert rows["norm"]["result"] == "agrees"
    assert (tmp_path / "out" / data["file"]).read_text() == " ".join(required)
    assert all("turns" not in row for step, row in rows.items() if step != "final check")
    assert "without split" in rows and "without mean" in rows
    assert ("without norm" in rows) == (len(required) > 1)
    commands = [shlex.split(c) for c in data["commands"][1:-1]]
    assert [c[3] for c in commands] == list(required)
    assert [c[4] for c in commands] == [str(src), *(c[5] for c in commands[:-1])]


def test_a_repair_that_changes_the_cpu_answers_is_dropped(tmp_path, monkeypatch, controlled):
    src = matmul((2, 3, 4), (2, 4, 38)).save(tmp_path / "bad.tflite")

    def backend(function, *args):
        db = 45 if args[3] == "cpu" else 10
        return dict(db=db, exercised=True, outputs=[dict(db=db)])

    monkeypatch.setattr(auto, "isolated", backend)
    data, rows = run(src, "--backend", "gpu16", code=1)
    assert rows["split"]["result"] == "answers differ" and rows["split"]["cpu_db"] == 45
    assert not data["file"]


def test_selected_backend_must_agree_even_after_cpu_probe(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "small.tflite", length=16)
    monkeypatch.setattr(auto, "SPEED", ())

    def backend(function, *args):
        if function == auto.compare:
            assert args[3] == "gpu32"
            return dict(db=30 if args[2][0].new else 90, exercised=True, outputs=[])
        assert args[2] == "gpu32" and not args[1][0].new
        return controlled(function, *args)

    monkeypatch.setattr(auto, "isolated", backend)
    data, rows = run(src, "--backend", "gpu32")
    row = rows["cut 16=8"]
    assert row["result"] == "answers differ" and row["probes"][0]["db"] == "inf"
    assert "turns" not in row and "gpu32" in data["status"]


def test_fit16_first_skips_other_repairs(tmp_path, monkeypatch, controlled):
    src = matmul((2, 3, 4), (2, 4, 38)).save(tmp_path / "original.tflite")
    case = tmp_path / "case.npz"
    np.savez(case, a=np.ones((2, 3, 4), np.float32), b=np.ones((2, 4, 38), np.float32))
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto.Run, "lengths", lambda self: None)
    rewrite = auto.rewrite

    def fake_fit(step, old, new, cases):
        if step == "fit16":
            assert old == src
            new.write_bytes(old.read_bytes())
            return "scaled"
        return rewrite(step, old, new, cases)

    def compare(function, *args):
        if function == auto.measure:
            return controlled(function, *args)
        db = 10 if args[1] == src else 110
        return dict(db=db, exercised=True, outputs=[])

    monkeypatch.setattr(auto, "rewrite", fake_fit)
    monkeypatch.setattr(auto, "isolated", compare)
    data, rows = run(src, "--backend", "gpu16", "--inputs", case)
    assert list(rows) == ["original", "fit16", "final check"]
    assert rows["fit16"]["result"] == "agrees"
    assert any("faster.py fit16" in c and "--inputs" in c for c in data["commands"])
    assert not any("faster.py split" in c for c in data["commands"])


def test_real_fit_first_and_held_cases(tmp_path, monkeypatch, controlled, capsys):
    from test_fit16 import residual
    src = residual().save(tmp_path / "overflow.tflite")
    for label, x in [("cal1", 8), ("held1", 9)]:
        np.savez(tmp_path / f"{label}.npz", x=np.full((1, 4), x, np.float32))
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src, "--inputs", tmp_path, "--backend", "cpu16")
    assert list(rows) == ["original", "fit16", "final check"]
    assert rows["fit16"]["result"] == "agrees"
    assert len(rows["fit16"]["outputs"]) == 2
    assert data["inputs"] == [str(tmp_path / "cal1.npz")]
    assert data["check_inputs"] == [str(tmp_path / "held1.npz")]
    printed = capsys.readouterr().out
    assert printed.splitlines()[-1] == data["status"] and "overflow.new.tflite" in data["status"]
    assert "faster.py fit16" in (tmp_path / "out" / "report.md").read_text()
    assert f"cpu16 {tmp_path}/out/overflow.new.tflite {tmp_path}/out/overflow.cpu16.tflite" in printed


def test_held_rejects_repair(tmp_path, monkeypatch, controlled):
    from test_fit16 import residual
    src = residual().save(tmp_path / "overflow.tflite")
    cal, held = tmp_path / "train.npz", tmp_path / "other.npz"
    np.savez(cal, x=np.full((1, 4), 8, np.float32))
    np.savez(held, x=np.full((1, 4), 1024, np.float32))
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src, "--inputs", cal, "--check-inputs", held, "--backend", "cpu16", code=1)
    assert rows["fit16"]["outputs"][-1]["db"] == "-inf"
    assert not data["file"]
    dst = tmp_path / "rejected.tflite"
    assert cli("fit16", src, dst, "--inputs", cal, "--check-inputs", held) == 2
    assert not dst.exists()


@pytest.mark.parametrize("db,offer", [(29, False), (30, True)])
def test_cpu16_optional_and_last(tmp_path, monkeypatch, db, offer):
    from faster_tflite.model import has_cpu16
    src = fc(tmp_path / "model.tflite")
    monkeypatch.setattr(auto, "SPEED", ())

    def invoke(function, original, candidate, forms, backend):
        if backend == "cpu16":
            assert has_cpu16(Model(candidate).model)
        return dict(db=db if backend == "cpu16" else 100, exercised=True, outputs=[])

    monkeypatch.setattr(auto, "isolated", invoke)
    case = tmp_path / "input.npz"
    np.savez(case, x=np.ones((5, 4), np.float32))
    data, rows = run(src, "--inputs", case)
    assert list(rows)[-1] == "cpu16"
    assert ("command" in rows["cpu16"]) == offer
    assert any("ARM" in note and "faster.py cpu16" in note for note in data["notes"]) == offer
    assert not data["file"]


@pytest.mark.parametrize("smaller", [True, False])
def test_final_timing_overrules_early_win(tmp_path, monkeypatch, smaller):
    src = fc(tmp_path / "model.tflite")
    monkeypatch.setattr(auto, "SPEED", ("lift",))

    original = src.read_bytes()
    if smaller:
        src.write_bytes(original + bytes(200))

    def rewrite(step, old, new, cases):
        new.write_bytes(original)
        return "candidate"

    monkeypatch.setattr(auto, "rewrite", rewrite)
    monkeypatch.setattr(auto, "isolated", lambda *args: dict(db=100, exercised=True, outputs=[]))
    monkeypatch.setattr(auto, "time_pair", lambda row, *a, **kw: row.update(
        before=100, after=150 if row["step"] == "final check" else 80))
    data, rows = run(src)
    assert "cpu16" not in rows
    if smaller:
        assert data["file"] == "model.new.tflite" and "smaller" in data["status"]
    else:
        assert data["file"] is None and "original is already the best" in data["status"]
    assert "faster" not in data["status"]


@pytest.mark.parametrize("allow", [True, False])
def test_real_routing_and_optional_cpu16(tmp_path, monkeypatch, controlled, capsys, allow):
    src = fc(tmp_path / "full.tflite", length=16)
    for n in (5, 6, 12):
        x = np.zeros((16, 4), np.float32)
        x[:n] = n
        np.savez(tmp_path / f"{n}.npz", x=x, valid=n)
    monkeypatch.setattr(auto, "SPEED", ())
    checked = []

    def invoke(function, *args):
        if function == auto.measure:
            times = [100 if args[0] == src else 50 if args[0].stem == "cut-2"
                     else {0: 90, 8: 50, 4: 10}[f.new] for f in args[1]]
            return dict(samples_ms=[], median_ms=sum(times), forms=[dict(median_ms=t) for t in times])
        if args[-1] == "cpu16":
            checked.extend(f.target for f in args[2])
            assert all(not f.random for f in args[2])
        return controlled(function, *args)

    monkeypatch.setattr(auto, "isolated", invoke)
    data, rows = run(src, "--inputs", tmp_path, "--shortest", 4, *(["--unmeasured"] if allow else []))
    assert checked == (["16", "8"] if allow else [])
    assert "not measured" in (tmp_path / "out" / "report.md").read_text()
    assert "Form 8" in data["status"] and "2×" in data["status"]
    for text in [capsys.readouterr().out, (tmp_path / "out" / "report.md").read_text()]:
        assert "| 4 (random) | 100 | 10 |" in text
        assert "| 8 | 100 | 50 |" in text


def test_missing_original_form_is_unmeasured(tmp_path, monkeypatch, controlled):
    src = tmp_path / "multi.tflite"
    one = fc(tmp_path / "one")
    auto.join(src, [f"A={one}", f"B={one}"])
    case = tmp_path / "sample.npz"
    np.savez(case, **{"A/x": np.ones((5, 4), "f")})
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src, "--inputs", case)
    assert "not measured" in rows["cpu16"]["result"] and "command" not in rows["cpu16"]
    assert data["file"] is None


def cpu16_commands(data, rows):
    offer = rows["cpu16"]
    repair, check = [shlex.split(offer[key])[3:] for key in ("command", "check")]
    assert check[:6] == ["check", *repair[1:3], "--backend", "cpu16", "--inputs"]
    assert any(offer["check"] in note for note in data["notes"])
    assert cli(*repair) == 0
    assert cli(*check) == 0
    return repair[repair.index("--inputs") + 1:], [arg for arg in check[6:] if arg.endswith(".npz")]


@pytest.mark.parametrize("explicit", [True, False])
def test_cpu16_holds_out_cases(tmp_path, monkeypatch, controlled, explicit):
    src = fc(tmp_path / "model.tflite")
    train, held = tmp_path / "train.npz", tmp_path / ("other.npz" if explicit else "held.npz")
    np.savez(train, x=np.ones((5, 4), "f"))
    np.savez(held, x=np.full((5, 4), 2, "f"))
    monkeypatch.setattr(auto, "SPEED", ())
    args = [train, "--check-inputs", held] if explicit else [tmp_path]
    data, rows = run(src, "--inputs", *args)
    assert len(rows["cpu16"]["outputs"]) == 2
    assert cpu16_commands(data, rows) == ([str(train)], [str(held)])


@pytest.mark.parametrize("train_length", [5, 12])
def test_cpu16_held_short_forms(tmp_path, monkeypatch, controlled, train_length):
    src = fc(tmp_path / "model.tflite", length=16)
    for name, length in (("train", train_length), ("held", 6)):
        x = np.zeros((16, 4), "f")
        x[:length] = length
        np.savez(tmp_path / f"{name}.npz", x=x, valid=length)
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto, "time_pair", lambda row, *a, **k: row.update(before=100, after=50))
    data, rows = run(src, "--inputs", tmp_path)
    train, held = cpu16_commands(data, rows)
    assert len(train) == (2 if train_length == 5 else 1) and len(held) == 2
    for path in train + held:
        with np.load(path) as case:
            key, = case.files
            length = int(key.split("/")[0])
            assert case[key].shape == (length, 4)
            assert Path(path).name.startswith("held") == (case[key][0, 0] == 6)
            assert (path in held) == (case[key][0, 0] == 6)


def test_cpu16_only_held_for_one_signature(tmp_path, monkeypatch, controlled):
    src = tmp_path / "multi.tflite"
    one = fc(tmp_path / "one")
    auto.join(src, [f"A={one}", f"B={one}"])
    np.savez(tmp_path / "train.npz", **{"A/x": np.ones((5, 4), "f")})
    np.savez(tmp_path / "held.npz", x=np.full((5, 4), 2, "f"))
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src, "--inputs", tmp_path)
    assert "--unmeasured" in rows["cpu16"]["command"] and "--unmeasured" not in rows["cpu16"]["check"]
    assert cpu16_commands(data, rows) == ([str(tmp_path / "train.npz")], [str(tmp_path / "held.npz")])


@pytest.mark.parametrize("key", ["A", "B", "C"])
def test_explicit_cpu16_holds_out_cases(tmp_path, monkeypatch, controlled, key):
    src = tmp_path / "multi.tflite"
    one = fc(tmp_path / "one")
    auto.join(src, [f"A={one}", f"B={one}"])
    train, held = tmp_path / "train.npz", tmp_path / "held.npz"
    np.savez(train, **({"x": np.ones((5, 4), "f")} if key == "C" else {"A/x": np.ones((5, 4), "f")}))
    np.savez(held, **{f"{'A' if key == 'C' else key}/x": np.full((5, 4), 2, "f")})
    monkeypatch.setattr(auto, "SPEED", ())
    data, _ = run(src, "--inputs", train, "--check-inputs", held, "--backend", "cpu16")
    note, = [n for n in data["notes"] if "file with the mark" in n]
    check, = [n for n in data["notes"] if "held inputs" in n]
    mark = shlex.split(note[note.index("Add it with ") + 12:])[3:]
    check = shlex.split(check[check.index("separately. ") + 12:])[3:]
    assert mark[mark.index("--inputs") + 1:] == [str(train)] and str(held) in check
    assert ("--unmeasured" in mark) == (key != "C") and "--unmeasured" in check
    assert cli(*mark) == cli(*check) == 0


def test_replayed_fit16_keeps_unmeasured_signature(tmp_path, monkeypatch, controlled):
    from test_fit16 import residual

    one = residual().save(tmp_path / "one.tflite")
    src = tmp_path / "multi.tflite"
    auto.join(src, [f"A={one}", f"B={one}"])
    case = tmp_path / "train.npz"
    np.savez(case, **{"A/x": np.full((1, 4), 16, "f")})
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src, "--inputs", case, "--backend", "cpu16")
    assert "no inputs for B" in rows["fit16"]["change"] and "--unmeasured" in rows["fit16"]["command"]
    folder, *steps = data["commands"]
    Path(shlex.split(folder)[1]).mkdir()
    for command in steps:
        assert not command.startswith("uv") or cli(*shlex.split(command)[3:]) == 0


@pytest.mark.parametrize("backend,passes", [
    ("cpu", False), ("cpu16", False), ("gpu32", False), ("gpu16", True), ("gpu16", False),
])
def test_attention_blocks_repair(tmp_path, monkeypatch, controlled, backend, passes):
    from test_fuse_attention import attention, compare

    b = attention(t=3, n=1, s=3072, split_k=False, center=False)
    src = b.save(tmp_path / "long attention.tflite")
    case = tmp_path / "case.npz"
    rng = np.random.default_rng(5)
    np.savez(case, **{str(i): rng.standard_normal(b.dims(i), dtype=np.float32) for i in b.graph.inputs})
    assert "attention-blocks" not in auto.SPEED
    monkeypatch.setattr(auto, "SPEED", ("attention",))
    monkeypatch.setattr(auto.Run, "lengths", lambda self: None)

    def repair(step, old, new, cases):
        if step == "norm":
            # Leave a redundant repair for auto to prune.
            new.write_bytes(old.read_bytes())
            return "one norm"
        return None

    def check(function, *args):
        if function == auto.measure or args[3] == "cpu" and backend != "cpu":
            return controlled(function, *args)
        _, candidate, _, device = args
        db = 90 if device != backend or passes or candidate.stem == "attention-blocks" else 10
        return dict(db=db, exercised=True, outputs=[])

    monkeypatch.setattr(auto, "rewrite", repair)
    monkeypatch.setattr(auto, "isolated", check)
    data, rows = run(src, "--backend", backend, "--inputs", case, code=0 if backend == "gpu16" else 1)
    if backend != "gpu16" or passes:
        assert "attention-blocks" not in rows
        return
    assert list(rows).index("norm") < list(rows).index("attention-blocks") < list(rows).index("attention")
    assert rows["attention-blocks"]["result"] == "agrees"
    assert "turns" not in rows["attention-blocks"] and rows["without norm"]["result"] == "agrees"
    assert rows["norm"]["result"] == "not needed"
    assert data["file"] and "repaired" in data["status"]
    out = tmp_path / "out"
    compare(src, out / data["file"])
    mkdir, command, copy = map(shlex.split, data["commands"])
    assert command[3:5] == ["fuse", str(src)]
    assert command[6:] == ["--parts", "attention-blocks", "--inputs", str(case)]
    subprocess.run(mkdir, check=True)
    assert cli(*command[3:]) == 0
    subprocess.run(copy, check=True)
    assert (out / data["file"]).read_bytes() == (out / "replay" / data["file"]).read_bytes()

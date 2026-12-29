"""Regression cases for published files, probes and timing reports."""
import errno

import numpy as np
import pytest

from faster_tflite import auto, model
from faster_tflite.cut import compare_on_random_inputs, cut
from faster_tflite.model import OP, TYPE, has_cpu16, schema as S
from test_auto import controlled, run
from test_cut import small_graph
from test_split import matmul
from test_tool import Builder, cli, fc


def test_partial_cut_rechecks_returned_cases(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, (16,))
    mean = add(OP.MEAN, [x, const("axis", [0])], (), S.ReducerOptionsT())
    src, dst = files(add(OP.RELU, [add(OP.NEG, [mean], ())], ()))
    cut(src, dst, 16, 8)
    details = {}
    rows, limit = compare_on_random_inputs(src, dst, "main", 16, None, (8, 6), 60, details=details)
    assert any(metrics[0] < 60 for _, _, metrics in rows)
    assert not limit and not details["cases"]


def test_expired_mid_repair(tmp_path, monkeypatch, controlled):
    src = matmul((2, 3, 4), (2, 4, 38)).save(tmp_path / "overflow.tflite")
    np.savez(tmp_path / "in.npz", a=np.full((2, 3, 4), 500, "f"), b=np.full((2, 4, 38), 500, "f"))
    clock = [0]
    monkeypatch.setattr(auto, "monotonic", lambda: clock[0])
    rewrite = auto.rewrite

    def stop(step, *args):
        if step == "split":
            clock[0] = 61
        return rewrite(step, *args)

    monkeypatch.setattr(auto, "rewrite", stop)
    data, rows = run(src, "--inputs", tmp_path, "--backend", "cpu16", "--minutes", 1)
    assert rows["split"]["db"] == "-inf"
    assert not data["file"]


def test_interrupted_join_needs_comparison(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "full.tflite", length=16)
    wrong = fc(tmp_path / "wrong.tflite", length=8, scale=2)
    monkeypatch.setattr(auto, "SPEED", ())
    join = auto.join

    def swapped(dst, specs):
        join(dst, [specs[0], f"8={wrong}"])

    def timing(row, *args, **kwargs):
        if row["step"] == "cut 16=4":
            raise KeyboardInterrupt
        row.update(before=100, after=50)

    monkeypatch.setattr(auto, "join", swapped)
    monkeypatch.setattr(auto, "time_pair", timing)
    data, rows = run(src, "--shortest", 4, code=130)
    assert not data["file"]


@pytest.mark.parametrize("when", ["during", "after", "full"])
def test_save_failure(tmp_path, monkeypatch, controlled, when):
    src = fc(tmp_path / "full.tflite", length=16)
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto, "time_pair", lambda row, *a, **k: row.update(before=100, after=50))
    publish = model.publish
    copy = auto.shutil.copyfile

    def interrupt(temp, dst):
        publish(temp, dst)
        if when == "after" and dst.name == "full.new.tflite":
            raise KeyboardInterrupt

    def copyfile(src, dst):
        if when == "full":
            raise OSError(errno.ENOSPC, "disk full")
        if when == "during":
            monkeypatch.setattr(auto.shutil, "copyfile", copy)
            dst.write_bytes(b"partial")
            raise KeyboardInterrupt
        return copy(src, dst)

    monkeypatch.setattr(model, "publish", interrupt)
    monkeypatch.setattr(auto.shutil, "copyfile", copyfile)
    data, rows = run(src, code=1 if when == "full" else 130)
    if when == "full":
        assert not data["file"] and "disk full" in rows["final check"]["result"]
    else:
        assert data["file"] in data["status"]
        assert list(model.Model(tmp_path / "out" / data["file"]).signatures) == ["16", "8"]


def test_final_speed_threshold(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "full.tflite", length=16)
    monkeypatch.setattr(auto, "SPEED", ())

    def timing(row, *args, **kwargs):
        row.update(before=100, after=99.99 if row["step"] == "final check" else 50)

    monkeypatch.setattr(auto, "time_pair", timing)
    data, rows = run(src)
    assert data["file"] == "full.new.tflite" and "with shorter forms" in data["status"] and "faster" not in data["status"]


def test_cpu16_mixed_signature_cases(tmp_path):
    src = fc(tmp_path / "a")
    multi = tmp_path / "multi"
    auto.join(multi, [f"A={src}", f"B={src}"])
    case = tmp_path / "case.npz"
    np.savez(case, x=np.full((5, 4), 60000, "f"), **{"A/x": np.ones((5, 4), "f")})
    assert cli("cpu16", multi, tmp_path / "marked", "--inputs", case) == 2
    assert not (tmp_path / "marked").exists()
    extra = tmp_path / "b.npz"
    np.savez(extra, **{"B/x": np.ones((5, 4), "f")})
    assert cli("check", multi, multi, "--inputs", case, extra, "--backend", "cpu16") == 1
    assert cli("time", multi, "--inputs", case, "--rounds", 1, "--output", tmp_path / "time.json") == 0


def test_stored_hybrid_candidate(tmp_path):
    b = Builder()
    x = b.tensor("x", (1, 4))
    w = b.tensor("w", (1, 4), TYPE.INT8, np.array([0, 1, 0, 0], np.int8))
    b.graph.tensors[w].quantization = S.QuantizationParametersT(scale=[1.], zeroPoint=[0])
    y = b.tensor("y", (1, 1))
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    src = b.save(tmp_path / "hybrid")
    case = tmp_path / "case.npz"
    np.savez(case, x=np.array([[1., .001, 0, 0]], "f"))
    assert cli("check", src, src, "--backend", "cpu16", "--inputs", case) == 1
    assert cli("cpu16", src, tmp_path / "marked", "--inputs", case) == 2


def test_original_must_pass_cpu_floor(tmp_path, controlled):
    b = Builder()
    x = b.tensor("x", (1, 4))
    w = b.tensor("w", (2, 4), TYPE.INT8, np.array([[-8, -1, 2, 7], [0, 1, 3, 4]], np.int8))
    b.graph.tensors[w].quantization = S.QuantizationParametersT(scale=[.25, 2.], zeroPoint=[0, 0])
    y = b.tensor("y", (1, 2))
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    src = b.save(tmp_path / "hybrid")
    np.savez(tmp_path / "v.npz", x=np.array([[1., .002, .003, .004]], "f"))
    data, rows = run(src, "--inputs", tmp_path, "--min-db", 30, code=1)
    assert 30 < rows["original"]["db"] < 60
    assert data["min_db"] == 60 and "lift" not in rows


@pytest.mark.parametrize("pipeline", [False, True])
def test_fit16_judges_int8_weights_as_a_gpu(tmp_path, pipeline, capsys):
    """A GPU keeps the activations in floats. On a CPU, a check has to judge the stored file, and cpu16 refuses it."""
    from test_fit16 import scalar

    b = Builder()
    x = b.tensor("x", (1, 4))
    w = b.tensor("w", (1, 4), TYPE.INT8, np.array([0, 16, 0, 0], np.int8))
    b.graph.tensors[w].quantization = S.QuantizationParametersT(scale=[1.], zeroPoint=[0])
    a, y = b.tensor("a", (1, 1)), b.tensor("y", (1, 1))
    b.op(OP.FULLY_CONNECTED, [x, w, -1], a, S.FullyConnectedOptionsT())
    b.op(OP.MUL, [a, scalar(b, 1/128)], y)
    b.graph.inputs, b.graph.outputs = [x], [y]
    src = b.save(tmp_path / "qfit.tflite")
    cal, held = tmp_path / "train.npz", tmp_path / "held.npz"
    np.savez(cal, x=np.full((1, 4), 2048, "f"))
    np.savez(held, x=np.array([[1., .001, 0, 0]], "f"))
    out = tmp_path / "out"
    if pipeline:
        assert cli("fit16", src, "--inputs-dir", tmp_path, "--out-dir", out) == 0
        out = out / src.name
    else:
        assert cli("fit16", src, out, "--inputs", cal, "--check-inputs", held) == 0
    capsys.readouterr()
    assert cli("check", src, out, "--backend", "cpu16", "--inputs", held) == 1
    assert "  0.00 dB" in capsys.readouterr().out
    assert cli("cpu16", out, tmp_path / "marked", "--inputs", held) == 2
    assert "8-bit weights" in capsys.readouterr().err


def test_held_inputs_do_not_change_routing(tmp_path, monkeypatch, controlled):
    monkeypatch.chdir(tmp_path)
    src = fc(tmp_path / "long.tflite", length=16)
    np.savez("cal.npz", x=np.ones((16, 4), "f"), valid=4)
    np.savez("hold.npz", x=np.ones((16, 4), "f"), valid=16)
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto, "time_pair", lambda row, *a, **k: row.update(before=100, after=50))
    data, rows = run(src, "--inputs", "cal.npz", "--check-inputs", "hold.npz")
    assert "Form 8" in data["status"]
    assert len(rows["final check"]["outputs"]) == 3


def test_interrupt_before_loading(tmp_path, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(auto, "split_cases", interrupted)
    data, rows = run(fc(tmp_path / "model"), code=130)
    assert not rows and not data["file"]


def test_noisy_timing(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "test")
    monkeypatch.setattr(auto, "SPEED", ("half",))
    medians = iter([1.9209, 1.2778, 1.5278, 1.5657] * 2)

    def invoke(function, *args):
        if function == auto.measure:
            return dict(samples_ms=[], median_ms=next(medians))
        return controlled(function, *args)

    monkeypatch.setattr(auto, "isolated", invoke)
    data, rows = run(src)
    assert rows["half"]["result"] != "faster"
    assert not data["file"]


def test_hybrid_pick_prints_only_name(tmp_path, capsys):
    src = fc(tmp_path / "model")
    assert cli("int8", src, tmp_path / "w") == 0
    capsys.readouterr()
    assert cli("pick", tmp_path / "w", "--lengths", 5, 4) == 0
    assert capsys.readouterr().out == "main\n"


def _slow_exit():
    from multiprocessing.util import Finalize
    import time
    Finalize(None, time.sleep, args=[3], exitpriority=1)
    return 7


def test_worker_timeout_includes_shutdown():
    with pytest.raises(model.Error, match="Time limit"):
        auto.isolated(_slow_exit, timeout=2)


def test_silent_short_copy(tmp_path, monkeypatch, controlled):
    src = fc(tmp_path / "long.tflite", length=16)
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto, "time_pair", lambda row, *a, **k: row.update(before=100, after=50))
    monkeypatch.setattr(auto.shutil, "copyfile", lambda src, dst: dst.write_bytes(src.read_bytes()[:8]))
    data, rows = run(src, code=1)
    assert not data["file"]


def test_shared_graph_integer_inputs(tmp_path, monkeypatch, controlled):
    from copy import deepcopy
    b, ids, const, add, files = small_graph(tmp_path, (16,), TYPE.INT32)
    table = const("table", [0., 1., 2., 3.], TYPE.FLOAT32)
    y = add(OP.GATHER, [table, ids], (16,), S.GatherOptionsT())
    src, _ = files(y)
    alias = deepcopy(b.model.signatureDefs[0])
    alias.signatureKey = b"other"
    b.model.signatureDefs.append(alias)
    b.save(src, named=False)
    np.savez(tmp_path / "one.npz", **{"main/x": np.ones(16, np.int32)})
    monkeypatch.setattr(auto, "SPEED", ())
    data, rows = run(src, "--inputs", tmp_path, "--backend", "cpu16")
    assert [o["signature"] for o in rows["original"]["outputs"]] == ["main", "other", "other"]
    assert any("other" in note and "random" in note for note in data["notes"])
    assert not any(name.startswith("cut") for name in rows)


@pytest.mark.parametrize("medians,attempts,before,after", [
    ([10, 5, 5.2, 10.4], 1, 10, 5.2),                              # quiet: no second attempt
    ([10, 5, 11, 10, 10, 9, 9.3, 10], 2, 10, 9.3),                 # the second is quieter
    ([10, 9, 9, 12, 10, 5, 9, 10], 2, 10, 9),                      # the second looks faster, but the first is quieter
])
def test_noisy_timing_is_repeated(monkeypatch, medians, attempts, before, after):
    answers = iter(medians)
    monkeypatch.setattr(auto, "isolated", lambda *args: dict(samples_ms=[1] * args[4], median_ms=next(answers), forms=[]))
    row = {}
    auto.time_pair(row, "old", "new", [], "cpu", 12)
    assert (row["before"], row["after"], len(row["turns"])) == (before, after, 4)
    assert len(list(answers)) == len(medians) - 4 * attempts


@pytest.mark.parametrize("rounds,seconds,step,expected", [(12, 0, 1, 12), (2, .25, 1/64, 6), (12, .25, 1, 12), (2, .25, 0, 500)])
def test_fast_model_gets_more_rounds(tmp_path, monkeypatch, rounds, seconds, step, expected):
    clock = [0]

    def tick():
        clock[0] += step
        return clock[0]

    src = fc(tmp_path / "model")
    form, = auto.full_forms(model.Model(src), [], tmp_path)
    monkeypatch.setattr(auto, "perf_counter", tick)
    result = auto.measure(src, [form], "cpu", rounds, True, seconds)
    assert len(result["samples_ms"]) == len(result["forms"][0]["samples_ms"]) == expected


def test_every_turn_runs_the_same_rounds(monkeypatch):
    asked = []

    def turn(function, path, forms, backend, rounds, original, seconds):
        asked.append((rounds, seconds))
        return dict(samples_ms=[1] * max(rounds, 40 if seconds else 0), median_ms=1, forms=[])

    monkeypatch.setattr(auto, "isolated", turn)
    auto.time_pair({}, "old", "new", [], "cpu", 12)
    assert asked == [(12, auto.TURN_SECONDS), (40, 0), (40, 0), (40, 0)]


def test_printed_mark_command_runs(tmp_path, monkeypatch, controlled, capsys):
    import shlex
    src = fc(tmp_path / "long.tflite", length=16)
    np.savez(tmp_path / "case.npz", x=np.ones((16, 4), "f"), valid=4)
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto, "time_pair", lambda row, *a, **k: row.update(before=100, after=50))
    data, _ = run(src, "--inputs", tmp_path / "case.npz", "--backend", "cpu16")
    assert len(model.Model(tmp_path / "out" / data["file"]).signatures) > 1
    command, = [note.split("Add it with ")[1] for note in data["notes"] if "Add it with" in note]
    assert cli(*shlex.split(command)[3:]) == 0
    assert has_cpu16(model.Model(tmp_path / "out" / "long.cpu16.tflite").model)
    assert "node" not in data["machine"]


def test_printed_mark_with_partial_signature_coverage(tmp_path, monkeypatch, controlled):
    import shlex
    one = fc(tmp_path / "one")
    src = tmp_path / "multi.tflite"
    auto.join(src, [f"A={one}", f"B={one}"])
    case = tmp_path / "sample.npz"
    np.savez(case, **{"A/x": np.ones((5, 4), "f")})
    monkeypatch.setattr(auto, "SPEED", ())
    data, _ = run(src, "--inputs", case, "--backend", "cpu16", "--min-db", 35)
    command, = [note.split("Add it with ")[1] for note in data["notes"] if "Add it with" in note]
    assert "--min-db 35" in command
    assert cli(*shlex.split(command)[3:]) == 0
    assert has_cpu16(model.Model(tmp_path / "out" / "multi.cpu16.tflite").model)


def test_worker_timeout_counts_steps():
    """After a stop of the process, the clock has jumped, but only the step that was interrupted counts."""
    from types import SimpleNamespace
    from faster_tflite.worker import _answered
    for answers, expected in (([False, False, True], True), ([False] * 3, False)):
        steps, left = [], iter(answers)
        assert _answered(SimpleNamespace(poll=lambda seconds: steps.append(seconds) or next(left)), 2.5) == expected
        assert steps == [1, 1, .5]

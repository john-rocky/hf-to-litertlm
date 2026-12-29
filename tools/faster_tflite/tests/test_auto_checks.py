"""Regression cases for published files, probes and timing reports."""
import errno
from importlib import import_module

import numpy as np
import pytest

from faster_tflite import auto, model
from faster_tflite.accept import output_metrics
from faster_tflite.cut import compare_on_random_inputs, cut
from faster_tflite.model import OP, TYPE, Model, has_cpu16, schema as S
from faster_tflite.runtime import CpuRunner
from test_auto import controlled, lookahead, run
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


def test_original_must_pass_cpu_floor(tmp_path, monkeypatch, controlled):
    def noisy(function, *args):
        result = controlled(function, *args)
        if function == auto.compare:
            result["db"] = 45
        return result

    monkeypatch.setattr(auto, "isolated", noisy)
    data, rows = run(fc(tmp_path / "model.tflite"), "--min-db", 30, code=1)
    assert rows["original"]["result"] == "answers differ" and "Stopped before tuning" in data["status"]
    assert data["min_db"] == 60 and "lift" not in rows


def test_kernels_that_round_8_bit_weights_apart_do_not_stop_auto(tmp_path, controlled):
    b = Builder()
    x = b.tensor("x", (1, 4))
    w = b.tensor("w", (2, 4), TYPE.INT8, np.array([[-8, -1, 2, 7], [0, 1, 3, 4]], np.int8))
    b.graph.tensors[w].quantization = S.QuantizationParametersT(scale=[.25, 2.], zeroPoint=[0, 0])
    y = b.tensor("y", (1, 2))
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT())
    b.graph.inputs, b.graph.outputs = [x], [y]
    src = b.save(tmp_path / "hybrid")
    np.savez(tmp_path / "v.npz", x=np.array([[1., .002, .003, .004]], "f"))
    values = dict(x=np.array([[1., .002, .003, .004]], "f"))
    source = Model(src)
    sig, = source.signatures.values()
    plain, fast = (CpuRunner(source, sig, reference=r).call(values)["y"] for r in (True, False))
    assert 30 < output_metrics(plain, fast)[0] < 60
    data, rows = run(src, "--inputs", tmp_path)
    assert rows["original"]["db"] == "inf" and rows["original"]["result"] == "agrees"
    assert data["min_db"] == 60 and "lift" in rows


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


@pytest.fixture
def quick_forms(monkeypatch):
    """Run the actual comparisons. The time of a call grows with the length of the form in the file."""
    def turn(function, *args):
        if function == auto.compare:
            return function(*args)
        file = Model(args[0])

        def length(form):
            sig = file.signatures.get(form.target) or file.signatures[form.key]
            return model.shape(file.model.subgraphs[sig.graph].tensors[sig.inputs["x"]])[0]

        ms = [100 if args[0].name == "full.tflite" else 6 * length(form) for form in args[1]]
        return dict(samples_ms=[], median_ms=sum(ms), forms=[dict(median_ms=m) for m in ms])

    monkeypatch.setattr(auto, "isolated", turn)
    monkeypatch.setattr(auto, "SPEED", ())


def short_inputs(tmp_path, *counts):
    for n in counts:
        x = np.zeros(16, "f")
        x[:n] = np.arange(1, n + 1)
        np.savez(tmp_path / f"case{n}.npz", x=x, valid=n)
    return [tmp_path / f"case{n}.npz" for n in counts]


def cut_and_auto(src, *options, inputs):
    """What `cut` prints for a form of 8, and what `auto` does."""
    assert cli("cut", src, src.with_name("short"), "16=8", "--inputs", *inputs) == 0
    return run(src, *options, "--inputs", *inputs)


def test_short_inputs_do_not_prove_a_full_form(tmp_path, quick_forms, capsys):
    """The form for 8 is right up to 7 entries. An input of 5 agrees and says nothing about 8."""
    src = lookahead(tmp_path)
    data, rows = cut_and_auto(src, inputs=short_inputs(tmp_path, 3, 5))
    assert "USE IT UP TO 7 REAL ENTRIES" in capsys.readouterr().out
    assert rows["cut 16=8"]["limit"] == 7 and rows["cut 16=8"]["result"] == "faster"
    names = set(Model(tmp_path / "out" / data["file"]).signatures)
    assert names >= {"16", "7"} and "8" not in names


def test_an_input_past_the_limit_does_not_cost_the_form(tmp_path, quick_forms, capsys):
    """An input of 8 fills the form and fails. The form stays for the shorter ones."""
    src = lookahead(tmp_path)
    data, rows = cut_and_auto(src, inputs=short_inputs(tmp_path, 3, 5, 8))
    text = capsys.readouterr().out
    assert "FAIL" in text and "USE IT UP TO 7 REAL ENTRIES" in text
    assert rows["cut 16=8"]["limit"] == 7 and rows["cut 16=8"]["result"] == "faster" and rows["cut 16=8"]["db"] == "inf"
    used = {(o["signature"], o["case"].rsplit("/")[-1]) for o in rows["final check"]["outputs"]}
    assert ("7", "case5.npz") in used and ("7", "case8.npz") not in used and ("16", "case8.npz") in used


def test_repeated_inputs_keep_the_kind_of_each(tmp_path):
    builder, x, const, add, files = small_graph(tmp_path, (1, 8, 2))
    more = dict(added=((1, 1, 8), TYPE.FLOAT32), ids=((1, 8), TYPE.INT32), positions=((1, 8), TYPE.INT32),
                length=((2, 1), TYPE.INT32), speaker=((1,), TYPE.INT32))
    for label, (dims, kind) in more.items():
        builder.graph.inputs.append(builder.tensor(label, dims, kind))
    src, _ = files(add(OP.ADD, [x, const("one", 1, TYPE.FLOAT32)], (1, 8, 2), S.AddOptionsT()))
    source, module = Model(src), import_module("faster_tflite.cut")
    sig = source.signatures["main"]
    values = dict(x=np.zeros((1, 8, 2), "f"), added=np.full((1, 1, 8), -1e4, "f"), ids=np.zeros((1, 8), "i4"),
                  positions=np.arange(8, dtype="i4")[None], length=np.array([[3], [3]], "i4"), speaker=np.array([1], "i4"))
    values["x"][0, :3], values["added"][..., :3], values["ids"][0, :3] = [[1, 2], [3, 4], [5, 6]], 0, [7, 5, 7]
    made = module.repeated(source, sig, module._axes(source, sig, 8, None), values, 3, 5)
    assert made["x"][0].tolist() == [[1, 2], [3, 4], [5, 6], [1, 2], [3, 4], [0, 0], [0, 0], [0, 0]]
    assert made["added"][0, 0].tolist() == [0] * 5 + [-1e4] * 3
    assert made["ids"][0].tolist() == [7, 5, 7, 7, 5, 0, 0, 0]
    assert made["positions"][0].tolist() == list(range(8))
    assert made["length"].tolist() == [[5], [5]] and made["speaker"].tolist() == [1]
    assert values["x"][0, 3:].sum() == 0 and all(made[k].dtype == v.dtype for k, v in values.items())


@pytest.mark.parametrize("counts", [(3, 5), (3, 5, 7, 8)])
def test_a_limit_has_to_hold_on_the_backend_too(tmp_path, monkeypatch, quick_forms, counts):
    """The form for 8 is right up to 7 entries on a CPU, and up to 6 on this GPU."""
    src, turn = lookahead(tmp_path), auto.isolated

    def backend(function, *args):
        if function != auto.compare:
            return turn(function, *args)
        result = turn(function, *args[:3], "cpu")
        if args[3] == "gpu16":
            for form in args[2]:
                late = {name for name, _, valid in form.cases if form.new == 8 and valid > 6}
                for output in result["outputs"]:
                    if output["signature"] == form.target and output["case"] in late:
                        output["db"] = result["db"] = 0
        return result

    monkeypatch.setattr(auto, "isolated", backend)
    data, rows = run(src, "--backend", "gpu16", "--inputs", *short_inputs(tmp_path, *counts))
    assert rows["cut 16=8"]["limit"] == 6 and rows["cut 16=8"]["result"] == "faster"
    names = set(Model(tmp_path / "out" / data["file"]).signatures)
    assert names >= {"16", "6"} and not names & {"7", "8"}


def test_the_mask_of_the_app_decides_the_limit(tmp_path, quick_forms, capsys):
    """The model looks past the end only if a mask of 0 and 1 has more than five real entries. The input has five."""
    builder, x, const, add, files = small_graph(tmp_path, (16,))
    mask = builder.tensor("mask", (16,))
    builder.graph.inputs.append(mask)
    total = add(OP.SUM, [mask, const("axis", [0])], (), S.ReducerOptionsT())
    positive = add(OP.GREATER, [total, const("five", 5, TYPE.FLOAT32)], (), dtype=TYPE.BOOL)
    scale = add(OP.CAST, [positive], (), S.CastOptionsT(inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32))
    table = add(OP.ADD, [x, const("ones", np.ones(16), TYPE.FLOAT32)], (16,), S.AddOptionsT())
    later = add(OP.STRIDED_SLICE, [table, const("begin", [1]), const("end", [0]), const("step", [1])],
                (15,), S.StridedSliceOptionsT(endMask=1))
    shifted = add(OP.PAD, [later, const("right", [[0, 1]])], (16,), S.PadOptionsT())
    src, dst = files(add(OP.ADD, [x, add(OP.MUL, [shifted, scale], (16,), S.MulOptionsT())], (16,), S.AddOptionsT()))
    [case] = short_inputs(tmp_path, 5)
    values = dict(np.load(case), mask=(np.arange(16) < 5).astype("f"))
    np.savez(case, **values)
    assert cli("cut", src, dst, "16=8", "--inputs", case) == 0
    assert "USE IT UP TO 7 REAL ENTRIES" in capsys.readouterr().out


@pytest.fixture
def no_longer_run(monkeypatch):
    def fail(*_):
        raise RuntimeError("The model does not take this input")
    monkeypatch.setattr(import_module("faster_tflite.cut"), "repeated", fail)


def test_a_failed_longer_run_keeps_what_the_inputs_showed(tmp_path, quick_forms, no_longer_run, capsys):
    data, rows = cut_and_auto(lookahead(tmp_path), "--shortest", 4, inputs=short_inputs(tmp_path, 4))
    assert "USE IT UP TO 4 REAL ENTRIES" in capsys.readouterr().out
    assert rows["cut 16=8"]["limit"] == 4 and rows["cut 16=8"]["result"] == "faster"
    assert rows["cut 16=4"]["result"] == "answers differ"
    assert set(Model(tmp_path / "out" / data["file"]).signatures) == {"16", "4"}


@pytest.mark.parametrize("count", [3, 4])
def test_the_shortest_form_for_a_limit_is_kept(tmp_path, quick_forms, no_longer_run, count):
    _, x, const, add, files = small_graph(tmp_path, (16,))
    src, _ = files(add(OP.ADD, [x, const("one", 1, TYPE.FLOAT32)], (16,), S.AddOptionsT()))
    data, rows = run(src, "--shortest", 4, "--inputs", *short_inputs(tmp_path, count))
    assert rows["cut 16=8"]["result"] == ("faster" if count == 4 else "not filled")
    made = Model(tmp_path / "out" / data["file"])
    assert set(made.signatures) == {"16", str(count)}
    form = made.signatures[str(count)]
    assert model.shape(made.model.subgraphs[form.graph].tensors[form.inputs["x"]]) == (4,)


def test_a_form_does_not_take_the_name_of_another(tmp_path, quick_forms):
    src, both = lookahead(tmp_path), tmp_path / "both" / "full.tflite"
    both.parent.mkdir()
    assert cli("join", both, f"main={src}", f"main-16-7={src}") == 0
    data, _ = run(both)
    assert {"main", "main-16-7", "main-16-7-new"} <= set(Model(both.parent / "out" / data["file"]).signatures)

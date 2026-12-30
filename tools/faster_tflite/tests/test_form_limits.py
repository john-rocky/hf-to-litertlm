"""Real-entry limits across simultaneous cuts, named forms, auto and bundles."""

import json

import numpy as np
import pytest

from faster_tflite import Buckets, auto, cut
from faster_tflite.model import Model, OP, TYPE, append_tensor, operation, schema as S, shape, write_verified
from faster_tflite.transforms import join
from test_auto import lookahead, run
from test_auto_checks import no_longer_run, quick_forms, short_inputs
from test_bundle import pack, read_bundle
from test_cut import small_graph
from test_tool import Builder, cli


@pytest.fixture
def convolution(tmp_path):
    """The last window reads a one in the full model and implicit zero in the short model."""
    _, x, const, add, files = small_graph(tmp_path, (16,))
    biased = add(OP.ADD, [x, const("one", 1, TYPE.FLOAT32)], (16,), S.AddOptionsT())
    dims = (1, 16, 1, 1)
    frames = add(OP.RESHAPE, [biased], dims, S.ReshapeOptionsT(newShape=list(dims)))
    kernel = const("kernel", np.ones((1, 3, 1, 1)), TYPE.FLOAT32)
    opts = S.Conv2DOptionsT(padding=S.Padding.SAME, strideH=1, strideW=1)
    return files(add(OP.CONV_2D, [frames, kernel, const("bias", [0], TYPE.FLOAT32)], dims, opts))


@pytest.mark.parametrize("named", [False, True])
def test_convolution_limit(tmp_path, convolution, named, capsys):
    src, dst = convolution
    args = ["16=8"]
    if named:
        spec = tmp_path / "forms.json"
        spec.write_text('{"voice": {"16": 8}}')
        args = ["--forms", spec]
    assert cli("cut", src, dst, *args, "--inputs", *short_inputs(tmp_path, 5, 8)) == 0
    text = capsys.readouterr().out
    assert "FAIL" in text and "USE IT UP TO 7 REAL ENTRIES" in text
    assert list(Model(dst).signatures) == (["main", "voice"] if named else ["main"])


def test_several_lengths_in_one_cut(tmp_path, convolution, capsys):
    src, dst = convolution
    assert cli("cut", src, dst, "16=8,4", "--inputs", *short_inputs(tmp_path, 3, 5)) == 0
    assert "USE IT UP TO 3 REAL ENTRIES" in capsys.readouterr().out
    model = Model(dst)
    assert {k: tuple(shape(model.model.subgraphs[s.graph].tensors[s.inputs["x"]])) for k, s in model.signatures.items()} == {
        "16": (16,), "7": (8,), "3": (4,)}
    assert Buckets(dst).pick(4) == "7" and Buckets(dst).pick(8) == "16"

    both = tmp_path / "both.tflite"
    join(both, [f"voice={src}", f"other={src}"])
    assert cli("cut", both, tmp_path / "no.tflite", "16=8,4") == 2
    assert "Choose --signature from voice, other" in capsys.readouterr().err
    assert cli("cut", both, tmp_path / "more.tflite", "16=8,4", "--signature", "voice") == 0
    assert set(Model(tmp_path / "more.tflite").signatures) == {"voice", "other", "voice-16-7", "voice-16-3"}
    for wrong in (["16=8,8"], ["16=8,4", "8=4"], ["16=8,"], ["16=8,x"]):
        assert cli("cut", src, tmp_path / "wrong.tflite", *wrong) == 2

def test_convolution_without_valid_compares_the_last_window(tmp_path, convolution):
    src, dst = convolution
    case = tmp_path / "all.npz"
    np.savez(case, x=np.zeros(16, "f"))
    assert cli("cut", src, dst, "16=8", "--inputs", case) == 1
    assert not dst.exists() and dst.with_suffix(".failed.tflite").exists()


def test_auto_convolution_limit(tmp_path, convolution, quick_forms):
    src, _ = convolution
    data, rows = run(src, "--inputs", *short_inputs(tmp_path, 5))
    assert rows["cut 16=8"]["limit"] == 7
    assert set(Model(tmp_path / "out" / data["file"]).signatures) == {"16", "7"}


def test_bundle_convolution_limit(tmp_path, convolution, pack, capsys):
    src = pack({"text_encoder": convolution[0]})
    dst = tmp_path / "short.litertlm"
    assert cli("bundle", src, dst, "--lengths", 8, "--inputs", *short_inputs(tmp_path, 5)) == 0
    assert "USE IT UP TO 7 REAL ENTRIES" in capsys.readouterr().out and dst.exists()


@pytest.mark.parametrize("valid, status", [(2, 0), (3, 1)])
def test_pool_counts_a_partial_output_entry(tmp_path, valid, status):
    _, x, _, add, files = small_graph(tmp_path, (1, 8, 1, 1))
    opts = S.Pool2DOptionsT(padding=S.Padding.SAME, strideH=2, strideW=1, filterHeight=4, filterWidth=1)
    src, dst = files(add(OP.AVERAGE_POOL_2D, [x], (1, 4, 1, 1), opts))
    # Only the second window has a different divisor in the short form.
    case = tmp_path / "pool.npz"
    np.savez(case, x=(np.arange(8) < valid).astype("f").reshape(1, 8, 1, 1), valid=valid)
    assert cli("cut", src, dst, "8=4", "--inputs", case) == status
    assert dst.exists() == (status == 0)


def test_nonproportional_output_counts_in_full(tmp_path):
    _, x, const, add, files = small_graph(tmp_path)
    # The output shrinks from 9 to 5. Its last entry changes from one to zero.
    src, dst = files(add(OP.PAD, [x, const("right", [[0, 1]])], (9,), S.PadOptionsT()))
    case = tmp_path / "pad.npz"
    np.savez(case, x=np.ones(8, "f"), valid=2)
    assert cli("cut", src, dst, "8=4", "--inputs", case) == 1
    assert not dst.exists() and dst.with_suffix(".failed.tflite").exists()


def test_named_form_cannot_mask_a_reshaped_secondary_axis(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, (8, 4, 2))
    reduced = add(OP.SUM, [x, const("axis", [0])], (4, 2), S.ReducerOptionsT())
    src, dst = files(add(OP.RESHAPE, [reduced], (8,), S.ReshapeOptionsT(newShape=[8])))
    spec, case = tmp_path / "forms.json", tmp_path / "sum.npz"
    spec.write_text('{"both": {"8": 4, "4": 2}}')
    data = np.zeros((8, 4, 2), "f")
    data[0, 0, 0] = data[7, 1, 1] = 1
    np.savez(case, x=data, valid=1)
    assert cli("cut", src, dst, "--forms", spec, "--inputs", case) == 1
    assert not dst.exists() and dst.with_suffix(".failed.tflite").exists()


def two_streams(tmp_path, *counts):
    """Attach an independent stream to the model that reads one entry ahead."""
    model = Model(lookahead(tmp_path)).model
    graph, sig = model.subgraphs[0], model.signatureDefs[0]
    aux = append_tensor(graph, "aux", TYPE.FLOAT32, (32,))
    out = append_tensor(graph, "other", TYPE.FLOAT32, (32,))
    graph.inputs = [*graph.inputs, aux]
    graph.outputs = [*graph.outputs, out]
    graph.operators.append(operation(model, OP.NEG, [aux], [out]))
    sig.inputs.append(S.TensorMapT(name=b"aux", tensorIndex=aux))
    sig.outputs.append(S.TensorMapT(name=b"other", tensorIndex=out))
    src = tmp_path / "streams.tflite"
    write_verified(src, model)
    cases = short_inputs(tmp_path, *counts)
    for case in cases:
        with np.load(case) as data:
            values = dict(data)
        np.savez(case, **values, aux=np.arange(32, dtype="f"))
    return src, cases


@pytest.mark.parametrize("named", [False, True])
def test_primary_limit_on_joint_cut(tmp_path, monkeypatch, capsys, named):
    src, cases = two_streams(tmp_path, 5, 3, 8)
    dst = tmp_path / "short"
    args = ["16=8", "32=2"]
    if named:
        spec = tmp_path / "forms.json"
        spec.write_text('{"voice": {"16": 8, "32": 2}, "longer": {"16": 12, "32": 2}}')
        args = ["--forms", spec]
    repeat = cut.repeated
    probes = []

    def observe(*args):
        made = repeat(*args)
        np.testing.assert_array_equal(made["aux"], np.arange(32))
        probes.append(args[-2:])
        return made

    monkeypatch.setattr(cut, "repeated", observe)
    assert cli("cut", src, dst, *args, "--axis", "x:0", "aux:0", "--inputs", *cases) == 0
    text = capsys.readouterr().out
    assert "FAIL" in text and "USE IT UP TO 7 REAL ENTRIES" in text and "repeated" not in text
    assert probes[0] == (5, 7)
    if named:
        assert "USE IT UP TO 11 REAL ENTRIES" in text
        assert list(Model(dst).signatures) == ["main", "voice", "longer"]


def test_named_forms_keep_shorter_at_same_limit(tmp_path, no_longer_run):
    src = lookahead(tmp_path)
    spec, dst = tmp_path / "forms.json", tmp_path / "joined"
    spec.write_text('{"long": {"16": 12}, "short": {"16": 8}}')
    assert cli("cut", src, dst, "--forms", spec, "--inputs", *short_inputs(tmp_path, 5)) == 0
    model = Model(dst)
    assert list(model.signatures) == ["main", "short"]
    sig = model.signatures["short"]
    assert shape(model.model.subgraphs[sig.graph].tensors[sig.inputs["x"]]) == (8,)


def test_numeric_forms_route_by_limit(tmp_path):
    src, spec, dst = tmp_path / "full", tmp_path / "forms.json", tmp_path / "joined"
    assert cli("join", src, f"16={lookahead(tmp_path)}") == 0
    spec.write_text('{"8": {"16": 8}}')
    assert cli("cut", src, dst, "--forms", spec, "--inputs", *short_inputs(tmp_path, 5)) == 0
    buckets = Buckets(dst)
    assert buckets.pick(7) == "7" and buckets.pick(8) == "16"


def test_auto_joint_backend_and_real_cases(tmp_path, monkeypatch, quick_forms):
    src, cases = two_streams(tmp_path, 3, 5, 8)
    turn = auto.isolated
    checked = []

    def device(function, *args):
        if function != auto.compare:
            assert all("repeated" not in name for form in args[1] for name, _, _ in form.cases)
            return turn(function, *args)
        result = turn(function, *args[:3], "cpu")
        if args[-1] == "gpu16":
            for form in args[2]:
                if form.joint:
                    for name, _, valid in form.cases:
                        checked.append(valid)
                        if valid > 6:
                            for output in result["outputs"]:
                                if output["case"] == name and output["signature"] == form.target:
                                    output["db"] = result["db"] = 0
        return result

    monkeypatch.setattr(auto, "isolated", device)
    data, rows = run(src, "--backend", "gpu16", "--inputs", *cases)
    assert 7 in checked and 6 in checked
    assert rows["cut 16=8 32=16"]["limit"] == 6
    assert "repeated" not in json.dumps(data)
    names = set(Model(tmp_path / "out" / data["file"]).signatures)
    assert {"main-joint-16to6-32to16", "main-16-7"} <= names
    assert "main-joint-16to8-32to16" not in names


@pytest.mark.parametrize("external", [False, True])
def test_bundle_names_checked_limit(tmp_path, pack, external, capsys):
    src = pack({"text_encoder": lookahead(tmp_path)}, external=external)
    dst = tmp_path / "short.litertlm"
    assert cli("bundle", src, dst, "--lengths", "8", "--inputs", *short_inputs(tmp_path, 5, 8)) == 0
    assert "USE IT UP TO 7 REAL ENTRIES" in capsys.readouterr().out
    path = tmp_path / "section.tflite"
    path.write_bytes(read_bundle(dst)[1][3, "tf_lite_text_encoder"][0])
    model = Model(path)
    assert list(model.signatures) == ["main", "main_7"]
    sig = model.signatures["main_7"]
    assert shape(model.model.subgraphs[sig.graph].tensors[sig.inputs["x"]]) == (8,)


def test_bundle_keeps_smallest_capacity(tmp_path, pack, no_longer_run):
    src = pack({"text_encoder": lookahead(tmp_path)})
    dst = tmp_path / "short.litertlm"
    assert cli("bundle", src, dst, "--lengths", "12,8", "--inputs", *short_inputs(tmp_path, 5)) == 0
    path = tmp_path / "section.tflite"
    path.write_bytes(read_bundle(dst)[1][3, "tf_lite_text_encoder"][0])
    model = Model(path)
    assert list(model.signatures) == ["main", "main_5"]
    sig = model.signatures["main_5"]
    assert shape(model.model.subgraphs[sig.graph].tensors[sig.inputs["x"]]) == (8,)


def count(case, **numbers):
    """Give a case further numbers of real entries."""
    with np.load(case) as data:
        values = dict(data)
    np.savez(case, **values, **{name: np.array(n) for name, n in numbers.items()})


def real_numbers(monkeypatch):
    """What `auto` takes for the number of real entries in each comparison, by the lengths of the form."""
    seen, turn = {}, auto.isolated

    def isolated(function, *args):
        if function == auto.compare:
            for form in args[2]:
                if form.new and not form.random:
                    seen.setdefault((form.old, form.new, bool(form.joint)), set()).update(n for name, _, n in form.cases if "repeated" not in name)
        return turn(function, *args)

    monkeypatch.setattr(auto, "isolated", isolated)
    return seen


def test_auto_takes_the_number_of_each_length(tmp_path, monkeypatch, quick_forms):
    src, cases = two_streams(tmp_path, 3, 5)
    for case, n in zip(cases, (10, 20)):
        count(case, valid_32=n)
    seen = real_numbers(monkeypatch)
    data, rows = run(src, "--inputs", *cases)
    assert seen[16, 8, False] == {3, 5}
    assert seen[32, 16, False] == {10}  # 20 real entries do not fit
    assert not any("valid_32" in note for note in data["notes"])
    assert rows["cut 32=16"]["limit"] >= 10


def test_auto_does_not_take_valid_for_another_length(tmp_path, monkeypatch, quick_forms):
    src, cases = two_streams(tmp_path, 3, 5)
    seen = real_numbers(monkeypatch)
    data, rows = run(src, "--inputs", *cases)
    assert seen[16, 8, False] == {3, 5}
    assert seen[32, 16, False] == {None}
    assert any("Add valid_32" in note for note in data["notes"])
    # The printed command must not read the number of the other length either.
    assert not any(case.name in rows["cut 32=16"]["command"] for case in cases)
    assert all(case.name in rows["cut 16=8"]["command"] for case in cases)


def test_cut_takes_the_number_of_its_length(tmp_path, capsys):
    src, (case,) = two_streams(tmp_path, 5)
    count(case, valid_32=20)
    assert cli("cut", src, tmp_path / "short", "32=16", "--inputs", case) != 0
    assert "20 real entries" in capsys.readouterr().err
    assert cli("cut", src, tmp_path / "short", "16=8", "--inputs", case) == 0


def test_auto_shortens_an_input_without_a_mask_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(auto, "SPEED", ())
    monkeypatch.setattr(auto.Run, "offer_cpu16", lambda *args: None)
    monkeypatch.setattr(auto.Run, "time", lambda self, row, *a, **kw: row.update(before=10, after=5))
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    b, values = Builder(), {}
    for label, n, real in (("voice", 16, 5), ("text", 32, 12)):
        x, mask = b.tensor(label, (1, n)), b.tensor(label + "_mask", (1, n), TYPE.BOOL)
        y = b.tensor("out_" + label, (1, n))
        b.graph.inputs.extend([x, mask])
        b.graph.outputs.append(y)
        if label == "text":  # one more number for each entry, which no mask names
            pace = b.tensor("pace", (1, n))
            b.graph.inputs.append(pace)
            b.op(OP.ADD, [x, pace], y)
            values["pace"] = np.ones((1, n), "f")
        else:
            b.op(OP.NEG, [x], y)
        values[label] = np.ones((1, n), "f")
        values[label + "_mask"] = np.arange(n)[None] < real
    case = tmp_path / "case.npz"
    np.savez(case, **values, valid=5, valid_32=12)
    data, rows = run(b.save(tmp_path / "src"), "--inputs", case)
    assert rows["cut 16=8 32=16"]["result"] == "faster"
    assert "--axis=pace:1" in rows["cut 16=8 32=16"]["command"]
    assert [row["step"] for row in data["steps"]].count("cut 16=8 32=16") == 1

"""look prints cut commands, and every one of them has to run."""

import os
from pathlib import Path
import shlex

import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite import cli, cut as cutting, kvstep, stream
from faster_tflite.cli import main
from faster_tflite.cut import Cutter
from faster_tflite.model import Model, shape, write_verified
from faster_tflite.transforms import join

from test_cut import attention, small_graph
from test_kvstep import toy
from test_stream import Graph
from test_tool import Builder, fc

B = S.BuiltinOperator


@pytest.fixture
def commands(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def run(source, *, unchecked=False):
        before = set(tmp_path.iterdir())
        assert main(["look", str(source)]) == 0
        output = capsys.readouterr().out
        assert set(tmp_path.iterdir()) == before
        assert "try cut, then join" not in output
        lines = [line for line in output.splitlines() if "cut can shorten" in line]
        assert ("cut compares the answers" in output) == bool(lines)
        for line in lines:
            command = shlex.split(line[line.index("uv run faster.py"):])
            assert command[:4] == ["uv", "run", "faster.py", "cut"]
            assert main(command[3:]) == int(unchecked)
            target = Path(command[5])
            if unchecked:
                target = target.with_suffix(".unchecked.tflite")
            assert Model(target).signatures.keys() == Model(source).signatures.keys()
        return lines

    return run


def test_sequence_and_trained_width(tmp_path, commands, capsys):
    src = attention(tmp_path / "a user's model.tflite")
    line, = commands(src)
    assert "16 (x:1, mask:3)" in line
    assert line.endswith("16=8")
    assert main(["cut", str(src), "width.tflite", "8=4"]) == 2
    message = capsys.readouterr().err
    assert "width" in message and "look" in message and "no shorter form" not in message


def test_two_signatures_and_square_mask(tmp_path, commands):
    model = Model(attention(tmp_path / "original.tflite"))
    model.model.subgraphs[0].tensors[model.signatures["main"].inputs["mask"]].shape = [1, 1, 16, 16]
    square = tmp_path / "square.tflite"
    write_verified(square, model.model)
    other = fc(tmp_path / "other.tflite", length=20)
    src = tmp_path / "both.tflite"
    join(src, [f"encode={other}", f"decode={square}"])
    first, second = commands(src)
    assert first.endswith("20=10 --signature encode")
    assert second.endswith("16=8 --signature decode --axis x:1 mask:2 mask:3")


def test_look_checks_subgraph_references_once(tmp_path, monkeypatch):
    a = fc(tmp_path / "a.tflite", length=16)
    b = fc(tmp_path / "b.tflite", length=20)
    src = tmp_path / "both.tflite"
    join(src, [f"a={a}", f"b={b}"])
    references = cutting.subgraph_references
    visits = []

    def count(op):
        visits.append(op)
        return references(op)

    monkeypatch.setattr(cutting, "subgraph_references", count)
    assert len(list(cutting.suggestions(Model(src)))) == 2
    assert len(visits) == 2


@pytest.mark.parametrize("suffix", [".tflite", ".unchecked.tflite"])
def test_dangling_output_symlink(tmp_path, commands, suffix):
    (tmp_path / f"short{suffix}").symlink_to(tmp_path / "missing")
    _, x, _, add, files = small_graph(tmp_path, (16,))
    src, _ = files(add(B.NEG, [x], (16,)))
    line, = commands(src)
    assert line.endswith("short-2.tflite 16=8")


def test_reflect_padding_must_fit_the_shortened_axis(tmp_path, commands, capsys):
    _, x, const, add, files = small_graph(tmp_path)
    src, dst = files(add(B.MIRROR_PAD, [x, const("pads", [[5, 0]])], (13,),
                         S.MirrorPadOptionsT(mode=S.MirrorPadMode.REFLECT)))
    assert not commands(src)
    assert main(["cut", str(src), str(dst), "8=4"]) == 2
    assert "needs a longer input for its mirror padding" in capsys.readouterr().err
    assert main(["cut", str(src), str(dst), "8=6"]) == 0


@pytest.mark.parametrize("index", [1, 7])
def test_constant_gather_nd_indices_must_fit_the_shortened_axis(tmp_path, commands, capsys, index):
    _, x, const, add, files = small_graph(tmp_path)
    src, dst = files(add(B.GATHER_ND, [x, const("index", [[index]])], (1,), S.GatherNdOptionsT()))
    lines = commands(src)
    if index == 7:
        assert not lines
        assert main(["cut", str(src), str(dst), "8=4"]) == 2
        assert "picks entries beyond the new length" in capsys.readouterr().err
    else:
        assert len(lines) == 1
        assert lines[0].endswith("8=4")


def test_width_equal_to_the_length(tmp_path, commands, monkeypatch):
    monkeypatch.setattr("test_cut.WIDTH", 8)
    line, = commands(attention(tmp_path / "short.tflite"))
    assert "short-2.tflite 16=8 --axis x:1 mask:3" in line


def test_failed_trial_leaves_the_next_size_and_weights_alone(tmp_path, commands, monkeypatch):
    _, x, const, add, files = small_graph(tmp_path, (8, 16))
    table = const("table", [[1] * 16] * 8, S.TensorType.FLOAT32)
    src, _ = files(add(B.ADD, [x, table], (8, 16), S.AddOptionsT()))
    source, run = Model(src), Cutter.run
    monkeypatch.setattr(cli, "Model", lambda path: source)

    def trial(self, inputs):
        run(self, inputs)
        if inputs[x] == (4, 16):
            raise IndexError("unsupported layout")
        if self.preview:
            assert self.model.buffers[1].data is source.model.buffers[1].data

    monkeypatch.setattr(Cutter, "run", trial)
    line, = commands(src)
    assert line.endswith("16=8")
    assert shape(source.model.subgraphs[0].tensors[x]) == (8, 16)
    assert len(source.model.buffers) == 2


@pytest.mark.parametrize("old,group,new", [(20, 4, 8), (30, 6, 12)])
def test_whole_groups(tmp_path, commands, old, group, new):
    _, x, const, add, files = small_graph(tmp_path, (old,))
    dims = [old // group, group]
    src, dst = files(add(B.RESHAPE, [x, const("dims", dims)], dims, S.ReshapeOptionsT(newShape=dims)))
    line, = commands(src)
    assert line.endswith(f"{old}={new}")
    assert shape(Model(dst).model.subgraphs[0].tensors[2]) == (new // group, group)


def test_mean_needs_a_comparison(tmp_path, commands):
    _, x, const, add, files = small_graph(tmp_path)
    src, _ = files(add(B.MEAN, [x, const("axis", [0])], (), S.ReducerOptionsT()))
    line, = commands(src, unchecked=True)
    assert line.endswith("8=4")


@pytest.mark.parametrize("dims", [(1, 16, 16), (1, 16, 16, 32), (1, 12, 16, 3), (1, 4, 12, 16), (1, 7)])
def test_no_image_or_small_size(tmp_path, commands, dims):
    _, x, _, add, files = small_graph(tmp_path, dims)
    src, _ = files(add(B.NEG, [x], dims))
    assert not commands(src)


def test_the_command_names_the_tool_as_it_was_called(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["tools/faster_tflite/faster.py", "look"])
    assert main(["look", str(attention(tmp_path / "full.tflite"))]) == 0
    assert "uv run tools/faster_tflite/faster.py cut" in capsys.readouterr().out


def test_no_dynamic_signature(tmp_path, commands):
    f, x, _, add, files = small_graph(tmp_path, (1, 16))
    f.graph.tensors[x].shapeSignature = [1, -1]
    src, _ = files(add(B.NEG, [x], (1, 16)))
    assert not commands(src)


def test_operator_listing(tmp_path, capsys):
    source = fc(tmp_path / "model")
    assert main(["look", str(source), "--operators"]) == 0
    assert "FULLY_CONNECTED (" in capsys.readouterr().out


def test_look_warns_of_an_output_that_is_an_input(tmp_path, capsys):
    for passed in (False, True):
        fixture = Builder()
        x, y = fixture.tensor("x", (1, 8)), fixture.tensor("y", (1, 8))
        fixture.op(B.ABS, [x], y)
        fixture.graph.inputs, fixture.graph.outputs = [x], [y, x] if passed else [y]
        assert main(["look", str(fixture.save(tmp_path / f"{passed}.tflite"))]) == 0
        assert ("output(s) x are inputs of the model" in capsys.readouterr().out) == passed


def _abort(path):
    os._exit(6)


def test_a_dead_gpu_process_does_not_end_look(tmp_path, monkeypatch, capsys):
    src = tmp_path / "step.tflite"
    write_verified(src, toy())
    monkeypatch.setattr(cli, "gpu_available", lambda: True)
    monkeypatch.setattr(cli, "gpu_placement", _abort)
    assert main(["look", str(src)]) == 0
    out = capsys.readouterr().out
    assert "kvstep can rewrite" in out and "exited with code 6" in out


@pytest.fixture
def step_hints(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "gpu_available", lambda: False)

    def run(src):
        before = set(tmp_path.iterdir())
        assert main(["look", str(src)]) == 0
        assert set(tmp_path.iterdir()) == before
        hints = []
        for line in capsys.readouterr().out.splitlines():
            if line.startswith(("kvstep ", "stream ")):
                label, command = line.split(": uv run faster.py ")
                hints.append((label, shlex.split(command)))
        return hints

    return run


@pytest.mark.parametrize("mode,named", [("append", True), ("blend", False), ("update", True)])
def test_cache_command(step_hints, mode, named):
    src = Path("a user's step.tflite")
    write_verified(src, toy(mode, layers=2, named=named))
    Path("rows.tflite").symlink_to("missing")
    (label, command), = step_hints(src)
    key = "step" if named else "default"
    assert f"{key} (2 layers)" in label
    assert command == ["kvstep", str(src), "rows-2.tflite"] + (["--rows"] if mode == "update" else [])
    assert main(command) == 0
    assert len(kvstep.layout(command[2])["signatures"][key]) == 2
    assert not step_hints(command[2])


def test_mixed_cache_and_stream_signatures(step_hints):
    write_verified(Path("first"), toy("append"))
    write_verified(Path("second"), toy(layers=2))
    write_verified(Path("wave"), Graph().resize(96).m)
    src = Path("-both.tflite")
    join(src, ["token=first", "update=second", "-say=wave", "other voice=wave"])
    Path("pieces.tflite").touch()
    cache, first, second = step_hints("./-both.tflite")
    assert "token (1 layer)" in cache[0] and "update (2 layers)" in cache[0]
    assert cache[1] == ["kvstep", "./-both.tflite", "rows.tflite", "--rows"]
    assert first[1][-1] == "--signature=-say"
    assert second[1][-2:] == ["--signature", "other voice"]
    for i, (label, command) in enumerate((first, second), 2):
        assert "12 frames, 8 output samples per frame" in label
        assert command[:3] == ["stream", "./-both.tflite", f"pieces-{i}.tflite"]
        assert 0 < int(command[command.index("--chunk")+1]) < 12
        assert main([*command, "--dry-run"]) == 0


def test_preview_preserves_the_loaded_model(step_hints, monkeypatch):
    write_verified(Path("token"), toy(layers=2))
    write_verified(Path("wave"), Graph().resize(96).m)
    src = Path("both")
    join(src, ["token=token", "voice=wave"])
    source = Model(src)
    before = stream.pack(source.model)
    monkeypatch.setattr(cli, "Model", lambda path: source)
    monkeypatch.setattr(stream, "Interpreter", lambda *a, **kw: pytest.fail("ran the model"))
    assert len(step_hints(src)) == 2
    assert stream.pack(source.model) == before


def test_stream_chunk_and_lookahead(step_hints):
    graph = Graph((1, 36, 1, 1)).conv(k=1, stride=3).up(same=True, k=26, stride=24)
    src = Path("wave")
    write_verified(src, graph.m)
    (label, command), = step_hints(src)
    assert "default" in label and "36 frames, 8 output samples per frame" in label
    assert "--lookahead" in command
    assert main([*command, "--dry-run"]) == 0


def test_stream_needs_waveform_and_growth(step_hints):
    features = Graph((1, 12, 1, 16))
    features.op(B.RESIZE_NEAREST_NEIGHBOR, [features.x, features.c([96, 1])],
                [1, 96, 1, 16], S.ResizeNearestNeighborOptionsT())
    graphs = [Graph().resize(84), Graph().pad(0, 100), Graph().resize(96).crop(95),
              features]
    for i, graph in enumerate(graphs):
        graph.plan().build()
        src = Path(f"other-{i}")
        write_verified(src, graph.m)
        assert not step_hints(src)


def test_waveform_shape_alone_does_not_make_a_plan(step_hints):
    src = Path("reflected")
    graph = Graph()
    graph.op(B.MIRROR_PAD, [graph.x, graph.c([[0, 0], [1, 0], [0, 0], [0, 0]])],
             [1, 13, 1, 1], S.MirrorPadOptionsT(mode=S.MirrorPadMode.REFLECT))
    write_verified(src, graph.resize(104).m)
    assert not step_hints(src)


def test_planner_errors_do_not_stop_look(step_hints, monkeypatch):
    write_verified(Path("token"), toy())
    write_verified(Path("wave"), Graph().resize(96).m)
    src = Path("mixed")
    join(src, ["token=token", "bad=wave", "good=wave"])

    def fail(*args, **kwargs):
        raise RuntimeError("unsupported")

    build = stream.Plan.build

    def trial(plan):
        if plan.sig.key == "bad":
            fail()
        return build(plan)

    monkeypatch.setattr(kvstep, "rewrite", fail)
    monkeypatch.setattr(stream.Plan, "build", trial)
    (label, command), = step_hints(src)
    assert "good" in label and command[-2:] == ["--signature", "good"]


@pytest.mark.parametrize(("pads", "near", "advice"), [(0, 8, "4 or 8 would fit"), (2, 6, "6 or 10 would fit")])
def test_a_length_that_leaves_entries_over_names_the_nearest_ones(tmp_path, commands, capsys, pads, near, advice):
    whole = 16 - pads
    _, x, const, add, files = small_graph(tmp_path, (whole,))
    padded = add(B.PAD, [x, const("pads", [[0, pads]])], (16,), S.PadOptionsT())
    src, dst = files(add(B.RESHAPE, [padded, const("shape", [4, 4])], (4, 4), S.ReshapeOptionsT(newShape=[4, 4])))
    line, = commands(src)
    assert line.endswith(f"{whole}={near}")
    dst = tmp_path / "other.tflite"
    assert main(["cut", str(src), str(dst), f"{whole}=7"]) == 2 and not dst.exists()
    assert capsys.readouterr().err.rstrip().rstrip(".").endswith(f"(({16},) to (4, 4)). {advice}")
    assert main(["cut", str(src), str(dst), f"{whole}={near}"]) == 0


def test_a_refusal_for_two_equal_axes_shows_the_ones_that_fit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("test_cut.WIDTH", 8)
    src, dst = attention(tmp_path / "square.tflite"), tmp_path / "short.tflite"
    assert main(["cut", str(src), str(dst), "16=8"]) == 2 and not dst.exists()
    said = capsys.readouterr().err
    assert "more than one axis has 16 entries. For example: --axis " in said
    axes = said.split("--axis ")[-1].strip().rstrip(".").split()
    assert main(["cut", str(src), str(dst), "16=8", "--axis", *axes]) == 0

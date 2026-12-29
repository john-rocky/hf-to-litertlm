"""Regression cases for exported sequence models and their packaged forms."""

import hashlib

import numpy as np
import pytest

from faster_tflite import Buckets
from faster_tflite.model import Model, OP, TYPE, append_buffer, append_tensor, operation, schema as S, shape, write_verified
from test_auto import lookahead
from test_auto_checks import short_inputs
from test_bundle import graph, pack, read_bundle
from test_cut import answer, small_graph
from test_tool import Builder, cli, fc


@pytest.mark.parametrize("dense", [True, False], ids=["fully_connected", "gather"])
def test_first_token_keeps_every_batch(tmp_path, dense):
    _, x, const, add, files = small_graph(tmp_path, (2, 8, 3) if dense else (2, 8),
                                         TYPE.FLOAT32 if dense else TYPE.INT32)
    if dense:
        weights = const("kernel", np.eye(3), TYPE.FLOAT32)
        flat = add(OP.FULLY_CONNECTED, [x, weights, -1], (16, 3), S.FullyConnectedOptionsT(keepNumDims=False))
        data = np.arange(48, dtype="f").reshape(2, 8, 3)
    else:
        ids = add(OP.RESHAPE, [x, const("flat", [-1])], (16,), S.ReshapeOptionsT(), TYPE.INT32)
        table = const("embedding", np.arange(48).reshape(16, 3), TYPE.FLOAT32)
        flat = add(OP.GATHER, [table, ids], (16, 3), S.GatherOptionsT(axis=0))
        data = np.arange(16, dtype=np.int32).reshape(2, 8)
    seq = add(OP.RESHAPE, [flat, const("restore", [2, 8, 3])], (2, 8, 3), S.ReshapeOptionsT())
    first = add(OP.STRIDED_SLICE, [seq, const("begin", [0] * 3), const("end", [0] * 3), const("step", [1] * 3)],
                (2, 3), S.StridedSliceOptionsT(beginMask=5, endMask=5, shrinkAxisMask=2))
    src, dst = files(first)
    case = tmp_path / "input.npz"
    np.savez(case, x=data)
    assert cli("cut", src, dst, "8=4", "--inputs", case) == 0
    np.testing.assert_array_equal(answer(dst, data[:, :4])[0], answer(src, data)[0])


def test_join_refuses_mixed_cpu16(tmp_path, capsys):
    src, marked, dst = fc(tmp_path / "plain"), tmp_path / "marked", tmp_path / "joined"
    assert cli("cpu16", src, marked) == 0
    assert cli("join", dst, f"encoder={marked}", f"projection={src}") == 2
    assert "cpu16" in capsys.readouterr().err and not dst.exists()


def counter(path, shared):
    f = Builder()
    init = S.SubGraphT(name=b"init", inputs=[], outputs=[], tensors=[], operators=[])
    f.model.subgraphs.append(init)
    f.graph.operators.append(operation(f.model, OP.CALL_ONCE, [], [], S.CallOnceOptionsT(initSubgraphIndex=1)))
    for graph in (f.graph, init):
        handle = append_tensor(graph, "state", TYPE.RESOURCE, ())
        graph.operators.append(operation(f.model, OP.VAR_HANDLE, [], [handle],
                                         S.VarHandleOptionsT(container=b"", sharedName=shared)))
    initial = append_tensor(init, "zero", TYPE.FLOAT32, (1,), append_buffer(f.model, np.zeros(1, "f")))
    init.operators.append(operation(f.model, OP.ASSIGN_VARIABLE, [handle, initial], [], S.AssignVariableOptionsT()))
    x, previous, total = (f.tensor(label, (1,)) for label in ("x", "previous", "total"))
    f.graph.inputs, f.graph.outputs = [x], [total]
    f.op(OP.READ_VARIABLE, [0], previous, S.ReadVariableOptionsT())
    f.op(OP.ADD, [previous, x], total, S.AddOptionsT())
    f.graph.operators.append(operation(f.model, OP.ASSIGN_VARIABLE, [0, total], [], S.AssignVariableOptionsT()))
    return f.save(path)


def test_join_refuses_shared_counter(tmp_path, capsys):
    a, b = (counter(tmp_path / k, b"counter") for k in ("a", "b"))
    dst = tmp_path / "joined"
    assert cli("join", dst, f"a={a}", f"b={b}") == 2
    assert "counter" in capsys.readouterr().err and not dst.exists()
    assert cli("join", dst, f"a={a}", f"b={counter(b, b'other')}") == 0


def test_numeric_cut_routes_by_limit(tmp_path):
    src, dst = tmp_path / "numeric", tmp_path / "short"
    assert cli("join", src, f"16={lookahead(tmp_path)}") == 0
    assert cli("cut", src, dst, "16=8", "--inputs", *short_inputs(tmp_path, 5)) == 0
    assert Buckets(dst).pick(7) == "7"
    assert cli("pick", dst, 8) == 2


def test_numeric_limit_already_taken(tmp_path):
    src, dst, spec = tmp_path / "numeric", tmp_path / "short", tmp_path / "forms.json"
    assert cli("join", src, f"7={fc(tmp_path / 'seven', 7)}", f"16={lookahead(tmp_path)}") == 0
    spec.write_text('{"8": ["16", {"16": 8}]}')
    assert cli("cut", src, dst, "--forms", spec, "--inputs", *short_inputs(tmp_path, 5)) == 0
    buckets = Buckets(dst)
    assert len(buckets.signatures) == 3 and buckets.pick(7) == "7" and buckets.pick(8) == "16"


@pytest.mark.parametrize("command", ["joint", "forms", "bundle"])
def test_cache_update_warning(tmp_path, capsys, command, pack):
    f, x, _, add, files = small_graph(tmp_path)
    patch, start = f.tensor("patch", (4,)), f.tensor("start", (1,), TYPE.INT32)
    f.graph.inputs += [patch, start]
    src, dst = files(add(OP.DYNAMIC_UPDATE_SLICE, [x, patch, start], (8,), S.DynamicUpdateSliceOptionsT()))
    case = tmp_path / "cache.npz"
    np.savez(case, x=np.arange(8, dtype="f"), patch=np.arange(4, dtype="f"), start=np.array([0], np.int32))
    if command == "bundle":
        args = ["bundle", pack({"text_encoder": src}), dst, "--lengths", 4, "--axis", "x:0"]
    elif command == "forms":
        spec = tmp_path / "forms.json"
        spec.write_text('{"short": {"8": 4}}')
        args = ["cut", src, dst, "--forms", spec]
    else:
        args = ["cut", src, dst, "8=4", "4=2"]
    assert cli(*args, "--inputs", case) == 0
    assert "needs start coordinates" in capsys.readouterr().out


def test_externalized_bundle_versions_and_checksums(tmp_path, pack):
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType as Section
    from litert_lm_builder.runtime.proto.embedding_metadata_pb2 import EmbeddingMetadata

    src = pack({"text_encoder": graph(tmp_path / "encoder")})
    dst = tmp_path / "short.litertlm"
    assert cli("bundle", src, dst, "--lengths", 4, "--axis", "x:1") == 0
    _, sections = read_bundle(dst)
    assert (Section.TFLiteWeights, "tf_lite_text_encoder") in sections
    metadata, = [payload for (kind, _), (payload, _) in sections.items() if kind == Section.EmbeddingMetadataProto]
    assert EmbeddingMetadata.FromString(metadata).min_runtime_version == "0.19.0"
    assert b"\xb8\x3e\x03" in metadata
    for payload, entries in sections.values():
        assert [e["value"] for e in entries if e["key"] == "sha256"] == [hashlib.sha256(payload).hexdigest()]


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("counts", [(7, 3), (7,)])
def test_forms_use_only_fitting_cases(tmp_path, pack, capsys, bundle, counts):
    src, dst = graph(tmp_path / "encoder", length=16), tmp_path / "short"
    cases = []
    for count in counts:
        cases.append(tmp_path / f"case{count}.npz")
        np.savez(cases[-1], x=np.ones((1, 16, 32), "f"), valid=count)
    if bundle:
        args = ["bundle", pack({"text_encoder": src}), dst, "--lengths", "4,8", "--axis", "x:1"]
    else:
        spec = tmp_path / "forms.json"
        spec.write_text('{"four": {"16": 4}, "eight": {"16": 8}}')
        args = ["cut", src, dst, "--forms", spec]
    assert cli(*args, "--inputs", *cases) == 0
    if not bundle:
        text = capsys.readouterr().out
        assert ("Checking on random inputs" in text) == (3 not in counts)
        assert text.count("case7.npz") == 1
        assert text.count("case3.npz") == (2 if 3 in counts else 0)
        assert list(Model(dst).signatures) == ["main", "four", "eight"]


@pytest.mark.parametrize("command", ["cut", "forms", "bundle"])
def test_verify_uses_captured_last_token(tmp_path, pack, command):
    f, x, const, add, files = small_graph(tmp_path, (1, 8, 3))
    length = f.tensor("length", (), TYPE.INT32)
    f.graph.inputs.append(length)
    index = add(OP.SUB, [length, const("one", 1)], (), S.SubOptionsT(), TYPE.INT32)
    src, dst = files(add(OP.GATHER, [x, index], (1, 3), S.GatherOptionsT(axis=1)))
    case = tmp_path / "last.npz"
    np.savez(case, x=np.arange(24, dtype="f").reshape(1, 8, 3), length=np.int32(3), valid=3)
    if command == "bundle":
        args = ["bundle", pack({"text_encoder": src}), dst, "--lengths", "4", "--axis", "x:1"]
    elif command == "forms":
        spec = tmp_path / "forms.json"
        spec.write_text('{"short": {"8": 4}}')
        args = ["cut", src, dst, "--forms", spec]
    else:
        args = ["cut", src, dst, "8=4"]
    assert cli(*args, "--inputs", case) == 0
    assert dst.exists()


def test_dynamic_batch_survives_cut(tmp_path):
    from ai_edge_litert.interpreter import Interpreter

    f, x, _, add, files = small_graph(tmp_path, (1, 8, 2))
    y = add(OP.TANH, [x], (1, 8, 2))
    for i in (x, y):
        f.graph.tensors[i].shapeSignature = [-1, 8, 2]
    src, dst = files(y)
    assert cli("cut", src, dst, "8=4") == 0
    runner = Interpreter(model_path=str(dst))
    for detail in runner.get_input_details() + runner.get_output_details():
        np.testing.assert_array_equal(detail["shape_signature"], [-1, 4, 2])
    runner.resize_tensor_input(x, [3, 4, 2], strict=True)
    runner.allocate_tensors()


def test_join_keeps_highest_min_runtime(tmp_path, capsys):
    specs = []
    for label, version in (("a", b"2.9.0"), ("b", b"2.10.0"), ("c", b"1.14.0")):
        model = Model(fc(tmp_path / "dense")).model
        index = append_buffer(model, np.frombuffer(version.ljust(16, b"\0"), np.uint8))
        model.metadata = [S.MetadataT(name=b"min_runtime_version", buffer=index)]
        write_verified(tmp_path / label, model, inline_buffers={index})
        specs.append(f"{label}={tmp_path / label}")
    dst = tmp_path / "joined"
    assert cli("join", dst, *specs) == 0
    model = Model(dst).model
    assert bytes(model.buffers[model.metadata[0].buffer].data).rstrip(b"\0") == b"2.10.0"
    assert "conflicting metadata" not in capsys.readouterr().out


def test_generated_attention_mask(tmp_path):
    f, x, const, add, files = small_graph(tmp_path, (1, 2, 8, 8))
    length = f.tensor("length", (), TYPE.INT32)
    f.graph.inputs.append(length)
    valid = add(OP.LESS, [const("positions", np.arange(8)), length], (8,), S.LessOptionsT(), TYPE.BOOL)
    dims = (1, 2, 8, 8)
    mask = add(OP.BROADCAST_TO, [valid, const("dims", dims)], dims, S.BroadcastToOptionsT(), TYPE.BOOL)
    f.model.operatorCodes[-1].version = 2
    src, dst = files(add(OP.SELECT_V2, [mask, x, const("pad", 0, TYPE.FLOAT32)], dims, S.SelectV2OptionsT()))
    case = tmp_path / "attention.npz"
    np.savez(case, x=np.ones(dims, "f"), length=np.int32(3))
    assert cli("cut", src, dst, "8=4", "--axis", "x:2", "x:3", "--inputs", case) == 0


def test_decimate_speech_prefix(tmp_path):
    _, x, const, add, files = small_graph(tmp_path, (1, 8, 3))
    src, dst = files(add(OP.STRIDED_SLICE, [x, const("begin", [0] * 3), const("end", [0] * 3), const("step", [1, 2, 1])],
                         (1, 4, 3), S.StridedSliceOptionsT(beginMask=7, endMask=7)))
    assert cli("cut", src, dst, "8=5") == 0
    data = np.arange(15, dtype="f").reshape(1, 5, 3)
    np.testing.assert_array_equal(answer(dst, data)[0], data[:, ::2])


def test_inferred_feature_split(tmp_path):
    f, x, const, _, files = small_graph(tmp_path, (8, 6))
    outputs = [f.tensor("left", (8, 2)), f.tensor("right", (8, 4))]
    f.graph.operators.append(operation(f.model, OP.SPLIT_V, [x, const("sizes", [2, -1]), const("axis", -1)],
                                       outputs, S.SplitVOptionsT(numSplits=2)))
    src, dst = files(*outputs)
    assert cli("cut", src, dst, "8=4") == 0
    data = np.arange(24, dtype="f").reshape(4, 6)
    np.testing.assert_array_equal(answer(dst, data)[1], data[:, 2:])


def test_implicit_squeeze_keeps_one_frame(tmp_path):
    _, x, _, add, files = small_graph(tmp_path, (1, 8, 2))
    src, dst = files(add(OP.SQUEEZE, [x], (8, 2), S.SqueezeOptionsT()))
    assert cli("cut", src, dst, "8=1") == 0
    data = np.ones((1, 1, 2), "f")
    np.testing.assert_array_equal(answer(dst, data)[0], data[0])


def test_flattened_dense_output_is_not_a_prefix(tmp_path, capsys):
    _, x, const, add, files = small_graph(tmp_path, (2, 8, 3))
    weights = const("kernel", np.eye(3), TYPE.FLOAT32)
    src, dst = files(add(OP.FULLY_CONNECTED, [x, weights, -1], (16, 3), S.FullyConnectedOptionsT()))
    case = tmp_path / "zeros.npz"
    np.savez(case, x=np.zeros((2, 8, 3), "f"))
    assert cli("cut", src, dst, "8=4", "--inputs", case) == 2
    assert "separated groups" in capsys.readouterr().err and not dst.exists()


def test_a_split_keeps_the_batch_of_a_flattened_axis(tmp_path):
    f, x, const, add, files = small_graph(tmp_path, (2, 8, 3))
    left, right = f.tensor("left", (16, 1)), f.tensor("right", (16, 2))
    flat = add(OP.FULLY_CONNECTED, [x, const("w", np.eye(3), TYPE.FLOAT32), -1], (16, 3), S.FullyConnectedOptionsT())
    f.graph.operators.append(operation(f.model, OP.SPLIT_V, [flat, const("sizes", [1, -1]), const("axis", 1)], [left, right],
                                       S.SplitVOptionsT(numSplits=2)))
    pairs = add(OP.RESHAPE, [right, const("shape", [2, 8, 2])], (2, 8, 2), S.ReshapeOptionsT())
    src, dst = files(add(OP.GATHER, [pairs, const("first", 0)], (2, 2), S.GatherOptionsT(axis=1)))
    assert cli("cut", src, dst, "8=4") == 0
    model = Model(dst)
    assert shape(model.model.subgraphs[0].tensors[model.signatures["main"].outputs["t%d" % (len(f.graph.tensors) - 1)]]) == (2, 2)


def test_every_entry_of_a_dynamic_batch_is_compared(tmp_path):
    f, x, const, add, files = small_graph(tmp_path, (1, 8))
    y = add(OP.MEAN, [x, const("axis", [1])], (1,), S.ReducerOptionsT())
    f.graph.tensors[x].shapeSignature, f.graph.tensors[y].shapeSignature = [-1, 8], [-1]
    src, dst = files(y)
    np.savez(tmp_path / "two.npz", x=np.array([[0] * 8, [1] * 4 + [0] * 4], "f"), valid=4)
    assert cli("cut", src, dst, "8=4", "--inputs", tmp_path / "two.npz") == 1
    assert dst.with_suffix(".failed.tflite").exists()


def test_names_of_forms_keep_what_is_known(tmp_path, capsys):
    source = lookahead(tmp_path)
    assert cli("cut", source, tmp_path / "eight", "16=8") == 0
    assert cli("join", tmp_path / "limited", f"7={tmp_path / 'eight'}") == 0
    assert cli("cut", tmp_path / "limited", tmp_path / "more", "8=6,4") == 0
    assert set(Model(tmp_path / "more").signatures) == {"7", "5", "3"}
    (tmp_path / "forms.json").write_text('{"3": {"16": 8}}')
    assert cli("cut", source, tmp_path / "named", "--forms", tmp_path / "forms.json") == 0
    assert "3" in Model(tmp_path / "named").signatures


def test_forms_do_not_share_a_state(tmp_path, capsys):
    source = Model(counter(tmp_path / "counter", b"counter"))
    graph = source.model.subgraphs[0]
    data = append_tensor(graph, "data", TYPE.FLOAT32, (8,))
    axis = append_tensor(graph, "axis", TYPE.INT32, (1,), append_buffer(source.model, np.array([0], "i")))
    graph.operators.insert(2, operation(source.model, OP.SUM, [data, axis], graph.inputs, S.ReducerOptionsT(keepDims=True)))
    graph.inputs = [data]
    source.model.signatureDefs[0].inputs[0].tensorIndex = data
    write_verified(tmp_path / "sum", source.model)
    assert cli("cut", tmp_path / "sum", tmp_path / "forms", "8=4,2") == 2
    assert "state" in capsys.readouterr().err


def test_cut_names_the_outputs_that_stay_long(tmp_path, capsys):
    f, x, const, add, files = small_graph(tmp_path, (8,))
    count = f.tensor("n_valid", (1,), TYPE.INT32)
    f.graph.inputs.append(count)
    mask = add(OP.LESS, [const("steps", np.arange(8)), count], (8,), dtype=TYPE.BOOL, label="mel_mask")
    src, dst = files(add(OP.ABS, [x], (8,), label="features"), mask)
    cli("cut", src, dst, "8=4")
    assert "These outputs keep their full shape: mel_mask [8]" in capsys.readouterr().out

import io
import sys

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.cli import main
from faster_tflite.model import Model, shape
from faster_tflite.transforms import join
from test_tool import Builder


@pytest.fixture
def pack(tmp_path):
    builder = pytest.importorskip("litert_lm_builder")

    def make(models, *, external=False):
        metadata = tmp_path / "metadata.pb"
        metadata.write_bytes(b"\xb8\x3e\x03")  # A protobuf field unknown to the builder.
        tokenizer = tmp_path / "tokenizer"
        tokenizer.write_bytes(b"\xfftest tokenizer\0")
        extra = tmp_path / "extra"
        extra.write_bytes(b"opaque data\0")
        bundle = builder.LitertLmFileBuilder()
        bundle.add_system_metadata(builder.Metadata("author", "test", builder.DType.STRING))
        bundle.add_embedding_metadata(str(metadata))
        bundle.add_sentencepiece_tokenizer(str(tokenizer))
        bundle.add_generic_binary_data(str(extra))
        for model_type, path in models.items():
            bundle.add_tflite_model(str(path), model_type)
        source = tmp_path / "full.litertlm"
        with source.open("w+b") as stream:
            bundle.build(stream, weights_in_model_graph=not external, dedupe_shared_weights=False,
                         externalization_work_dir=str(tmp_path / "pack"))
        return source

    return make


def graph(path, length=8, width=32, *, dynamic=False, pooled=False, compiled=False):
    fixture = Builder()
    x = fixture.tensor("x", (1, length, width))
    weights = fixture.tensor("weights", (width, width), data=np.eye(width, dtype=np.float32))
    output = fixture.tensor("output", (1, length, width))
    fixture.graph.inputs = [x]
    fixture.op(S.BuiltinOperator.FULLY_CONNECTED, [x, weights, -1], output,
               S.FullyConnectedOptionsT(keepNumDims=True))
    if pooled:
        axis = fixture.tensor("axis", (1,), S.TensorType.INT32, np.array([1], np.int32))
        mean = fixture.tensor("mean", (1, width))
        fixture.op(S.BuiltinOperator.MEAN, [output, axis], mean, S.ReducerOptionsT())
        output = mean
    if compiled:
        fixture.model.operatorCodes[0].builtinCode = S.BuiltinOperator.CUSTOM
        fixture.model.operatorCodes[0].customCode = b"DISPATCH_OP"
    if dynamic:
        fixture.graph.tensors[x].shapeSignature = [1, -1, width]
    fixture.graph.outputs = [output]
    return fixture.save(path)


def read_bundle(path):
    from litert_lm_builder.litertlm_peek import get_model_type, kvp_to_dict, read_litertlm_header

    content = path.read_bytes()
    header = read_litertlm_header(str(path), io.StringIO())
    system, directory = header.SystemMetadata(), header.SectionMetadata()
    sections = {}
    for index in range(directory.ObjectsLength()):
        section = directory.Objects(index)
        key = section.DataType(), get_model_type(section)
        sections[key] = (content[section.BeginOffset():section.EndOffset()],
                         [kvp_to_dict(section.Items(j)) for j in range(section.ItemsLength())])
    return [kvp_to_dict(system.Entries(j)) for j in range(system.EntriesLength())], sections


def test_bundle_external_weights_and_preservation(pack, tmp_path, capsys, monkeypatch):
    from faster_tflite import cut as cut_module

    probes = []
    compare_cut = cut_module.compare_cut

    def observe_check(*args, reference=False, **options):
        probes.append(reference)
        return compare_cut(*args, reference=reference, **options)

    monkeypatch.setattr(cut_module, "compare_cut", observe_check)
    small = graph(tmp_path / "small.tflite")
    large = graph(tmp_path / "large.tflite", length=12)
    encoder = tmp_path / "encoder.tflite"
    join(encoder, [f"encoder_1x12={large}", f"encoder_1x8={small}"])
    source = pack({"text_encoder": encoder, "embedder": large}, external=True)
    target = tmp_path / "short.litertlm"
    before = set(tmp_path.iterdir())
    assert main(["bundle", str(source), str(target), "--lengths", "4,2", "--model-type", "text_encoder"]) == 0
    assert probes == [False, False]
    assert set(tmp_path.iterdir()) == before | {target}
    printed = capsys.readouterr().out
    assert "Forms encoder_1x8, encoder_1x12, encoder_1x2, encoder_1x4." in printed
    assert printed.splitlines()[-1] == "For text embeddings, LiteRT-LM picks the smallest form that fits."
    old_metadata, old = read_bundle(source)
    new_metadata, new = read_bundle(target)
    assert old_metadata == new_metadata
    assert list(old) == list(new)
    model = (3, "tf_lite_text_encoder")
    weights = (7, "tf_lite_text_encoder")
    assert [key for key in old if old[key][0] != new[key][0]] == [model]
    assert printed.count("Changed section ") == 1
    assert old[weights] == new[weights] and len(new[weights][0]) == 32 * 32 * 4
    made = tmp_path / "made.tflite"
    made.write_bytes(new[model][0])
    result = Model(made)
    assert [(s.key, shape(result.model.subgraphs[s.graph].tensors[s.inputs["x"]]))
            for s in result.signatures.values()] == [
        ("encoder_1x8", (1, 8, 32)), ("encoder_1x12", (1, 12, 32)),
        ("encoder_1x2", (1, 2, 32)), ("encoder_1x4", (1, 4, 32)),
    ]


def test_bundle_with_axes_and_inputs(pack, tmp_path, capsys):
    source = pack({"text_encoder": graph(tmp_path / "graph.tflite", width=8)})
    target, case = tmp_path / "short.litertlm", tmp_path / "case.npz"
    np.savez(case, x=np.ones((1, 8, 8), np.float32), valid=5)
    args = ["bundle", str(source), str(target), "--lengths", "4", "--signature", "main", "--axis", "x:1",
            "--inputs", str(case)]
    assert main(args) == 2
    assert "has 5 real entries" in capsys.readouterr().err
    assert not target.exists()
    np.savez(case, x=np.ones((1, 8, 8), np.float32), valid=4)
    assert main(args) == 0
    assert target.exists()


def test_bundle_externalizes_inline_weights(pack, tmp_path, capsys):
    source = pack({"text_encoder": graph(tmp_path / "graph.tflite")})
    target = tmp_path / "short.litertlm"
    assert main(["bundle", str(source), str(target), "--lengths", "4", "--axis", "x:1"]) == 0
    _, sections = read_bundle(target)
    weights = sections[(7, "tf_lite_text_encoder")][0]
    assert weights == np.eye(32, dtype="<f4").tobytes()
    assert capsys.readouterr().out.count("Changed section ") == 2


@pytest.mark.parametrize("scenario, options, message", [
    ("dynamic", [], "no fixed-length signature"),
    ("missing", ["--model-type", "embedder"], "section is missing"),
    ("ambiguous", [], "Use --model-type"),
    ("compiled", ["--model-type", "text_encoder"], "chip-compiled"),
    ("opaque_model", [], "chip-compiled"),
    ("equal", ["--lengths", "8"], "smaller than 8"),
    ("larger", ["--lengths", "9"], "smaller than 8"),
    ("exists", [], "already exists"),
    ("wrong_answers", [], "outputs differ"),
])
def test_bundle_refuses_without_leaving_files(pack, tmp_path, capsys, scenario, options, message):
    encoder = graph(tmp_path / "encoder.tflite", dynamic=scenario == "dynamic", pooled=scenario == "wrong_answers")
    models = {"text_encoder": encoder}
    if scenario in ("ambiguous", "compiled"):
        models["embedder"] = graph(tmp_path / "embedder.tflite", compiled=scenario == "compiled")
    if scenario == "opaque_model":
        encoder.write_bytes(b"compiled for a chip")
    source = pack(models)
    target = tmp_path / "short.litertlm"
    if scenario == "exists":
        target.write_bytes(b"existing destination")
    before = set(tmp_path.iterdir())
    assert main(["bundle", str(source), str(target), "--lengths", "4", "--axis", "x:1", *options]) == 2
    output = capsys.readouterr()
    assert message in output.err and len(output.err.splitlines()) == 1 and not output.out
    assert set(tmp_path.iterdir()) == before
    if scenario == "exists":
        assert target.read_bytes() == b"existing destination"


def test_bundle_requires_optional_builder(tmp_path, monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "faster_tflite.bundle", raising=False)
    monkeypatch.setitem(sys.modules, "litert_lm_builder", None)
    target = tmp_path / "short.litertlm"
    assert main(["bundle", "full.litertlm", str(target), "--lengths", "4"]) == 2
    assert "pip install litert-lm-builder" in capsys.readouterr().err
    assert not target.exists()

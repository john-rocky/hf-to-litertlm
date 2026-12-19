"""Export, quantize and pack the LFM3-1.7B-Base decoder for convert.sh."""

import importlib.metadata
import json
import mmap
from pathlib import Path
import re
import shutil
import struct
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
FLOAT = Path("float")
QUANT = Path("model.tflite")
ALIGNMENT = 16384
PREFILLS = [1024, 256, 64, 16, 4, 1]


def check():
    """Report a missing build dependency before downloading the models."""
    for package in ("litert-torch", "torch", "torchao", "transformers", "litert-converter",
                    "litert-quantizer", "ai-edge-litert", "litert-lm-builder"):
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            raise SystemExit(f"PY is missing {package}. Install the packages in {HERE / 'freeze.txt'}.") from None


def read_header(stream):
    from litert_lm_builder import litertlm_header_schema_py_generated as schema

    header = bytearray(stream.read(ALIGNMENT))
    if len(header) != ALIGNMENT or header[:8] != b"LITERTLM" or struct.unpack_from("<Q", header, 24)[0] > ALIGNMENT:
        raise ValueError("Invalid published LiteRT-LM header")
    objects = schema.LiteRTLMMetaData.GetRootAs(header, 32).SectionMetadata()
    sections = [objects.Objects(i) for i in range(objects.ObjectsLength())]
    kind = schema.AnySectionDataType
    expected = [kind.LlmMetadataProto, kind.ExecutorMetadataProto, kind.HF_Tokenizer_Zlib,
                kind.TFLiteModel, kind.TFLiteWeights]
    if [section.DataType() for section in sections] != expected:
        raise ValueError("Unexpected section types in the published file")
    return header, sections


def read_payload(stream, section):
    stream.seek(section.BeginOffset())
    size = section.EndOffset() - section.BeginOffset()
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Truncated published section")
    return data


def export_float(source, published):
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
    from litert_torch.generative.export_hf.core import litert_lm_builder
    from litert_torch.generative.export_hf.export import export

    source = Path(source).resolve()
    out = FLOAT.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    metadata = out / "llm_metadata.pb"
    template = out / "chat_template.jinja"
    with open(published, "rb") as stream:
        _, sections = read_header(stream)
        data = read_payload(stream, sections[0])
    metadata.write_bytes(data)
    template.write_text(LlmMetadata.FromString(data).jinja_prompt_template, encoding="utf-8")

    def keep_graph(builder, export_config, exported_model_artifacts, output_dir, work_dir):
        # package_model has already generated the executor metadata sidecar.
        return exported_model_artifacts

    with patch.object(litert_lm_builder, "_build_litert_lm_file", keep_graph):
        export(
            model=str(source), output_dir=str(out), task="text_generation", target="cpu_gpu",
            model_dtype="float32", quantization_recipe="none", cache_length=2048, prefill_lengths=PREFILLS,
            enable_gpu_dynamic_cache=False, apply_gpu_composites=True, externalize_embedder=False,
            single_token_embedder=False, externalize_weights=False, keep_temporary_files=True,
            bundle_litert_lm=True, use_jinja_template=True, jinja_chat_template_override=str(template),
            litert_lm_llm_metadata_override=str(metadata), tokenizer_path_override=str(source / "tokenizer.json"),
            experimental_lightweight_conversion=True,
        )


def check_int4_scopes(backing, regex):
    """Check the recipe against the separate and fused gate and up projections."""
    from ai_edge_litert import schema_py_generated as fb

    model = fb.Model.GetRootAs(backing, 0)
    for i in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(i)
        graph = model.Subgraphs(sig.SubgraphIndex())
        projections = 0
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() != fb.BuiltinOperator.FULLY_CONNECTED:
                continue
            scope = (graph.Tensors(op.Outputs(0)).Name().decode() + ";")[:10000]
            dims = tuple(graph.Tensors(op.Inputs(1)).ShapeAsNumpy())
            gate_or_up = dims in ((7680, 2048), (15360, 2048))
            if bool(regex.search(scope)) != gate_or_up:
                raise ValueError(f"Unexpected int4 scope for {sig.SignatureKey().decode()}: {scope} {dims}")
            if gate_or_up:
                projections += dims[0] // 7680
        if projections != 48:
            raise ValueError(f"Expected 48 gate and up projections in {sig.SignatureKey().decode()}, got {projections}")


def quant():
    from litert_quantizer import quantizer
    from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor

    sys.path.insert(0, str(HERE.parent))
    from quant_pack import install_int4_floor

    rules = json.loads((HERE.parent / "recipe_q1b.json").read_text())
    # The GPU export can fuse w1 and w3 into gate_up_proj.
    rules[1]["regex"] = r"^[^;]*/(?:torch\.nn\.modules\.linear\.)?Linear_(?:w[13]|gate_up_proj);"
    recipe = Path("recipe.json")
    recipe.write_text(json.dumps(rules, indent=2))
    stats = install_int4_floor(uniform_quantize_tensor)
    tmp = QUANT.with_suffix(".part")
    with (FLOAT / "model.tflite").open("rb") as src:
        # A private mapping and file serialization avoid heap copies of the two models.
        with mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY) as backing:
            check_int4_scopes(backing, re.compile(rules[1]["regex"]))
            qt = quantizer.Quantizer(backing, str(recipe))
            qt.quantize(serialize_to_path=str(tmp), enable_progress_bar=False, enable_progress_report=False)
            del qt
    tmp.replace(QUANT)
    print("block scales raised to 2^-14:", stats)


def pack(published, name):
    """Replace the decoder and weights, keeping the published header metadata."""
    sys.path.insert(0, str(Path("externalizer").resolve()))
    from litert.tools.externalize_tflite_flatbuffer import externalize

    external = Path("external").resolve()
    externalize(QUANT, external, "tflite_weights", 256)
    replacements = {3: external / "model.tflite", 4: external / "tflite_weights"}
    tmp = Path(name + ".part")
    with open(published, "rb") as src, tmp.open("wb") as dst:
        header, sections = read_header(src)
        if read_payload(src, sections[1]) != (FLOAT / "executor_metadata.pb").read_bytes():
            raise ValueError("Exported executor metadata differs from the published section")
        dst.seek(len(header))
        for i, section in enumerate(sections):
            start = (dst.tell() + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            dst.seek(start)
            if i in replacements:
                with replacements[i].open("rb") as payload:
                    shutil.copyfileobj(payload, dst, 1 << 22)
            else:
                dst.write(read_payload(src, section))
            for field, value in ((6, start), (8, dst.tell())):  # BeginOffset and EndOffset in the header schema.
                offset = section._tab.Offset(field)
                if not offset:
                    raise ValueError("Missing offset in the published section header")
                struct.pack_into("<Q", header, section._tab.Pos + offset, value)
        dst.seek(0)
        dst.write(header)
    tmp.replace(name)
    print(name, Path(name).stat().st_size, "bytes")


if __name__ == "__main__":
    {"check": check, "float": export_float, "quant": quant, "pack": pack}[sys.argv[1]](*sys.argv[2:])

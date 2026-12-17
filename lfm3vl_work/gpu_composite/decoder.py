"""decoder.py STEP ... - the Python steps of convert.sh; run in its output folder.

text SRC / float SRC / quant SRC: SRC is the checkpoint folder (float and quant read only what the step before wrote).
pack PUBLISHED NAME: PUBLISHED is LFM3-VL-2B_int4.litertlm, NAME the file to write.
"""
import json
from pathlib import Path
import re
import shutil
import struct
import sys

HERE = Path(__file__).resolve().parent
TEXT = Path("src_lfm3").resolve()
FLOAT = Path("float").resolve()
INT4 = Path("int4").resolve()
PREFIX = "model.language_model."
CACHE = 2048
DECODER, WEIGHTS = 3, 8  # section numbers of the decoder graph and of its weights in the published file


def text(src):
    """Write the checkpoint's language model as a plain lfm3 checkpoint."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src = Path(src)
    cfg = json.loads((src / "config.json").read_text())["text_config"]
    cfg.update(model_type="lfm3", architectures=["Lfm3ForCausalLM"])
    TEXT.mkdir(exist_ok=True)
    with safe_open(src / "model.safetensors", framework="pt", device="cpu") as f:
        tensors = {"model." + k.removeprefix(PREFIX): f.get_tensor(k) for k in f.keys() if k.startswith(PREFIX)}
    save_file(tensors, str(TEXT / "model.safetensors"), metadata={"format": "pt"})
    (TEXT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for name in ("LICENSE", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        shutil.copyfile(src / name, TEXT / name)
    print(len(tensors), "tensors in", TEXT)


def export_float(_):
    from litert_torch.generative.export_hf.export import export
    shutil.rmtree(FLOAT, ignore_errors=True)
    export(
        model=str(TEXT), output_dir=str(FLOAT), task="text_generation", target="cpu_gpu",
        quantization_recipe="none", model_dtype="float32",
        prefill_lengths=[1024, 256, 64, 16, 4, 1], cache_length=CACHE, llm_metadata_max_num_tokens_override=CACHE,
        enable_gpu_dynamic_cache=False,  # a dynamic cache changes the traced length
        apply_gpu_composites=True, externalize_embedder=True, single_token_embedder=True, externalize_weights=False,
        keep_temporary_files=True, bundle_litert_lm=True, use_jinja_template=True,
        jinja_chat_template_override=str(TEXT / "chat_template.jinja"),
        tokenizer_path_override=str(TEXT / "tokenizer.json"), experimental_lightweight_conversion=True)


def heads(path):
    """{output name: is it the 128,000-token output projection} of every fully connected op."""
    from ai_edge_litert import schema_py_generated as fb
    model = fb.Model.GetRootAs(path.read_bytes(), 0)
    out = {}
    composites = 0
    for i in range(model.SubgraphsLength()):
        sg = model.Subgraphs(i)
        for j in range(sg.OperatorsLength()):
            op = sg.Operators(j)
            code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
            composites += code == fb.BuiltinOperator.STABLEHLO_COMPOSITE
            if code == fb.BuiltinOperator.FULLY_CONNECTED:
                scope = (sg.Tensors(op.Outputs(0)).Name().decode() + ";")[:10000]
                out[scope] = sg.Tensors(op.Inputs(1)).ShapeAsNumpy().tolist() == [128000, 2048]
    print(composites, "composite ops,", len(out), "fully connected outputs,", sum(out.values()), "output projections")
    assert composites and any(out.values())
    return out


def quant(_):
    sys.path.insert(0, str(HERE.parents[1] / "lfm3_work"))
    from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor
    from litert_torch.generative.export_hf.core import quantization
    from quant_pack import install_int4_floor
    recipe = json.loads((HERE.parent / "recipe_int4_b32_minmax.json").read_text())
    scopes = heads(FLOAT / "model.tflite")
    rule = recipe[-1]  # the int8 rule must match the output projection of every signature and nothing else
    if any(bool(re.search(rule["regex"], k)) != head for k, head in scopes.items()):
        rule["regex"] = "^(?:" + "|".join(re.escape(k) for k, head in scopes.items() if head) + ")$"
    assert all(bool(re.search(rule["regex"], k)) == head for k, head in scopes.items())
    Path("recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    stats = install_int4_floor(uniform_quantize_tensor)
    INT4.mkdir(exist_ok=True)
    done = quantization.quantize_model(str(FLOAT / "model.tflite"), str(Path("recipe.json").resolve()))
    Path(done).replace(INT4 / "model.tflite")
    print("block scales raised to 2^-14:", stats)


def pack(published, name):
    """Copy the published file with the new decoder graph and weights; elsewhere only the header's offsets change."""
    sys.path.insert(0, str(Path("externalizer").resolve()))
    from litert.tools.externalize_tflite_flatbuffer import externalize
    from litert_lm_builder import litertlm_header_schema_py_generated as schema
    externalize(INT4 / "model.tflite", Path("external").resolve(), "tflite_weights", 256)
    new = {DECODER: Path("external/model.tflite"), WEIGHTS: Path("external/tflite_weights")}
    tmp = Path(name + ".part")
    with open(published, "rb") as src, tmp.open("wb") as dst:
        prefix = src.read(32)
        assert prefix[:8] == b"LITERTLM"
        end = struct.unpack_from("<Q", prefix, 24)[0]
        header = bytearray(prefix + src.read(end - 32))
        sections = schema.LiteRTLMMetaData.GetRootAs(header, 32).SectionMetadata()
        assert sections.ObjectsLength() == 9
        dst.seek(end)
        for i in range(9):
            section = sections.Objects(i)
            begin = (dst.tell() + 16383) // 16384 * 16384
            dst.seek(begin)
            if i in new:
                with new[i].open("rb") as f:
                    shutil.copyfileobj(f, dst, 1 << 22)
            else:
                src.seek(section.BeginOffset())
                left = section.EndOffset() - section.BeginOffset()
                while left:
                    block = src.read(min(left, 1 << 22))
                    if not block:
                        raise EOFError(f"section {i} is cut short")
                    dst.write(block)
                    left -= len(block)
            for field, value in ((6, begin), (8, dst.tell())):  # BeginOffset and EndOffset in the header's schema
                offset = section._tab.Offset(field)
                assert offset
                struct.pack_into("<Q", header, section._tab.Pos + offset, value)
        dst.seek(0)
        dst.write(header)
    tmp.replace(name)
    print(name, Path(name).stat().st_size, "bytes")


if __name__ == "__main__":
    {"text": text, "float": export_float, "quant": quant, "pack": pack}[sys.argv[1]](*sys.argv[2:])

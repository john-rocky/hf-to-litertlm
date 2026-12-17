"""Stream the text decoder through Converter V2 and inspect the resulting container."""

import hashlib
import io
import json
import mmap
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

from litert_lm_builder import litertlm_builder as builder
from litert_lm_builder import litertlm_peek as peek
from litert_lm_builder import tflite_schema_py_generated as schema
from litert_lm_builder.runtime.proto import executor_metadata_pb2, llm_metadata_pb2

HERE = Path(__file__).resolve().parent


def inspect_bundle(bundle, expected, tokenizer, options, text, recipe):
    sections = peek.read_litertlm_header(str(bundle), io.StringIO()).SectionMetadata()
    result = {}
    for i in range(sections.ObjectsLength()):
        section = sections.Objects(i)
        start, end = section.BeginOffset(), section.EndOffset()
        with bundle.open("rb") as f:
            f.seek(start)
            if section.DataType() == 5:
                meta = llm_metadata_pb2.LlmMetadata.FromString(f.read(end - start))
                if (
                    meta.max_num_tokens != expected.max_num_tokens
                    or meta.stop_tokens != expected.stop_tokens
                    or meta.jinja_prompt_template != expected.jinja_prompt_template
                ):
                    raise ValueError("bundle context, stop tokens or chat template changed")
                result.update(
                    context=meta.max_num_tokens,
                    eos=[list(t.token_ids.ids) for t in meta.stop_tokens],
                    template=meta.jinja_prompt_template,
                )
            elif section.DataType() == 6:
                size = int.from_bytes(f.read(8), "little")
                raw = zlib.decompress(f.read(end - start - 8))
                if len(raw) != size or raw != tokenizer.read_bytes():
                    raise ValueError("bundle tokenizer differs from source tokenizer.json")
                result["tokenizer_sha256"] = hashlib.sha256(raw).hexdigest()
            elif section.DataType() == 9:
                ex = executor_metadata_pb2.ExecutorMetadata.FromString(f.read(end - start))
                lengths = {
                    s.maximum_sequence_length
                    for s in ex.llm_executor_metadata.state_buffers
                    if s.maximum_sequence_length
                }
                if lengths != {options["cache_length"]}:
                    raise ValueError(f"unexpected executor KV lengths {lengths}")
                result["cache_length"] = lengths.pop()
            elif section.DataType() == 3 and peek.get_model_type(section) == "tf_lite_prefill_decode":
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    result["experts"] = expert_types(schema.Model.GetRootAs(data, start), text, recipe)
    if not {"context", "cache_length", "experts", "tokenizer_sha256"} <= result.keys():
        raise ValueError("missing metadata, tokenizer or decoder section")
    return result


def expert_types(model, text, recipe):
    loop = text.get("loop_config") or {}
    start = loop.get("core_start", text.get("loop_layer_index_start", 6))
    end = loop.get("core_end", text.get("loop_layer_index_end", 18))
    passes = loop.get("num_passes", text.get("loop_num_passes", 3))
    layers = list(range(text["num_hidden_layers"]))
    schedule = layers[:start] + layers[start:end] * passes + layers[end:]
    counts = {}
    for i in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(i)
        graph = model.Subgraphs(sig.SubgraphIndex())
        key = sig.SignatureKey().decode()
        bits = []
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            if model.OperatorCodes(op.OpcodeIndex()).CustomCode() == b"moe":
                location = graph.Tensors(op.Outputs(0)).Name() or b""
                match = re.search(rb"(?:DecoderLayer_|layers\.)([0-9]+)[./]", location)
                if not match or len(bits) >= len(schedule) or int(match[1]) != schedule[len(bits)]:
                    raise ValueError(f"{key}: unexpected physical MoE layer at step {len(bits)}")
                layer = schedule[len(bits)]
                precision = 4 if recipe == "int4" and not 20 <= layer <= 23 else 8
                expected = schema.TensorType.INT4 if precision == 4 else schema.TensorType.INT8
                # Quantization inserts a scale input after each expert weight.
                for slot in (3, 5, 7):
                    if (
                        slot >= op.InputsLength()
                        or op.Inputs(slot) < 0
                        or graph.Tensors(op.Inputs(slot)).Type() != expected
                    ):
                        raise ValueError(f"{key}: layer {layer} input {slot} must be int{precision}")
                bits.append(precision)
        if not bits or len(bits) != len(schedule) or key in counts:
            raise ValueError(f"{key}: duplicate signature or incomplete expert schedule")
        counts[key] = bits
    return counts


def isolated_quantize(model_path, quantization_recipe):
    """Release all mappings of the float graph before the exporter unlinks it."""
    with tempfile.TemporaryDirectory() as tmp:
        receipt = Path(tmp) / "result"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--quantize",
             str(model_path), str(quantization_recipe), str(receipt)],
            check=True,
        )
        result = receipt.read_text()
    with open(result, "rb") as f:
        if Path(result).samefile(model_path) or f.read(8)[4:] != b"TFL3":
            raise ValueError("missing or invalid quantized FlatBuffer")
    return result


def build(work, plan):
    import mapped
    import torch
    from litert_torch import converter_v2
    from litert_torch.generative.export_hf.core import quantization
    from litert_torch.generative.export_hf.export import export

    if not converter_v2.is_supported():
        raise RuntimeError("Converter V2 unavailable in the export environment")
    torch.set_num_threads(4)
    source = work / "source"
    # Drop only the temporary merged shards after the last decoder read.
    merged = list(source.glob("*.safetensors")) if (work / "merge.json").exists() else []
    mapped.install(merged)
    quantization.quantize_model = isolated_quantize
    target = work / "export"
    tokenizer = source / "tokenizer.json"
    options = plan["options"]
    meta = llm_metadata_pb2.LlmMetadata()
    meta.llm_model_type.generic_model.SetInParent()
    meta.max_num_tokens = options["llm_metadata_max_num_tokens_override"]
    meta.jinja_prompt_template = plan["template"]
    for token in plan["eos"]:
        meta.stop_tokens.add().token_ids.ids.append(token)
    meta.sampler_params.type = meta.sampler_params.GREEDY
    meta.sampler_params.k = 1
    metadata = work / "source.pb"
    metadata.write_bytes(meta.SerializeToString())

    def stable_header(items):
        return [m for m in items if m.key not in plan["header"]] + [
            builder.Metadata(key=k, value=v, dtype=builder.DType.STRING) for k, v in plan["header"].items()
        ]

    builder.populate_system_metadata = stable_header
    export(
        model=str(source),
        output_dir=str(target),
        tokenizer_path_override=str(tokenizer),
        quantization_recipe=str(HERE / "recipes" / (plan["recipe"] + ".json")),
        litert_lm_llm_metadata_override=str(metadata),
        **options,
    )
    (bundle,) = target.glob("*.litertlm")
    text = json.loads((source / "config.json").read_text())["text_config"]
    result = inspect_bundle(bundle, meta, tokenizer, options, text, plan["recipe"])
    required = {"decode", *(f"prefill_{n}" for n in options["prefill_lengths"])}
    if set(result["experts"]) != required:
        raise ValueError("missing or unexpected decoder signatures")
    (work / "metadata.json").write_text(json.dumps(result))
    bundle.replace(work / "checked.litertlm")


if __name__ == "__main__":
    if sys.argv[1] == "--quantize":
        from litert_torch.generative.export_hf.core.quantization import quantize_model

        Path(sys.argv[4]).write_text(quantize_model(sys.argv[2], sys.argv[3]))
        sys.exit(0)
    work = Path(sys.argv[1]).resolve()
    build(work, json.loads((work / "plan.json").read_text()))

"""Qwen2's half-precision decoder export."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import torch
from ai_edge_litert import schema_py_generated as fb


def scaled_rms_norm(module, x):
    # Divide by the row peak before squaring. The sum of squares then fits in
    # half precision even at a residual outlier. Scale epsilon by the same
    # squared divisor to preserve the source norm, including for zero rows.
    peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.)
    scaled = x / peak
    variance = scaled.square().mean(dim=-1, keepdim=True)
    return scaled * torch.rsqrt(variance + peak.pow(-2.) * module.variance_epsilon) * module.weight


def promote_broadcast_constants(model):
    """A constant [] broadcasts exactly like [1] into a non-scalar elementwise result."""
    b = fb.BuiltinOperator
    elementwise = {b.ADD, b.MUL, b.GREATER, b.NOT_EQUAL, b.SELECT_V2, b.MINIMUM, b.MAXIMUM, b.POW}
    for graph in model.subgraphs:
        promote = set()
        for node in graph.operators:
            op = model.operatorCodes[node.opcodeIndex].builtinCode
            for i in node.inputs:
                if i < 0:
                    continue
                t = graph.tensors[i]
                if t.shape is None or len(t.shape):
                    continue
                buf = model.buffers[t.buffer]
                if (op not in elementwise or not (buf.size or buf.data is not None)
                        or any(not len(graph.tensors[o].shape) for o in node.outputs)):
                    raise ValueError(f"unsupported scalar use in Qwen2 GPU graph: {graph.name}, builtin {op}")
                promote.add(i)
        for i in promote:
            graph.tensors[i].shape = [1]
            if graph.tensors[i].shapeSignature is not None:
                graph.tensors[i].shapeSignature = [1]


def pre_tokenizer_splits(path):
    # ByteLevel.trim_offsets changes span reporting only. Its split boundaries
    # depend on add_prefix_space and use_regex, including inside a Sequence.
    def ignore_offsets(component):
        if component.get("type") == "ByteLevel":
            component.pop("trim_offsets", None)
        return component

    with path.open() as stream:
        return json.load(stream, object_hook=ignore_offsets).get("pre_tokenizer")


@contextmanager
def qwen2_gpu_export(report=None):
    from litert_lm_builder import litertlm_builder as lm
    from litert_torch.generative.export_hf.core import export_lib
    from litert_torch.generative.export_hf.experimental.composites import sdpa
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm
    from runtime_tokenizer import clear_tokenizer_batch_options
    from suppress_logits import load_tflite, write_tflite

    add_model = lm.LitertLmFileBuilder.add_tflite_model
    export_tokenizer = export_lib.export_tokenizer

    def preserve_splits(source, config, artifacts):
        result = export_tokenizer(source, config, artifacts)
        original = Path(source.tokenizer.name_or_path) / "tokenizer.json"
        saved = Path(result.tokenizer_model_path)
        if (original.is_file() and saved.suffix == ".json"
                and pre_tokenizer_splits(original) != pre_tokenizer_splits(saved)):
            # The source has the trained splits, but may also enable batch options
            # that were already cleared from the exporter’s temporary copy.
            if clear_tokenizer_batch_options(json.loads(original.read_text()), saved, report):
                return result
            return replace(result, tokenizer_model_path=str(original))
        return result

    def pack(builder, tflite_model_path, model_type, **kwargs):
        source = Path(tflite_model_path)
        model, start, size = load_tflite(source)
        promote_broadcast_constants(model)
        output = source.with_suffix(".gpu.tflite")
        write_tflite(model, source, start, size, output)
        return add_model(builder, str(output), model_type, **kwargs)

    with (patch.object(export_lib, "export_tokenizer", preserve_splits),
          patch.object(sdpa, "MASK_FILL_VALUE", -65504.),
          patch.object(Qwen2RMSNorm, "forward", scaled_rms_norm),
          patch.object(lm.LitertLmFileBuilder, "add_tflite_model", pack)):
        yield
